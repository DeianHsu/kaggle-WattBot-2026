# 将检索到的文本、表格和原图组装成带标签的证据。
# 根据证据生成并校验答案，记录标签对应的论文编号和页码。

from functools import cache, lru_cache
import json
from pathlib import Path, PurePosixPath

from docling_core.types import DoclingDocument
from docling_core.types.doc import RefItem
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.content import create_image_block, create_text_block

from wattbot_simple import ROOT_DIR
from wattbot_simple.model import load_image_data


# 兼容 Windows 与 Linux 索引路径，统一提取论文标识。
def extract_paper_id(source: str) -> str:
    return PurePosixPath(str(source).replace("\\", "/")).stem


# 优先按原路径读取解析文档，跨平台挂载失效时回退到当前项目 artifacts 目录。
def _resolve_document_path(document_path_str: str, paper_id: str) -> Path:
    document_path = Path(document_path_str)
    if document_path.is_file():
        return document_path
    fallback = ROOT_DIR / "artifacts" / paper_id / "document.json"
    if fallback.is_file():
        return fallback
    return document_path


# 规定正式作答的答案字段、数值格式和证据不足时的填写方式。
ANSWER_PROMPT = """Answer using only the supplied evidence and return JSON.
Write answer and explanation in English. Put only the direct answer in
answer_value. Use explanation to briefly show how the evidence supports it.
Convert numeric answers to answer_unit even if the question mentions a
different unit. For 2 million kWh, write "2000000" if the unit is kWh or "2"
if it is million kWh. Omit units, thousands separators, and words such as
million from numeric values.
For terms, use the shortest complete wording from the source, keeping
necessary modifiers and conjunctions. Do not automatically wrap multiple
terms in parentheses.
For true or false questions, use "1" for true and "0" for false.
Write multiple values in the order requested, and ranges from lower to
upper bound. Use a string such as "(0.5,1.65)" instead of a JSON array.
In citations, list only supplied evidence labels that support the answer.
If the question can be answered, include at least one citation. In
supporting_materials, quote the source verbatim in its original language
or give the location of the supporting figure or table.
If the evidence is insufficient, set answer_value to "is_blank", leave
citations empty, and briefly explain what evidence is missing in answer
and explanation.
All output fields are strings except citations, which is a list of strings.
An answer_unit of "is_blank" means the question has no specified unit.

Example JSON
{
  "answer": "The sample contained 12 items.",
  "answer_value": "12",
  "citations": ["Evidence_0"],
  "supporting_materials": "The sample contained twelve items.",
  "explanation": "The cited sentence gives the sample count."
}
"""


# 缓存已反序列化的 Docling 解析文档，减少同一篇论文图表命中时的磁盘开销。
@lru_cache(maxsize=64)
def _load_docling_document(document_path_str: str) -> DoclingDocument:
    return DoclingDocument.load_from_json(Path(document_path_str))


# 根据接口模式选择英文评测提示词或跟随提问语言作答的提示词。
def _build_answer_prompt(*, follow_question_language: bool) -> str:
    if not follow_question_language:
        return ANSWER_PROMPT
    return ANSWER_PROMPT.replace(
        "Write answer and explanation in English.",
        "Write answer and explanation in the same language as the question "
        "(for example, answer in Simplified Chinese if the question is in Chinese).",
        1,
    )


def _load_visual(document_path, ref, label):
    document = _load_docling_document(str(document_path))
    element = RefItem(cref=ref).resolve(document)
    table_text = None
    if label == "table":
        table_text = (
            "The extracted table text may be incomplete or misaligned. "
            "Use the original image below to verify the values, rows, "
            "and columns.\n"
            + element.export_to_html(doc=document)
        )
    return table_text, load_image_data(element.image, document_path.parent)


def build_evidence_blocks(evidence):
    evidence_blocks = []
    citation_map = {}
    # 同一题的多个检索块可能引用同一图表，只复用图文数据，保留每次出现的位置。
    load_visual = cache(_load_visual)

    for num, chunk in enumerate(evidence):
        # 将检索文字和论文标识放在同一个证据标签下。
        label = f"Evidence_{num}"
        metadata = chunk.metadata
        items = json.loads(metadata["dl_meta"])["doc_items"]
        visual_items = [item for item in items if item["label"] in {"table", "picture"}]
        text = chunk.page_content
        if visual_items:
            text = "Check the original image to verify the details.\n" + text

        paper_id = metadata.get("pdf_stem") or extract_paper_id(metadata["source"])
        evidence_blocks.append(
            create_text_block(
                f"[{label}]\n"
                f"Paper ID: {paper_id}\n"
                f"{text}"
            )
        )

        # 从原始元素收集页码，记录标签对应的真实来源。
        pages = sorted({
            prov["page_no"]
            for item in items
            for prov in item["prov"]
        })
        citation_map[label] = {"paper_id": paper_id, "pages": pages}

        if not visual_items:
            continue

        # 按原始元素标识取回完整图表，补充检索文字没有包含的内容。
        document_path = _resolve_document_path(metadata["document_path"], paper_id)
        for item in visual_items:
            table_text, image_data = load_visual(
                document_path, item["self_ref"], item["label"],
            )
            if table_text is not None:
                evidence_blocks.append(create_text_block(table_text))
            evidence_blocks.append(create_image_block(**image_data))
    return evidence_blocks, citation_map


# 根据已有证据生成答案，返回校验后的答案及证据标签的映射。
def generate_answer(
    question, evidence, llm, answer_unit, *, follow_question_language=False
):
    evidence_blocks, citation_map = build_evidence_blocks(evidence)
    question_block = create_text_block(
        f"Question: {question}\n"
        f"Requested unit: {answer_unit}"
    )
    answer_prompt = _build_answer_prompt(
        follow_question_language=follow_question_language,
    )
    messages = [
        SystemMessage(content=answer_prompt),
        HumanMessage(content_blocks=[question_block, *evidence_blocks]),
    ]
    # 解析或校验输出失败时，把错误反馈给模型，最多纠正一次。
    for attempt in range(2):
        try:
            result = llm.invoke(messages)
            result = normalize_prediction_result(result, citation_map)
            break
        except OutputParserException as exc:
            if attempt == 1:
                raise
            messages.extend([
                AIMessage(
                    content=exc.llm_output
                    or "The previous response was not valid JSON."
                ),
                HumanMessage(content=(
                    f"Please correct the previous output: {exc}\n"
                    f"Available evidence labels: {', '.join(citation_map)}.\n"
                    "Use the original question and evidence to return complete JSON. "
                    "Cite only evidence that supports the answer. "
                    "If the evidence is insufficient, set answer_value to is_blank."
                )),
            ])

    return result, citation_map


# 校验模型输出并去除字符串首尾空白，保留错误输出供模型纠正。
def normalize_prediction_result(result, citation_map):
    result_json = json.dumps(result, ensure_ascii=False)
    if not isinstance(result, dict):
        raise OutputParserException(
            "The output must be a JSON object.", llm_output=result_json
        )

    for field in ("answer", "answer_value", "supporting_materials", "explanation"):
        if field not in result or not isinstance(result[field], str):
            raise OutputParserException(
                f"{field} is missing or is not a string.", llm_output=result_json
            )
        result[field] = result[field].strip()

    if "citations" not in result or not isinstance(result["citations"], list):
        raise OutputParserException(
            "citations must be a list of strings.", llm_output=result_json
        )
    if any(
        not isinstance(label, str) or label not in citation_map
        for label in result["citations"]
    ):
        raise OutputParserException(
            "The citations list contains an invalid evidence label.",
            llm_output=result_json,
        )
    if not all(result[field] for field in ("answer", "answer_value", "explanation")):
        raise OutputParserException(
            "answer, answer_value, and explanation must be non-empty.",
            llm_output=result_json,
        )
    if result["answer_value"] != "is_blank" and (
        not result["citations"] or not result["supporting_materials"]
    ):
        raise OutputParserException(
            "An answerable question requires citations and supporting_materials.",
            llm_output=result_json,
        )
    return result
