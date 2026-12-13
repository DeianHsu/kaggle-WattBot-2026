# 建立和打开本地 Chroma 论文索引。

import json
from argparse import ArgumentParser
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from wattbot_simple import EMBEDDING_MODEL, PAPERS_DIR, ROOT_DIR
from wattbot_simple.model import create_llm


# 打开建库和检索共用的本地向量索引。
def open_chroma_store():
    # 建库和查询共用向量模型与归一化设置。
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    # 打开固定的持久化集合；集合不存在时创建它。
    return Chroma(
        collection_name="wattbot_text",
        embedding_function=embedding_model,
        persist_directory=str(ROOT_DIR / "chroma_db"),
    )


def _is_indexed(pdf_path, chroma_store):
    result = chroma_store.get(
        where={"pdf_stem": pdf_path.stem}, limit=1, include=[],
    )
    return bool(result["ids"])


def _add_pdf(pdf_path, chroma_store, converter, chunker, vlm):
    from wattbot_simple.ingest import ingest_pdf

    chunks = ingest_pdf(pdf_path, converter, chunker, vlm)
    if not chunks:
        raise ValueError(f"{pdf_path.name} 未生成可用的检索块")

    # 分配检索块标识，并将原始元素信息转成索引可保存的字符串。
    pdf_stem = pdf_path.stem
    for chunk_no, chunk in enumerate(chunks):
        chunk.id = f"{pdf_stem}_{chunk_no}"
        chunk.metadata.update(
            chunk_id=chunk.id,
            pdf_stem=pdf_stem,
            dl_meta=json.dumps(chunk.metadata["dl_meta"], ensure_ascii=False),
        )

    chroma_store.add_documents(chunks)
    return len(chunks)


# 单篇增量入库。已存在时跳过，避免加载解析模块和模型。
def index_pdf(pdf_path, chroma_store, *, converter=None, chunker=None, vlm=None):
    pdf_path = Path(pdf_path)
    if _is_indexed(pdf_path, chroma_store):
        return 0

    if vlm is None:
        vlm = create_llm()
    if converter is None or chunker is None:
        from wattbot_simple.ingest import create_converter_and_chunker

        converter, chunker = create_converter_and_chunker()
    return _add_pdf(pdf_path, chroma_store, converter, chunker, vlm)


# 解析未入库的论文，将正文和图表的检索文本一并写入索引。
def build_chroma_index(papers_dir):
    pdf_paths = sorted(papers_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"目录中没有 PDF：{papers_dir}")
    chroma_store = open_chroma_store()
    converter = chunker = vlm = None

    for paper_no, pdf_path in enumerate(pdf_paths, start=1):
        if _is_indexed(pdf_path, chroma_store):
            print(f"已跳过 {pdf_path.name}", flush=True)
            continue

        # 处理首篇待入库论文时，初始化转换器、分块器和图表描述客户端。
        if converter is None:
            from wattbot_simple.ingest import create_converter_and_chunker

            vlm = create_llm()
            converter, chunker = create_converter_and_chunker()

        _add_pdf(pdf_path, chroma_store, converter, chunker, vlm)
        print(f"[{paper_no}/{len(pdf_paths)}] 已完成 {pdf_path.name}", flush=True)

    return chroma_store


# 直接运行本模块时，使用默认论文目录建库。
if __name__ == "__main__":
    ArgumentParser(description="解析论文并为图表生成检索描述").parse_args()
    build_chroma_index(PAPERS_DIR)
