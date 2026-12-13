# 创建问答和图表描述共用的模型客户端，组装图文输入。

import os
from base64 import b64encode

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.messages.content import create_image_block, create_text_block
from langchain_openai import ChatOpenAI

from wattbot_simple import ROOT_DIR

# 要求视觉模型依据图中可见内容生成英文检索描述。
VISUAL_DESCRIPTION_PROMPT = (
    "Describe this figure or table in one short English paragraph for search. "
    "Include the subject, visible labels and units, and any legend entries, "
    "row names, or column names. Use only details visible in the image."
)


# 读取项目配置，每次调用都按指定思考强度创建新的 DeepSeek 客户端。
def create_llm(thinking="none"):
    load_dotenv(ROOT_DIR / ".env")
    # 开启思考时沿用接口默认输出上限，为推理留出空间。
    extra_body = {
        "thinking": {"type": "disabled" if thinking == "none" else "enabled"},
    }
    if thinking == "none":
        extra_body["max_tokens"] = 2048

    return ChatOpenAI(
        model="deepseek-flash",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
        temperature=0,
        reasoning_effort=thinking,
        extra_body=extra_body,
        timeout=120,
    )


# 图片数据可在同一题中复用，每次创建消息块时仍由框架分配独立标识。
def load_image_data(image, document_dir):
    uri = str(image.uri)
    if uri.startswith("data:"):
        return {"url": uri}
    # 兼容 Windows 建库写入 document.json 的反斜杠相对路径。
    image_path = document_dir / uri.replace("\\", "/")
    return {
        "base64": b64encode(image_path.read_bytes()).decode("ascii"),
        "mime_type": image.mimetype,
    }


def load_image_block(image, document_dir):
    return create_image_block(**load_image_data(image, document_dir))


# 发送原图和描述要求，提取供建库检索使用的文字。
def describe_image(vlm, image_block):
    message = HumanMessage(content_blocks=[
        create_text_block(VISUAL_DESCRIPTION_PROMPT),
        image_block,
    ])
    return vlm.invoke([message]).text.strip()
