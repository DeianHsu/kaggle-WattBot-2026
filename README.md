# WattBot Simple

WattBot Simple 是面向论文的检索增强生成（RAG）问答系统。它从本地 PDF 中检索正文、表格和图片，给出答案、引用论文和证据页码。支持 FastAPI 在线问答和 WattBot 2026 比赛批量预测。

首次使用请先[准备环境和数据](#环境与数据)，再[构建索引](#构建索引)。已有索引时，可直接[启动问答服务](#启动服务)或[批量预测](#批量预测与评测)。

PDF 解析、向量化、检索和重排在本地完成。**建库和问答会调用 DeepSeek，需联网且可能产生费用。** 建库时发送图片和表格截图以生成检索描述，问答时发送问题、答案单位、检索到的证据文字和相关图表。

<details>
<summary>查看建库与问答流程图</summary>

```mermaid
flowchart TB
    PDF["带文本层的 PDF"] --> Parse["Docling 解析与分块"]
    Parse -->|"图片、表格截图"| Describe["DeepSeek 生成图表描述"]
    Parse -->|"正文、图题、表格文字"| Index[("Chroma 索引")]
    Describe --> Index
    Parse --> Files[("结构化文档与图表原图")]
    Question["问题与答案单位"] --> Plan["DeepSeek 规划英文子查询"]
    Plan -->|"原问题与子查询"| Search["向量检索 + BM25 关键词检索<br/>BGE 重排、合并证据"]
    Index --> Search
    Search --> Answer["DeepSeek 生成答案"]
    Files -->|"命中的原图与表格 HTML"| Answer
    Answer --> Check["本地校验回答格式与引用标签"]
    Check --> API["在线回答与引用页码"]
    Check --> CSV["批量提交文件与用量记录"]
```

</details>

## 历史评测

两批预测均于 2026 年 11 月 22 日完成，使用 `deepseek-flash`，关闭思考。索引覆盖 122 篇论文、12,006 个检索块。

| 数据集 | 题数 | 答案值匹配率 | 得分 | 报告 |
| --- | ---: | ---: | --- | --- |
| 训练集（本地验证） | 245 | 86.5%（212/245） | **0.8820**（本地评分器） | [验证集评测](reports/验证集评测/验证集评测报告.md) |
| 测试集 | 317 | 未提供标准答案 | **0.867**（Kaggle，原报告记录） | [测试集提交](reports/测试集提交/测试集提交报告.md) |

可以用归档预测[复算验证集得分](reports/验证集评测/验证集评测报告.md#复算归档成绩)，无需建库或调用模型。

## 环境与数据

以下命令在项目根目录的 PowerShell 中执行。使用 Python 3.14 及以上版本和 uv 安装依赖，`--extra api` 包含 FastAPI 和 Uvicorn。Windows x64 环境锁定了 PyTorch 和 torchvision 的 CUDA 13.2 构建。

```powershell
uv sync --locked --extra api
```

建库和问答需要在根目录的 `.env` 文件中配置密钥。

```dotenv
DEEPSEEK_API_KEY=填写密钥
```

论文、比赛数据和评分器需自行准备。默认关闭光学字符识别（OCR），建议使用能选中文字的 PDF。

| 路径 | 何时需要 |
| --- | --- |
| `papers/*.pdf` | 首次建库。文件名去掉扩展名后作为论文编号，例如 `luccioni2025c.pdf` 对应 `luccioni2025c` |
| `input/metadata.csv` | 批量预测必需，至少包含 `id,url` 两列并覆盖可能引用的论文。在线问答可省略，未登记的论文仍返回编号和页码，链接为空 |
| `input/train_QA.csv` | 生成验证集预测或用标准答案评分 |
| `input/test_Q.csv` | 生成测试集提交文件 |
| `input/Score.py` | 使用比赛评分器复算验证集得分 |

## 构建索引

首次使用时，将至少一篇 PDF 放入 `papers/` 后运行以下命令。服务启动需要非空索引，第一篇论文需通过命令行入库。

```powershell
.\.venv\Scripts\python.exe -m wattbot_simple.index
```

建库会跳过已有论文编号。迁移部署时一起复制 `chroma_db/` 和 `artifacts/`，前者存放检索块，后者保存结构化文档和图表原图。

替换同名论文或从旧版 `dl_meta` 索引重建时，先确认 `papers/` 中有全部所需的 PDF。停止服务，将上述两个目录一起移到备份位置，再运行建库命令。重建会重新调用模型生成图表描述。

## 启动服务

已有索引后，任选一种方式启动。以下示例都只监听本机的 `127.0.0.1:8000`。

用 **Docker Compose** 启动时，容器挂载本机的 `chroma_db/`、`artifacts/`、`papers/` 和 `input/`，通过 `hf_cache` 卷保留模型缓存。首次启动需要下载模型，请等待服务状态变为 `healthy`。

```powershell
docker compose up -d --build
docker compose ps
```

也可以直接在**本机 Python 环境**中启动服务。

```powershell
.\.venv\Scripts\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

## 提问与上传

打开 [接口文档](http://127.0.0.1:8000/docs) 即可试用。`GET /health` 返回 `{"status":"ok"}` 表示服务已就绪。

### 提问 `POST /answer`

`question` 必填，`answer_unit` 可省略。下面的示例使用比赛论文 `luccioni2025c`。

```json
{
  "question": "在分析的 100 篇新闻中，有多少比例提到了每次 ChatGPT 查询耗电 3 Wh 或耗电量是谷歌搜索的 10 倍？",
  "answer_unit": "percent"
}
```

回答跟随提问语言。同一篇论文的页码会合并、去重并升序排列。以下为响应示例。

```json
{
  "answer": "100 篇新闻中有 53% 提到了这两种说法中的至少一种。",
  "citations": [
    {
      "paper_id": "luccioni2025c",
      "url": "https://arxiv.org/pdf/2506.15572v1",
      "pages": [5]
    }
  ]
}
```

证据不足时，`answer` 会说明原因，`citations` 为空数组。引用页码表示证据块覆盖的页面。

### 上传 `POST /ingest`

上传时将 PDF 编码成 Base64，来源链接 `url` 可省略。将示例中的 `.\new-paper.pdf` 换成要上传的文件路径。

```powershell
$pdf = Get-Item .\new-paper.pdf
$body = @{
    filename = $pdf.Name
    content_base64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($pdf.FullName))
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ingest -ContentType 'application/json; charset=utf-8' -Body $body
```

入库成功后，服务刷新检索器，返回论文编号 `paper_id`、状态 `status`（`indexed`）和新增块数 `chunks_added`。同名文件不会覆盖磁盘上的 PDF，已入库的论文返回 `skipped`，新增块数为 0。

即使跳过建库，非空的 `url` 也会更新当前进程的链接。要在重启后保留链接，请将论文编号和链接写入 `input/metadata.csv`。

<details>
<summary>接入本地 Dify 对话流</summary>

以下配置适用于使用 Docker Desktop、WSL 2 和 Ubuntu 部署的 Dify 1.20.0。先确认 WattBot 服务已就绪。

1. 在 Dify 的 `.env` 中设置 `SSRF_PROXY_ALLOW_PRIVATE_DOMAINS=host.docker.internal`，让请求代理能够访问宿主机上的服务。
2. 新建对话流（Chatflow），将用户问题绑定到模板转换节点的 `question` 变量。用 `{"question": {{ question | tojson }}}` 生成请求体，保留引号和换行。
3. 在 HTTP 请求节点中选择 `POST`，向 `http://host.docker.internal:8000/answer` 发送 JSON。状态码为 `200` 时解析 `answer` 和 `citations`，其他状态码返回服务异常提示。
4. 将原文链接与页码组合成 `原文链接#page=页码`，和答案一起返回。链接为空时只展示论文编号和页码。

</details>

## 批量预测与评测

题库至少需要 `id,question,answer_unit` 三列。批量预测按比赛格式用英文作答，无需启动 FastAPI。下面两条命令复用已有索引，分别生成验证集和测试集预测。若要先补齐 `papers/` 中尚未入库的论文再预测，将 `wattbot_simple.predict` 换成 `wattbot_simple.main`。

```powershell
.\.venv\Scripts\python.exe -m wattbot_simple.predict .\input\train_QA.csv .\submission_train_01.csv
.\.venv\Scripts\python.exe -m wattbot_simple.predict .\input\test_Q.csv .\submission_test_01.csv
```

- **续跑**时重复原命令。已保存的题号应与本次题目顺序从第一题起一一对应，全部完成时程序直接退出。
- **重新评测**或改变模型设置时，使用新的输出文件名，例如 `submission_test_02.csv`。程序不会因参数或题目内容变化自动重算。
- **调试**时可在第二条命令末尾加 `--ids q002 q005`，按指定顺序处理两道测试题，另用独立输出文件。`--thinking` 支持 `none`（默认）、`low`、`high` 和 `max`。

证据不足时，提交文件中的 `answer_value`、`ref_id`、`ref_url` 和 `supporting_materials` 都填 `is_blank`。给新预测评分时，将[评分命令](reports/验证集评测/验证集评测报告.md#复算归档成绩)中的归档路径替换为 `.\submission_train_01.csv`。

### 用时与费用

程序在输出文件旁逐题记录用时和用量，例如 `submission_train_01_cost.json`。计时从查询规划到答案校验结束，不含建库、批次初始化和文件写入。失败和纠错请求已返回的用量也会计入，整题未收到用量的尝试单独计数。

程序和历史报告均按固定单价估算预测费用，实际结算以服务商账单为准。

```text
估算费用（元）=（缓存命中输入词元 × 0.04 + 未命中输入词元 × 2 + 输出词元 × 8）/ 1,000,000
```

## 单元测试

测试使用模拟组件，可离线运行，无需模型密钥。

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 项目目录

```text
src/wattbot_simple/
├── ingest.py       PDF 解析、图表描述和分块
├── index.py        建库与打开索引
├── retrieve.py     查询规划、混合检索和重排
├── generate.py     图文证据、作答和校验
├── model.py        模型客户端和图片输入
├── predict.py      批量预测与断点续跑
├── cost.py         用量和费用记录
└── main.py         建库后执行批量预测
service/app.py      FastAPI 服务
tests/              离线单元测试
reports/            评测报告与归档结果
```
