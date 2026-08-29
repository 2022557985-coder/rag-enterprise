# 私有化部署的 RAG 问答知识库系统

基于 RAG（检索增强生成）的私有化问答知识库系统，支持完全本地部署，数据无需上传到公网。

## 功能特性

- **完全私有化部署**：所有文档、向量、大模型均在本地运行，不向公网上传任何数据
- **回答可溯源**：回答强制引用检索到的原文片段、文件名与页码，便于核对来源，降低凭空生成内容的风险
- **多格式文档支持**：PDF、Word、Excel、Markdown、TXT 批量上传解析
- **RAG 问答**：检索 → 重排序 → 大模型生成 → 引用溯源
- **多轮对话记忆**：支持带上下文记忆的多轮对话
- **RBAC 权限管理**：管理员 / 普通员工角色分离
- **OpenAI 兼容接口**：对外提供标准 `/v1/chat/completions` 接口
- **Docker 部署**：`docker-compose up -d` 即可启动服务

## 技术栈

| 层级 | 技术选型 |
|------|----------|
| 文档解析 | Unstructured-IO、PyPDF2、python-docx、MarkItDown、openpyxl |
| 文本处理 | RecursiveCharacterTextSplitter、SimHash 去重、正则脱敏 |
| 向量检索 | BGE-large-zh-v1.5 嵌入模型、Chroma 向量库 |
| 重排序 | BGE-Reranker-large |
| 大模型推理 | llama.cpp + Qwen2-7B-Instruct（GGUF 4bit 量化） |
| 后端服务 | FastAPI + JWT 鉴权 + 限流 + 日志 |
| 前端界面 | Gradio 管理后台 |
| 容器化部署 | Docker + docker-compose |

## 项目目录结构

```text
rag-enterprise/
├── config/                          # 配置管理
│   ├── __init__.py
│   └── settings.py                  # 全局配置（从 .env 读取）
├── document_loader/                 # 文档解析层
│   ├── __init__.py
│   └── loader.py                    # 文件加载器（PDF/Word/Excel/MD/TXT）
├── text_splitter/                   # 文本处理层
│   ├── __init__.py
│   ├── chunker.py                   # 递归分块 + 语义分块
│   ├── deduplicator.py              # SimHash 文本去重
│   └── desensitizer.py              # 敏感数据脱敏
├── vector_store/                    # 向量检索层
│   ├── __init__.py
│   ├── embeddings.py                # BGE-large 嵌入模型
│   ├── store.py                     # Chroma 向量库封装
│   └── reranker.py                  # BGE-Reranker 重排序
├── llm_infer/                       # LLM 推理层
│   ├── __init__.py
│   ├── server.py                    # llama.cpp 服务管理
│   └── client.py                    # OpenAI 兼容客户端
├── rag_chain/                       # RAG 完整链路
│   ├── __init__.py
│   └── chain.py                     # 检索 → 重排 → 生成 → 引用
├── api_server/                      # 后端 API 服务
│   ├── __init__.py
│   ├── main.py                      # FastAPI 主入口
│   ├── auth.py                      # AK 鉴权 + RBAC 权限
│   ├── routes.py                    # 全部 API 路由
│   ├── models.py                    # Pydantic 数据模型
│   └── middleware.py                # 限流 + 请求队列 + 日志
├── web_ui/                          # Gradio 前端
│   ├── __init__.py
│   └── app.py                       # 管理后台页面
├── utils/                           # 工具模块
│   ├── __init__.py
│   ├── logger.py                    # 日志持久化
│   ├── desensitize.py               # 脱敏工具函数
│   └── auth_utils.py                # 权限工具函数
├── data/                            # 数据目录（运行时生成）
│   ├── documents/                   # 上传文档存储
│   ├── vector_db/                   # Chroma 向量库持久化
│   └── logs/                        # 日志文件
├── models/                          # 模型文件目录
├── .env                             # 环境变量配置
├── Dockerfile                       # Docker 镜像构建
├── docker-compose.yml               # 一键容器化启动
├── requirements.txt                 # Python 依赖
├── main.py                          # 项目总入口
└── README.md                        # 本文档
```

## 环境依赖

### 系统要求

- Python 3.10+
- 内存：建议 16 GB 及以上（运行 Qwen-7B 量化模型需要）
- 硬盘：建议 20 GB 及以上（模型文件 + 向量库存储）
- 操作系统：Linux / macOS / Windows（WSL2）

### 模型下载

部署前需下载以下模型文件到 `models/` 目录：

#### 1. BGE-large-zh-v1.5 嵌入模型

```bash
# 方式一：使用 HuggingFace 镜像
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-large-zh-v1.5', local_dir='./models/bge-large-zh-v1.5')
"

# 方式二：使用 ModelScope 镜像（国内推荐）
pip install modelscope
python -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-large-zh-v1.5', cache_dir='./models/bge-large-zh-v1.5')
"
```

#### 2. BGE-Reranker-large 重排模型

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-reranker-large', local_dir='./models/bge-reranker-large')
"
```

#### 3. Qwen2-7B-Instruct GGUF 量化模型

```bash
# 下载 Q4_K_M 量化版本（约 4.4 GB，推荐）
# HuggingFace 地址: https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF
wget https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF/resolve/main/qwen2-7b-instruct-q4_k_m.gguf \
  -O ./models/qwen2-7b-instruct-q4_k_m.gguf
```

### 安装 llama.cpp

```bash
# 克隆并编译 llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build && cd build
cmake .. -DLLAMA_CURL=OFF
cmake --build . --config Release -j$(nproc)
```

## 快速开始

### 方式一：Docker 一键部署（推荐）

```bash
# 1. 克隆项目
git clone <your-repo> rag-enterprise
cd rag-enterprise

# 2. 下载模型文件到 models/ 目录
# （参考上方"模型下载"章节）

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 修改管理员密码等配置

# 4. 一键启动
docker-compose up -d

# 5. 查看服务状态
docker-compose ps

# 6. 访问服务
# API 文档: http://localhost:8000/docs
# 管理后台: http://localhost:7860
```

### 方式二：本地开发部署

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 修改配置

# 4. 下载模型文件（参考上方章节）

# 5. 启动 llama.cpp 推理服务
cd llama.cpp/build/bin
./llama-server -m /path/to/qwen2-7b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8081 -c 4096 -ngl 0 --chat-template qwen

# 6. 启动 RAG 系统（新终端）
cd rag-enterprise
python main.py all    # 同时启动 API + Web UI
# 或
python main.py api    # 仅启动 API 服务
python main.py ui     # 仅启动 Web UI
```

### 方式三：文档批量入库

```bash
# 将 ./docs 目录下的所有文档批量入库
python main.py ingest ./docs
```

## 接口调用示例

### 1. 用户登录

```bash
curl -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "admin123456"}'
```

### 2. RAG 问答

```bash
# 使用 JWT Token
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-token>" \
  -d '{"question": "公司年假政策是什么？"}'

# 使用 API Key
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: sk-rag-enterprise-admin-key-2024" \
  -d '{"question": "员工培训流程是什么？"}'
```

### 3. OpenAI 兼容接口

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: sk-rag-enterprise-admin-key-2024" \
  -d '{
    "model": "qwen-rag",
    "messages": [{"role": "user", "content": "公司考勤制度是什么？"}],
    "stream": false
  }'
```

### 4. 文档上传

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -H "Authorization: Bearer <admin-token>" \
  -F "file=@/path/to/employee_handbook.pdf"
```

### 5. 导出问答日志

```bash
curl -X GET http://localhost:8000/api/logs/qa/export \
  -H "Authorization: Bearer <admin-token>" \
  -o qa_logs.xlsx
```

## 企业微信机器人对接

将 OpenAI 兼容接口配置到企业微信机器人：

### 方式一：使用企业微信官方机器人 API

```python
# 在企业微信机器人回调服务中调用
import requests

def handle_message(user_message):
    response = requests.post(
        "http://your-rag-server:8000/v1/chat/completions",
        headers={
            "Content-Type": "application/json",
            "X-API-Key": "sk-rag-enterprise-admin-key-2024",
        },
        json={
            "model": "qwen-rag",
            "messages": [{"role": "user", "content": user_message}],
        },
    )
    return response.json()["choices"][0]["message"]["content"]
```

### 方式二：使用企业微信群机器人 Webhook

```python
# 群机器人配置
WEBHOOK_URL = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_KEY"
RAG_API_URL = "http://your-rag-server:8000/v1/chat/completions"
API_KEY = "sk-rag-enterprise-admin-key-2024"

def query_rag(question):
    resp = requests.post(RAG_API_URL, headers={"X-API-Key": API_KEY},
                        json={"model": "qwen-rag", "messages": [{"role": "user", "content": question}]})
    return resp.json()["choices"][0]["message"]["content"]

# 定时轮询或 Webhook 回调中调用
```

## 配置说明

主要配置项见 `.env` 文件，关键参数说明如下：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| CHUNK_SIZE | 文本分块大小 | 500 |
| CHUNK_OVERLAP | 分块重叠大小 | 50 |
| VECTOR_TOP_K | 向量检索返回数 | 10 |
| RERANK_TOP_N | 重排后返回数 | 5 |
| SIMILARITY_THRESHOLD | 相似度阈值 | 0.35 |
| LLM_N_GPU_LAYERS | GPU 层数（0 = CPU） | 0 |
| RATE_LIMIT_PER_MINUTE | 每分钟请求限制 | 60 |
| MAX_UPLOAD_SIZE_MB | 上传文件最大 MB | 50 |

## API 接口列表

| 方法 | 路径 | 说明 | 权限 |
|------|------|------|------|
| POST | `/api/auth/login` | 用户登录 | 公开 |
| POST | `/api/chat` | RAG 问答 | 登录用户 |
| POST | `/api/chat/stream` | 流式问答 | 登录用户 |
| POST | `/v1/chat/completions` | OpenAI 兼容 | API Key |
| POST | `/api/documents/upload` | 上传文档 | 管理员 |
| POST | `/api/documents/delete` | 删除文档 | 管理员 |
| GET | `/api/documents/list` | 文档列表 | 登录用户 |
| POST | `/api/knowledge-base/clear` | 清空知识库 | 管理员 |
| GET | `/api/knowledge-base/stats` | 知识库统计 | 登录用户 |
| GET | `/api/logs/qa` | 问答日志 | 管理员 |
| GET | `/api/logs/qa/export` | 导出 Excel | 管理员 |
| GET | `/api/conversations` | 会话列表 | 登录用户 |
| GET | `/health` | 健康检查 | 公开 |

## 许可证

MIT License
