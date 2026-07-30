# ============================================================
# 企业私有化 RAG 智能问答知识库系统 - Dockerfile
# 基于 Python 3.11 构建，支持 CPU 推理
# 多阶段构建以减小镜像大小
# ============================================================

# ---------- 第一阶段：构建阶段 ----------
FROM python:3.11-slim-bookworm AS builder

# 设置工作目录
WORKDIR /app

# 安装系统依赖（文档解析所需的库）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpoppler-cpp-dev \
    pkg-config \
    libmagic1 \
    tesseract-ocr \
    tesseract-ocr-chi-sim \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt \
    && pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu

# ---------- 第二阶段：运行阶段 ----------
FROM python:3.11-slim-bookworm

# 安装运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpoppler-cpp-dev \
    libmagic1 \
    tesseract-ocr \
    tesseract-ocr-chi-sim \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 创建非 root 用户
RUN useradd -m -u 1000 raguser

# 设置工作目录
WORKDIR /app

# 从构建阶段复制 Python 包
COPY --from=builder /root/.local /home/raguser/.local

# 设置 PATH
ENV PATH=/home/raguser/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# 复制项目代码
COPY --chown=raguser:raguser . .

# 创建数据目录并设置权限
RUN mkdir -p /app/data/documents /app/data/vector_db /app/data/logs /app/models \
    && chown -R raguser:raguser /app

# 切换到非 root 用户
USER raguser

# 暴露端口
# 8000: FastAPI 服务
# 7860: Gradio Web UI
# 8081: llama.cpp 推理服务
EXPOSE 8000 7860 8081

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 默认启动命令
CMD ["python", "main.py", "all"]