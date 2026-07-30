"""
FastAPI 主入口 - 应用初始化、中间件注册、路由挂载
"""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from loguru import logger

from config.settings import settings
from api_server.routes import router
from api_server.middleware import (
    RateLimitMiddleware,
    RequestLoggingMiddleware,
    RequestQueueMiddleware,
)
from utils.logger import setup_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    启动时：初始化日志、确保目录存在
    关闭时：清理资源
    """
    # 启动
    setup_logger()
    settings.ensure_directories()
    logger.info("=" * 60)
    logger.info("企业私有化 RAG 智能问答知识库系统 启动中...")
    logger.info(f"API 服务: http://{settings.API_HOST}:{settings.API_PORT}")
    logger.info(f"API 文档: http://{settings.API_HOST}:{settings.API_PORT}/docs")
    logger.info(f"LLM 服务: {settings.llm_server_url}")
    logger.info(f"向量库: {settings.CHROMA_PERSIST_DIR}")
    logger.info("=" * 60)

    yield

    # 关闭
    logger.info("RAG 系统正在关闭...")


def create_app() -> FastAPI:
    """
    创建并配置 FastAPI 应用
    Returns:
        配置好的 FastAPI 应用实例
    """
    app = FastAPI(
        title="企业私有化 RAG 智能问答知识库系统",
        description="""
## 功能概述
- **私有化部署**：所有数据、模型均本地运行，数据不上传公网
- **RAG 问答**：基于检索增强生成的智能问答，回答附带引用来源
- **文档管理**：支持 PDF/Word/Excel/Markdown/TXT 批量上传
- **多轮对话**：支持上下文记忆的多轮对话
- **权限管理**：管理员/普通员工 RBAC 权限控制
- **OpenAI 兼容**：对外提供标准 /v1/chat/completions 接口
        """,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS 中间件（允许跨域访问）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 请求日志中间件
    app.add_middleware(RequestLoggingMiddleware)

    # 请求限流中间件
    app.add_middleware(RateLimitMiddleware)

    # 请求队列中间件
    app.add_middleware(RequestQueueMiddleware)

    # 注册路由
    app.include_router(router)

    return app


# 创建应用实例
app = create_app()


def main():
    """启动 API 服务"""
    uvicorn.run(
        "api_server.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level=settings.LOG_LEVEL.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()