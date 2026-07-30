"""
企业私有化 RAG 智能问答知识库系统 - 项目总入口
支持三种启动模式：
1. python main.py api       - 启动 FastAPI 服务
2. python main.py ui         - 启动 Gradio Web UI
3. python main.py all        - 同时启动 API + UI
4. python main.py ingest     - 命令行文档批量入库
"""

import os
import sys
import argparse
import threading
import time

from config.settings import settings
from utils.logger import setup_logger
from loguru import logger


def start_api_server():
    """启动 FastAPI API 服务"""
    import uvicorn
    logger.info(f"启动 API 服务: http://{settings.API_HOST}:{settings.API_PORT}")
    uvicorn.run(
        "api_server.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level=settings.LOG_LEVEL.lower(),
        reload=False,
    )


def start_web_ui():
    """启动 Gradio Web UI"""
    from web_ui.app import create_admin_ui
    logger.info("启动 Gradio 管理后台: http://0.0.0.0:7860")
    demo = create_admin_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )


def cmd_ingest(directory: str):
    """命令行文档批量入库"""
    from pathlib import Path
    from rag_chain.chain import rag_chain

    dir_path = Path(directory)
    if not dir_path.exists():
        logger.error(f"目录不存在: {directory}")
        sys.exit(1)

    supported_exts = settings.ALLOWED_EXTENSIONS
    files = []
    for ext in supported_exts:
        files.extend(dir_path.glob(f"*.{ext}"))

    if not files:
        logger.warning(f"目录中未找到支持的文件: {supported_exts}")
        sys.exit(1)

    logger.info(f"找到 {len(files)} 个文档，开始批量入库...")
    results = rag_chain.ingest_documents_batch([str(f) for f in files])

    success_count = sum(1 for r in results if r.get("success"))
    total_chunks = sum(r.get("chunk_count", 0) for r in results if r.get("success"))

    logger.info(f"批量入库完成: 成功 {success_count}/{len(files)} 个文件, 共 {total_chunks} 个文档块")

    for r in results:
        status = "[OK]" if r.get("success") else "[FAIL]"
        logger.info(f"  {status} {r.get('file_name', 'unknown')}: {r.get('chunk_count', 0)} chunks")


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        description="企业私有化 RAG 智能问答知识库系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
启动示例:
  python main.py api          # 仅启动 API 服务 (端口 8000)
  python main.py ui           # 仅启动 Web UI (端口 7860)
  python main.py all          # 同时启动 API + Web UI
  python main.py ingest ./docs  # 将 ./docs 目录下文档批量入库
        """,
    )

    parser.add_argument(
        "mode",
        nargs="?",
        default="api",
        choices=["api", "ui", "all", "ingest"],
        help="运行模式: api(API服务), ui(Web管理后台), all(全部), ingest(文档批量入库)",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default="./data/documents",
        help="ingest 模式下的文档目录路径",
    )

    args = parser.parse_args()

    # 初始化日志和目录
    setup_logger()
    settings.ensure_directories()

    logger.info("=" * 60)
    logger.info("企业私有化 RAG 智能问答知识库系统 v1.0.0")
    logger.info("=" * 60)

    if args.mode == "ingest":
        # 文档批量入库
        cmd_ingest(args.directory)
    elif args.mode == "api":
        # 仅启动 API 服务
        start_api_server()
    elif args.mode == "ui":
        # 仅启动 Web UI
        start_web_ui()
    elif args.mode == "all":
        # 同时启动 API 和 UI
        api_thread = threading.Thread(target=start_api_server, daemon=True)
        api_thread.start()
        time.sleep(2)  # 等待 API 服务就绪
        start_web_ui()


if __name__ == "__main__":
    main()