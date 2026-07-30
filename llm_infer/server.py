"""
LLM 推理服务 - 基于 llama.cpp 的本地大模型推理封装
支持 OpenAI 兼容格式 API，用于本地 GGUF 量化模型推理
"""

import subprocess
import time
import os
from typing import Optional

import httpx
from loguru import logger

from config.settings import settings


class LLMInferServer:
    """
    llama.cpp 本地推理服务管理
    负责启动/停止 llama.cpp 服务进程，并提供 OpenAI 兼容的调用接口
    """

    def __init__(self):
        """初始化推理服务"""
        self._process: Optional[subprocess.Popen] = None
        self._base_url = settings.llm_server_url
        self._host = settings.LLM_SERVER_HOST
        self._port = settings.LLM_SERVER_PORT

    @property
    def is_running(self) -> bool:
        """检查服务是否在运行"""
        if self._process is None:
            return False
        return self._process.poll() is None

    def start(self) -> bool:
        """
        启动 llama.cpp 推理服务
        Returns:
            是否启动成功
        """
        if self.is_running:
            logger.info("LLM 推理服务已在运行中")
            return True

        model_path = os.path.abspath(settings.LLM_MODEL_PATH)
        if not os.path.exists(model_path):
            logger.error(f"模型文件不存在: {model_path}")
            logger.error("请先下载 Qwen-7B GGUF 模型文件到 models/ 目录")
            return False

        # 构建 llama-server 启动命令
        cmd = [
            settings.LLAMA_CPP_BIN,
            "-m", model_path,
            "--host", self._host,
            "--port", str(self._port),
            "-c", str(settings.LLM_CONTEXT_SIZE),
            "-ngl", str(settings.LLM_N_GPU_LAYERS),
            "--temp", str(settings.LLM_TEMPERATURE),
            "--chat-template", "qwen",  # Qwen 聊天模板
            "--no-mmap", "0",           # 启用内存映射加速
        ]

        logger.info(f"正在启动 LLM 推理服务: {' '.join(cmd)}")

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            # 等待服务就绪
            time.sleep(3)

            if self._process.poll() is not None:
                stderr = self._process.stderr.read() if self._process.stderr else ""
                logger.error(f"LLM 推理服务启动失败: {stderr}")
                return False

            logger.info(f"LLM 推理服务启动成功: {self._base_url}")
            return True

        except FileNotFoundError:
            logger.error(f"llama-server 未找到: {settings.LLAMA_CPP_BIN}")
            logger.error("请安装 llama.cpp 或设置正确的 LLAMA_CPP_BIN 路径")
            return False
        except Exception as e:
            logger.error(f"启动 LLM 推理服务失败: {e}")
            return False

    def stop(self):
        """停止 LLM 推理服务"""
        if self._process and self.is_running:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
            logger.info("LLM 推理服务已停止")
            self._process = None

    def health_check(self) -> bool:
        """
        健康检查：验证 LLM 服务是否可访问
        Returns:
            是否健康
        """
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self._base_url}/health")
                return resp.status_code == 200
        except Exception:
            return False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


# 全局单例
llm_server = LLMInferServer()