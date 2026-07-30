"""
OpenAI 兼容格式 LLM 客户端 - 对接 Ollama / llama.cpp 本地推理服务
对外提供标准 OpenAI /v1/chat/completions 接口格式
同时支持 Ollama（推荐）和 llama.cpp 两种后端
"""

import json
import time
from typing import List, Dict, Optional, Generator, Any

import httpx
from loguru import logger

from config.settings import settings

# Ollama 默认模型名（可通过 .env 中 LLM_OLLAMA_MODEL 配置）
OLLAMA_MODEL_NAME = "deepseek-r1:8b"


class LLMClient:
    """
    OpenAI 兼容格式的 LLM 客户端
    同时支持 Ollama（推荐）和 llama.cpp 两种后端
    对外兼容标准 OpenAI Chat Completions API 格式
    """

    def __init__(self, model_name: str = None):
        """
        初始化客户端
        Args:
            model_name: Ollama 模型名（如 "qwen2:7b"），llama.cpp 不需要
        """
        self._base_url = settings.llm_server_url
        self._model_name = model_name or OLLAMA_MODEL_NAME
        self._max_tokens = settings.LLM_MAX_TOKENS
        self._temperature = settings.LLM_TEMPERATURE
        self._timeout = httpx.Timeout(120.0, connect=10.0)
        # 检测后端类型：Ollama 端口 11434，llama.cpp 端口 8081
        self._is_ollama = settings.LLM_SERVER_PORT == 11434

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = None,
        temperature: float = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """
        发送聊天请求（非流式）
        Args:
            messages: [{"role": "system/user/assistant", "content": "..."}, ...]
            max_tokens: 最大生成 token 数
            temperature: 温度参数
            stream: 是否流式输出
        Returns:
            OpenAI 兼容格式的响应
        """
        max_tokens = max_tokens or self._max_tokens
        temperature = temperature or self._temperature

        payload = {
            "model": self._model_name if self._is_ollama else "local-model",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }

        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                )
                response.raise_for_status()
                return response.json()

        except httpx.ConnectError:
            logger.error(f"无法连接到 LLM 服务: {self._base_url}")
            raise ConnectionError(
                f"LLM 服务不可用。\n"
                f"Ollama 用户: 请确保 Ollama 正在运行 (ollama serve)\n"
                f"llama.cpp 用户: 请确保 llama-server 已启动\n"
                f"地址: {self._base_url}"
            )
        except httpx.TimeoutException:
            logger.error("LLM 服务请求超时")
            raise TimeoutError("LLM 服务请求超时，请检查模型加载状态")
        except Exception as e:
            logger.error(f"LLM 请求失败: {e}")
            raise

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = None,
        temperature: float = None,
    ) -> Generator[str, None, None]:
        """
        发送流式聊天请求
        Args:
            messages: 消息列表
            max_tokens: 最大 token 数
            temperature: 温度
        Yields:
            生成的文本片段
        """
        max_tokens = max_tokens or self._max_tokens
        temperature = temperature or self._temperature

        payload = {
            "model": self._model_name if self._is_ollama else "local-model",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        try:
            with httpx.Client(timeout=self._timeout) as client:
                with client.stream("POST", f"{self._base_url}/chat/completions", json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                choices = data.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    content = delta.get("content", "")
                                    if content:
                                        yield content
                            except json.JSONDecodeError:
                                continue

        except httpx.ConnectError:
            logger.error(f"无法连接到 LLM 服务: {self._base_url}")
            raise ConnectionError(f"LLM 服务不可用: {self._base_url}")
        except Exception as e:
            logger.error(f"LLM 流式请求失败: {e}")
            raise

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = None,
        temperature: float = None,
    ) -> str:
        """
        简单文本生成接口
        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词
            max_tokens: 最大 token 数
            temperature: 温度
        Returns:
            生成的文本
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        result = self.chat(messages, max_tokens, temperature)
        choices = result.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
        return ""

    def health_check(self) -> bool:
        """检查 LLM 服务是否可用（自动适配 Ollama / llama.cpp）"""
        try:
            with httpx.Client(timeout=5.0) as client:
                if self._is_ollama:
                    # Ollama 健康检查：查询模型列表
                    resp = client.get("http://127.0.0.1:11434/api/tags")
                    return resp.status_code == 200
                else:
                    # llama.cpp 健康检查
                    resp = client.get(f"{self._base_url}/health")
                    return resp.status_code == 200
        except Exception:
            return False


# 全局单例
llm_client = LLMClient()