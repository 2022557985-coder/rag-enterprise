"""
中间件模块 - 接口限流、请求队列、请求日志记录
"""

import time
import asyncio
from collections import defaultdict
from typing import Callable

from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from loguru import logger

from config.settings import settings


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    请求限流中间件：基于 IP 的滑动窗口限流
    限制每个 IP 在每分钟内的最大请求数
    """

    def __init__(self, app, max_requests: int = None, window_seconds: int = 60):
        """
        初始化限流中间件
        Args:
            app: FastAPI 应用
            max_requests: 窗口内最大请求数
            window_seconds: 时间窗口（秒）
        """
        super().__init__(app)
        self.max_requests = max_requests or settings.RATE_LIMIT_PER_MINUTE
        self.window_seconds = window_seconds
        self._requests: defaultdict = defaultdict(list)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """处理请求，执行限流检查"""
        # 获取客户端 IP
        client_ip = request.client.host if request.client else "unknown"

        # 跳过健康检查和文档页面的限流
        if request.url.path in ["/health", "/docs", "/openapi.json", "/redoc"]:
            return await call_next(request)

        # 清理过期记录
        now = time.time()
        self._requests[client_ip] = [
            t for t in self._requests[client_ip]
            if now - t < self.window_seconds
        ]

        # 检查是否超限
        if len(self._requests[client_ip]) >= self.max_requests:
            logger.warning(f"限流触发: IP={client_ip}, 请求数={len(self._requests[client_ip])}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"请求过于频繁，请稍后再试（限制: {self.max_requests}次/{self.window_seconds}秒）",
            )

        # 记录当前请求
        self._requests[client_ip].append(now)

        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    请求日志中间件：记录每个请求的方法、路径、耗时、状态码
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """记录请求日志"""
        start_time = time.time()
        method = request.method
        path = request.url.path
        client_ip = request.client.host if request.client else "unknown"

        # 执行请求
        response = await call_next(request)

        # 计算耗时
        elapsed = round((time.time() - start_time) * 1000, 2)  # 毫秒

        # 记录日志
        log_msg = f"{method} {path} | {client_ip} | {response.status_code} | {elapsed}ms"
        if response.status_code >= 400:
            logger.warning(log_msg)
        else:
            logger.info(log_msg)

        return response


class RequestQueueMiddleware(BaseHTTPMiddleware):
    """
    请求队列中间件：使用信号量控制并发请求数量
    防止高并发时 LLM 推理服务过载
    """

    def __init__(self, app, max_queue_size: int = None):
        """
        初始化请求队列
        Args:
            app: FastAPI 应用
            max_queue_size: 最大并发请求数
        """
        super().__init__(app)
        self._semaphore = asyncio.Semaphore(max_queue_size or settings.MAX_QUEUE_SIZE)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """使用信号量控制并发"""
        # 只对问答接口进行排队控制
        if request.url.path in ["/v1/chat/completions", "/api/chat"]:
            async with self._semaphore:
                return await call_next(request)
        return await call_next(request)