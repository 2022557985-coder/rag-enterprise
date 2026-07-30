"""
日志工具模块 - 基于 loguru 的统一日志管理
支持控制台输出 + 文件持久化 + 日志轮转
"""

import os
import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from config.settings import settings


def setup_logger(
    log_dir: str = None,
    log_level: str = None,
    retention_days: int = None,
) -> None:
    """
    初始化全局日志系统
    Args:
        log_dir: 日志目录
        log_level: 日志级别
        retention_days: 日志保留天数
    """
    log_dir = log_dir or settings.LOG_DIR
    log_level = log_level or settings.LOG_LEVEL
    retention_days = retention_days or settings.LOG_RETENTION_DAYS

    # 确保日志目录存在
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # 移除默认 handler
    logger.remove()

    # 控制台输出（彩色）
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True,
    )

    # 全部日志文件（按天轮转）
    logger.add(
        os.path.join(log_dir, "rag_{time:YYYY-MM-DD}.log"),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation="00:00",        # 每天午夜轮转
        retention=f"{retention_days} days",
        encoding="utf-8",
        enqueue=True,             # 多进程安全
    )

    # 错误日志单独文件
    logger.add(
        os.path.join(log_dir, "error_{time:YYYY-MM-DD}.log"),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
        level="ERROR",
        rotation="00:00",
        retention=f"{retention_days} days",
        encoding="utf-8",
        enqueue=True,
    )

    logger.info(f"日志系统初始化完成，日志目录: {log_dir}")


def get_logger(name: str = None):
    """
    获取命名 logger
    Args:
        name: logger 名称
    Returns:
        loguru logger 实例
    """
    if name:
        return logger.bind(name=name)
    return logger