"""
脱敏工具函数 - 提供便捷的敏感信息检测和脱敏接口
"""

import re
from typing import Tuple, Dict, List

from text_splitter.desensitizer import text_desensitizer


def desensitize_text(text: str) -> Tuple[str, Dict[str, int]]:
    """
    对文本进行敏感信息脱敏（便捷函数）
    Args:
        text: 原始文本
    Returns:
        (脱敏后文本, 脱敏统计)
    """
    return text_desensitizer.desensitize(text)


def contains_sensitive_info(text: str) -> bool:
    """
    检查文本是否包含敏感信息
    Args:
        text: 待检查文本
    Returns:
        是否包含敏感信息
    """
    return text_desensitizer.contains_sensitive(text)


def detect_sensitive_info(text: str) -> Dict[str, List[str]]:
    """
    检测文本中的敏感信息（用于审计）
    Args:
        text: 原始文本
    Returns:
        {"手机号": ["138****1234"], ...}
    """
    return text_desensitizer.get_sensitive_info(text)


def sanitize_filename(filename: str) -> str:
    """
    清理文件名，移除不安全字符
    Args:
        filename: 原始文件名
    Returns:
        安全的文件名
    """
    # 移除路径分隔符和特殊字符
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # 限制长度
    if len(filename) > 200:
        name, ext = filename.rsplit('.', 1) if '.' in filename else (filename, '')
        filename = name[:195] + (f'.{ext}' if ext else '')
    return filename.strip()