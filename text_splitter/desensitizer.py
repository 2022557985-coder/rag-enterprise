"""
敏感数据脱敏器 - 使用正则表达式识别并脱敏文本中的敏感信息
支持：手机号、身份证号、邮箱、银行卡号、IP地址等
"""

import re
from typing import List, Dict, Tuple

from loguru import logger


class TextDesensitizer:
    """
    文本脱敏器：识别并替换文本中的敏感信息
    支持类型：手机号、身份证、邮箱、银行卡、IP地址
    """

    # 脱敏规则定义 (正则模式, 替换格式, 描述)
    RULES = [
        # 中国手机号 (11位，1开头)
        (r'(?<!\d)1[3-9]\d{9}(?!\d)', lambda m: m.group()[:3] + '****' + m.group()[-4:], "手机号"),
        # 中国身份证号 (18位)
        (r'(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)',
         lambda m: m.group()[:6] + '********' + m.group()[-4:], "身份证号"),
        # 电子邮箱
        (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
         lambda m: m.group()[0] + '***@' + m.group().split('@')[1] if len(m.group()) > 2 else '***@***', "邮箱"),
        # 银行卡号 (16-19位)
        (r'(?<!\d)\d{16,19}(?!\d)',
         lambda m: m.group()[:4] + ' **** **** ' + m.group()[-4:], "银行卡号"),
        # IP地址
        (r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
         lambda m: re.sub(r'\.\d+\.', '.*.', m.group()), "IP地址"),
        # 固定电话
        (r'(?<!\d)(?:0\d{2,3}-)?\d{7,8}(?!\d)',
         lambda m: m.group()[:3] + '****' + m.group()[-2:] if len(m.group()) > 5 else '****', "固定电话"),
    ]

    def __init__(self):
        """初始化脱敏器"""
        # 预编译正则表达式以提高性能
        self._compiled_rules = [
            (re.compile(pattern), replacer, desc)
            for pattern, replacer, desc in self.RULES
        ]

    def desensitize(self, text: str) -> Tuple[str, Dict[str, int]]:
        """
        对文本进行敏感信息脱敏
        Args:
            text: 原始文本
        Returns:
            (脱敏后文本, 脱敏统计 {"手机号": 2, "身份证号": 1, ...})
        """
        if not text:
            return text, {}

        result = text
        stats = {}

        for pattern, replacer, desc in self._compiled_rules:
            matches = pattern.findall(result)
            if matches:
                result = pattern.sub(replacer, result)
                stats[desc] = len(matches)

        if stats:
            logger.debug(f"脱敏完成: {stats}")
        return result, stats

    def desensitize_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        批量对文本块进行脱敏处理
        Args:
            chunks: [{"text": str, "metadata": dict}, ...]
        Returns:
            脱敏后的文本块列表
        """
        total_stats = {}
        for chunk in chunks:
            original = chunk.get("text", "")
            desensitized, stats = self.desensitize(original)
            chunk["text"] = desensitized
            # 在 metadata 中记录脱敏信息
            if stats:
                chunk["metadata"]["desensitized"] = stats
                for k, v in stats.items():
                    total_stats[k] = total_stats.get(k, 0) + v

        if total_stats:
            logger.info(f"批量脱敏完成: {total_stats}")
        return chunks

    def contains_sensitive(self, text: str) -> bool:
        """
        检查文本是否包含敏感信息
        Args:
            text: 待检查文本
        Returns:
            是否包含敏感信息
        """
        for pattern, _, _ in self._compiled_rules:
            if pattern.search(text):
                return True
        return False

    def get_sensitive_info(self, text: str) -> Dict[str, List[str]]:
        """
        获取文本中的敏感信息列表（用于审计）
        Args:
            text: 原始文本
        Returns:
            {"手机号": ["138****1234"], ...}
        """
        result = {}
        for pattern, _, desc in self._compiled_rules:
            matches = pattern.findall(text)
            if matches:
                result[desc] = matches
        return result


# 全局单例
text_desensitizer = TextDesensitizer()