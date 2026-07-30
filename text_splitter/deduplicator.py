"""
SimHash 文本去重器 - 使用 SimHash 算法对文本块进行近似去重
原理：将文本转换为 SimHash 指纹，通过汉明距离判断相似度
"""

import re
from typing import List, Dict, Set

from loguru import logger
from simhash import Simhash


class TextDeduplicator:
    """
    文本去重器：基于 SimHash 算法去重
    适用于大规模文档库中相似内容的去重
    """

    def __init__(self, hamming_distance: int = 3):
        """
        初始化去重器
        Args:
            hamming_distance: 汉明距离阈值，距离小于此值的文本视为重复
        """
        self.hamming_distance = hamming_distance

    def _compute_simhash(self, text: str) -> Simhash:
        """计算文本的 SimHash 指纹"""
        return Simhash(text)

    def _hamming_distance(self, hash1: Simhash, hash2: Simhash) -> int:
        """计算两个 SimHash 指纹的汉明距离"""
        return hash1.distance(hash2)

    def deduplicate(self, chunks: List[Dict]) -> List[Dict]:
        """
        对文本块列表进行去重
        Args:
            chunks: [{"text": str, "metadata": dict}, ...]
        Returns:
            去重后的文本块列表
        """
        if not chunks:
            return []

        unique_chunks = []
        seen_hashes: List[Simhash] = []
        removed_count = 0

        for chunk in chunks:
            text = chunk.get("text", "").strip()
            if not text:
                removed_count += 1
                continue

            # 文本预处理：去除多余空白、统一标点
            normalized = self._normalize(text)
            current_hash = self._compute_simhash(normalized)

            # 检查是否与已有文本重复
            is_duplicate = False
            for seen_hash in seen_hashes:
                distance = self._hamming_distance(current_hash, seen_hash)
                if distance <= self.hamming_distance:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_chunks.append(chunk)
                seen_hashes.append(current_hash)
            else:
                removed_count += 1

        logger.info(f"文本去重完成: {len(chunks)} → {len(unique_chunks)} 个唯一块, 移除 {removed_count} 个重复")
        return unique_chunks

    def _normalize(self, text: str) -> str:
        """文本标准化预处理"""
        # 去除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 去除特殊控制字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        return text.strip()

    def find_duplicates(self, text: str, existing_texts: List[str]) -> List[int]:
        """
        查找文本在已有文本库中的重复项索引
        Args:
            text: 待检查文本
            existing_texts: 已有文本列表
        Returns:
            重复文本的索引列表
        """
        target_hash = self._compute_simhash(self._normalize(text))
        duplicates = []
        for i, existing in enumerate(existing_texts):
            existing_hash = self._compute_simhash(self._normalize(existing))
            if self._hamming_distance(target_hash, existing_hash) <= self.hamming_distance:
                duplicates.append(i)
        return duplicates


# 全局单例
text_deduplicator = TextDeduplicator()