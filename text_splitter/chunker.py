"""
文本分块器 - 实现递归分块与语义分块策略
采用 langchain RecursiveCharacterTextSplitter 做递归分块，
结合句子嵌入相似度做语义边界检测
"""

import re
from typing import List, Dict, Optional

import numpy as np
from loguru import logger
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings


class TextChunker:
    """
    文本分块器：将长文本智能切分为适合向量检索的段落
    策略：
    1. 递归字符分割（RecursiveCharacterTextSplitter）
    2. 语义边界检测（可选）
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None,
    ):
        """
        初始化文本分块器
        Args:
            chunk_size: 分块大小（字符数），默认从配置读取
            chunk_overlap: 分块重叠大小，默认从配置读取
            separators: 分隔符优先级列表
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.separators = separators or [
            "\n\n",    # 段落分隔（双换行）
            "\n",      # 单换行
            "。",      # 中文句号
            "；",      # 中文分号
            "？",      # 中文问号
            "！",      # 中文感叹号
            ".",       # 英文句号
            ";",       # 英文分号
            "?",       # 英文问号
            "!",       # 英文感叹号
            " ",       # 空格
            "",        # 逐字符分割
        ]

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """
        对文本进行递归分块
        Args:
            text: 原始文本
            metadata: 文档元数据（会附加到每个分块）
        Returns:
            [{"text": str, "metadata": dict}, ...]
        """
        if not text or not text.strip():
            logger.warning("分块文本为空")
            return []

        # 使用 langchain 递归分割器进行分块
        chunks = self._splitter.split_text(text)

        # 构建分块结果
        results = []
        base_meta = metadata.copy() if metadata else {}
        for i, chunk_text in enumerate(chunks):
            chunk_meta = base_meta.copy()
            chunk_meta.update({
                "chunk_index": i,
                "chunk_count": len(chunks),
                "chunk_size": len(chunk_text),
            })
            results.append({
                "text": chunk_text.strip(),
                "metadata": chunk_meta,
            })

        logger.info(f"文本分块完成: {len(chunks)} 个分块, 平均大小 {sum(len(c['text']) for c in results)//max(1,len(results))} 字符")
        return results

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        批量对文档进行分块
        Args:
            documents: [{"text": str, "metadata": dict}, ...]
        Returns:
            [{"text": str, "metadata": dict}, ...]
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_text(doc["text"], doc.get("metadata"))
            all_chunks.extend(chunks)
        logger.info(f"批量分块完成: {len(documents)} 个文档 → {len(all_chunks)} 个分块")
        return all_chunks

    def semantic_chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        embedding_fn=None,
        threshold: float = None,
    ) -> List[Dict]:
        """
        基于语义相似度的分块策略（增强版）
        先递归分块，再通过相邻段落的语义相似度决定是否合并
        Args:
            text: 原始文本
            metadata: 元数据
            embedding_fn: 嵌入函数，用于计算语义相似度
            threshold: 相似度阈值，低于此值的相邻段落将被合并
        Returns:
            分块结果列表
        """
        threshold = threshold or settings.SEMANTIC_CHUNK_THRESHOLD

        # 先用递归分块做初步切分
        initial_chunks = self.chunk_text(text, metadata)

        if len(initial_chunks) <= 1 or embedding_fn is None:
            return initial_chunks

        # 语义合并：相邻段落相似度高于阈值时合并
        try:
            chunk_texts = [c["text"] for c in initial_chunks]
            embeddings = embedding_fn(chunk_texts)
            embeddings = np.array(embeddings)

            merged_chunks = []
            current_chunk = initial_chunks[0]

            for i in range(1, len(initial_chunks)):
                # 计算余弦相似度
                sim = np.dot(embeddings[i-1], embeddings[i]) / (
                    np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i]) + 1e-8
                )
                if sim >= threshold:
                    # 相似度高，合并
                    current_chunk["text"] += "\n" + initial_chunks[i]["text"]
                    current_chunk["metadata"]["chunk_size"] = len(current_chunk["text"])
                else:
                    merged_chunks.append(current_chunk)
                    current_chunk = initial_chunks[i]

            merged_chunks.append(current_chunk)

            # 更新索引
            for j, c in enumerate(merged_chunks):
                c["metadata"]["chunk_index"] = j
                c["metadata"]["chunk_count"] = len(merged_chunks)

            logger.info(f"语义分块完成: {len(initial_chunks)} → {len(merged_chunks)} 个分块")
            return merged_chunks

        except Exception as e:
            logger.warning(f"语义分块失败，回退到递归分块: {e}")
            return initial_chunks


# 全局单例
text_chunker = TextChunker()