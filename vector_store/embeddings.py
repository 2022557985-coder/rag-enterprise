"""
BGE-large 嵌入模型封装 - 本地加载 BGE 模型进行文本向量化
支持 CPU/GPU 自动适配，兼容 sentence-transformers 接口
"""

import os
from typing import List, Optional, Union

import torch
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from config.settings import settings


class EmbeddingModel:
    """
    嵌入模型封装：本地加载 BGE-large-zh-v1.5 模型
    支持 instruction 前缀增强检索效果
    """

    # BGE 模型推荐的查询指令前缀
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_path: str = None, device: str = None):
        """
        初始化嵌入模型
        Args:
            model_path: 模型路径，默认从配置读取
            device: 运行设备 (cpu/cuda)，None 自动选择
        """
        self.model_path = model_path or settings.EMBEDDING_MODEL_PATH

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        logger.info(f"正在加载嵌入模型: {self.model_path} (设备: {self.device})")

        try:
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device,
                trust_remote_code=True,
            )
            # 获取向量维度
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"嵌入模型加载成功，向量维度: {self._dimension}")
        except Exception as e:
            logger.error(f"嵌入模型加载失败: {e}")
            raise

    @property
    def dimension(self) -> int:
        """获取向量维度"""
        return self._dimension

    def embed_query(self, query: str) -> List[float]:
        """
        对查询文本进行向量化（自动添加 instruction 前缀）
        Args:
            query: 查询文本
        Returns:
            向量列表
        """
        if not query or not query.strip():
            logger.warning("查询文本为空")
            return []

        # 添加 BGE 推荐的查询指令前缀
        instructed_query = self.QUERY_INSTRUCTION + query
        embedding = self._model.encode(
            instructed_query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        批量对文档文本进行向量化
        Args:
            texts: 文档文本列表
            batch_size: 批处理大小
        Returns:
            向量列表
        """
        if not texts:
            return []

        # 文档文本不需要 instruction 前缀
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return embeddings.tolist()

    def embed(self, texts: Union[str, List[str]], is_query: bool = False) -> Union[List[float], List[List[float]]]:
        """
        统一的嵌入接口
        Args:
            texts: 单个文本或文本列表
            is_query: 是否为查询文本
        Returns:
            向量或向量列表
        """
        if isinstance(texts, str):
            if is_query:
                return self.embed_query(texts)
            else:
                return self.embed_documents([texts])[0]
        else:
            if is_query:
                return [self.embed_query(t) for t in texts]
            else:
                return self.embed_documents(texts)


# 全局单例（延迟初始化）
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """获取嵌入模型单例"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model