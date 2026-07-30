"""
重排序模型 - 对向量检索的初步结果进行精确重排序
自动适配模型类型：CrossEncoder（你已有的 cross-encoder 模型）或 BGE-Reranker
"""

from typing import List, Dict, Optional, Tuple

import torch
import numpy as np
from loguru import logger

from config.settings import settings


class Reranker:
    """
    重排序器：使用 CrossEncoder 或 BGE-Reranker 对初检结果进行精确重排
    自动检测模型类型并选择合适的加载方式：
    - CrossEncoder 模型（如 ms-marco-MiniLM）：使用 sentence_transformers.CrossEncoder
    - BGE-Reranker 模型（如 bge-reranker-large）：使用 FlagEmbedding.FlagReranker
    """

    def __init__(self, model_path: str = None, device: str = None):
        """
        初始化重排序模型
        Args:
            model_path: 模型路径，默认从配置读取
            device: 运行设备 (cpu/cuda)
        """
        self.model_path = model_path or settings.RERANKER_MODEL_PATH

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        logger.info(f"正在加载重排序模型: {self.model_path} (设备: {self.device})")

        # 自动检测模型类型并加载
        self._model_type = None  # "cross_encoder" 或 "bge_reranker"
        self._model = None

        # 优先尝试 CrossEncoder（你已有的模型）
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(
                self.model_path,
                device=self.device,
            )
            self._model_type = "cross_encoder"
            logger.info("重排序模型加载成功 (CrossEncoder 类型)")
            return
        except Exception as e1:
            logger.debug(f"CrossEncoder 加载失败: {e1}")

        # 回退尝试 FlagReranker（BGE-Reranker 模型）
        try:
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(
                self.model_path,
                use_fp16=(device == "cuda"),
                device=self.device,
            )
            self._model_type = "bge_reranker"
            logger.info("重排序模型加载成功 (FlagReranker 类型)")
            return
        except ImportError:
            logger.debug("FlagEmbedding 未安装")
        except Exception as e2:
            logger.debug(f"FlagReranker 加载失败: {e2}")

        # 全部失败
        raise RuntimeError(
            f"无法加载重排序模型: {self.model_path}\n"
            "请确保已安装 sentence-transformers 或 FlagEmbedding"
        )

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_n: int = None,
        return_scores: bool = True,
    ) -> List[Dict]:
        """
        对检索结果进行重排序
        Args:
            query: 查询文本
            documents: 初检结果列表 [{"text": str, "score": float, ...}, ...]
            top_n: 返回前N个结果，默认从配置读取
            return_scores: 是否返回分数
        Returns:
            重排序后的结果列表
        """
        top_n = top_n or settings.RERANK_TOP_N

        if not documents:
            return []

        if self._model_type == "cross_encoder":
            scores = self._rerank_cross_encoder(query, documents)
        else:
            scores = self._rerank_bge(query, documents)

        # 按分数合并排序
        for i, doc in enumerate(documents):
            doc["rerank_score"] = round(float(scores[i]), 4) if i < len(scores) else 0.0

        # 按重排序分数降序排列
        sorted_docs = sorted(documents, key=lambda x: x.get("rerank_score", 0), reverse=True)

        # 截取 top_n
        results = sorted_docs[:top_n]

        if not return_scores:
            for doc in results:
                doc.pop("rerank_score", None)

        logger.info(f"重排序完成: {len(documents)} → {len(results)} 条结果")
        return results

    def _rerank_cross_encoder(self, query: str, documents: List[Dict]) -> List[float]:
        """
        使用 CrossEncoder 进行重排序
        CrossEncoder 直接对 (query, document) 对打分，输出相关性分数
        """
        pairs = [[query, doc["text"]] for doc in documents]
        # CrossEncoder.predict 返回 logits，通过 sigmoid 归一化到 [0, 1]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)
        if isinstance(raw_scores, np.ndarray):
            raw_scores = raw_scores.tolist()
        # Sigmoid 归一化
        scores = [1.0 / (1.0 + np.exp(-s)) for s in raw_scores]
        return scores

    def _rerank_bge(self, query: str, documents: List[Dict]) -> List[float]:
        """
        使用 BGE-Reranker 进行重排序
        """
        pairs = [[query, doc["text"]] for doc in documents]
        scores = self._model.compute_score(pairs, normalize=True)
        if isinstance(scores, float):
            scores = [scores]
        return list(scores)

    def rerank_pairs(
        self,
        query: str,
        texts: List[str],
        top_n: int = None,
    ) -> List[Tuple[str, float]]:
        """
        重排序纯文本列表
        Args:
            query: 查询文本
            texts: 候选文本列表
            top_n: 返回前N个
        Returns:
            [(文本, 分数), ...] 按分数降序排列
        """
        top_n = top_n or settings.RERANK_TOP_N

        if not texts:
            return []

        if self._model_type == "cross_encoder":
            pairs = [[query, text] for text in texts]
            raw_scores = self._model.predict(pairs, show_progress_bar=False)
            if isinstance(raw_scores, np.ndarray):
                raw_scores = raw_scores.tolist()
            scores = [1.0 / (1.0 + np.exp(-s)) for s in raw_scores]
        else:
            pairs = [[query, text] for text in texts]
            scores = self._model.compute_score(pairs, normalize=True)
            if isinstance(scores, float):
                scores = [scores]

        # 排序
        ranked = sorted(
            [(text, float(score)) for text, score in zip(texts, scores)],
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:top_n]


# 全局单例（延迟初始化）
_reranker: Optional[Reranker] = None


def get_reranker() -> Reranker:
    """获取重排序器单例"""
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker