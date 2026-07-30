"""
Chroma 向量库封装 - 本地文件存储，支持文档的增删查及元数据过滤
基于 ChromaDB 实现高效向量相似度检索
"""

import os
import uuid
from typing import List, Dict, Optional, Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from config.settings import settings
from vector_store.embeddings import get_embedding_model


class VectorStore:
    """
    Chroma 向量库封装：管理文档向量存储与检索
    特性：
    1. 本地文件持久化存储
    2. 支持元数据过滤
    3. 支持按文档增删
    4. 相似度阈值过滤
    """

    def __init__(
        self,
        persist_dir: str = None,
        collection_name: str = "rag_knowledge_base",
    ):
        """
        初始化向量库
        Args:
            persist_dir: 持久化目录
            collection_name: 集合名称
        """
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        self.collection_name = collection_name

        # 确保持久化目录存在
        os.makedirs(self.persist_dir, exist_ok=True)

        # 初始化 Chroma 客户端（本地持久化模式）
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # 获取或创建集合
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # 余弦相似度
        )

        logger.info(f"向量库初始化完成: {self.persist_dir}, 集合: {self.collection_name}")
        logger.info(f"当前文档数: {self._collection.count()}")

    @property
    def count(self) -> int:
        """获取当前文档块数量"""
        return self._collection.count()

    def add_documents(
        self,
        chunks: List[Dict],
        embeddings: Optional[List[List[float]]] = None,
    ) -> List[str]:
        """
        批量添加文档块到向量库
        Args:
            chunks: [{"text": str, "metadata": dict}, ...]
            embeddings: 预计算的向量列表，None 则自动计算
        Returns:
            添加的文档块ID列表
        """
        if not chunks:
            return []

        texts = [c["text"] for c in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        # 如果没有提供预计算向量，则自动计算
        if embeddings is None:
            embed_model = get_embedding_model()
            embeddings = embed_model.embed_documents(texts)

        # 构建元数据
        metadatas = []
        for chunk in chunks:
            meta = chunk.get("metadata", {}).copy()
            # 只保留 Chroma 支持的类型：str, int, float, bool
            clean_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                else:
                    clean_meta[k] = str(v)
            metadatas.append(clean_meta)

        # 添加到 Chroma
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"向量库添加完成: {len(ids)} 个文档块")
        return ids

    def search(
        self,
        query: str,
        top_k: int = None,
        similarity_threshold: float = None,
        filter_metadata: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        向量相似度检索
        Args:
            query: 查询文本
            top_k: 返回数量，默认从配置读取
            similarity_threshold: 相似度阈值，低于此值的结果会被过滤
            filter_metadata: 元数据过滤条件
        Returns:
            [{"id": str, "text": str, "metadata": dict, "score": float}, ...]
        """
        top_k = top_k or settings.VECTOR_TOP_K
        similarity_threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD

        if self._collection.count() == 0:
            logger.warning("向量库为空，无法检索")
            return []

        # 向量化查询
        embed_model = get_embedding_model()
        query_embedding = embed_model.embed_query(query)

        # 执行检索
        where_filter = filter_metadata if filter_metadata else None
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        # 格式化结果
        formatted = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                # Chroma 返回的是余弦距离，需转换为相似度 score = 1 - distance
                distance = results["distances"][0][i] if results.get("distances") else 0
                score = 1.0 - distance

                # 相似度阈值过滤
                if score < similarity_threshold:
                    continue

                formatted.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results.get("documents") else "",
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": round(score, 4),
                })

        logger.info(f"向量检索完成: 查询 '{query[:50]}...' → 返回 {len(formatted)} 条结果")
        return formatted

    def search_by_embedding(
        self,
        embedding: List[float],
        top_k: int = None,
        similarity_threshold: float = None,
    ) -> List[Dict]:
        """
        使用预计算向量进行检索
        Args:
            embedding: 查询向量
            top_k: 返回数量
            similarity_threshold: 相似度阈值
        Returns:
            检索结果列表
        """
        top_k = top_k or settings.VECTOR_TOP_K
        similarity_threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        formatted = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results.get("distances") else 0
                score = 1.0 - distance
                if score < similarity_threshold:
                    continue
                formatted.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results.get("documents") else "",
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": round(score, 4),
                })

        return formatted

    def delete_by_ids(self, ids: List[str]) -> int:
        """
        按 ID 删除文档块
        Args:
            ids: 文档块ID列表
        Returns:
            删除的数量
        """
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        logger.info(f"向量库删除文档块: {len(ids)} 个")
        return len(ids)

    def delete_by_file(self, file_name: str) -> int:
        """
        按文件名删除所有关联的文档块
        Args:
            file_name: 文件名
        Returns:
            删除的数量
        """
        # 查找该文件的所有文档块
        results = self._collection.get(
            where={"file_name": file_name},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info(f"向量库删除文件 [{file_name}]: {len(results['ids'])} 个文档块")
            return len(results["ids"])
        return 0

    def clear(self):
        """清空向量库"""
        count = self._collection.count()
        if count > 0:
            # 删除所有文档
            all_ids = self._collection.get()["ids"]
            if all_ids:
                self._collection.delete(ids=all_ids)
            logger.info(f"向量库已清空，删除 {count} 个文档块")

    def get_all_file_names(self) -> List[str]:
        """获取知识库中所有不重复的文件名"""
        results = self._collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []
        file_names = set()
        for meta in results["metadatas"]:
            if meta and "file_name" in meta:
                file_names.add(meta["file_name"])
        return sorted(list(file_names))

    def get_stats(self) -> Dict[str, Any]:
        """获取向量库统计信息"""
        file_names = self.get_all_file_names()
        return {
            "total_chunks": self._collection.count(),
            "total_files": len(file_names),
            "file_names": file_names,
            "collection_name": self.collection_name,
            "persist_dir": self.persist_dir,
        }


# 全局单例（延迟初始化）
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """获取向量库单例"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store