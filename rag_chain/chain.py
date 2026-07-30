"""
RAG 完整链路 - 整合检索、重排、生成、引用溯源的完整问答流程
核心流程：用户提问 → 向量检索 → 重排序 → 构建Prompt → LLM生成 → 附加引用
"""

import time
from typing import List, Dict, Optional, Any
from datetime import datetime

from loguru import logger

from config.settings import settings
from document_loader.loader import document_loader
from text_splitter.chunker import text_chunker
from text_splitter.deduplicator import text_deduplicator
from text_splitter.desensitizer import text_desensitizer
from vector_store.store import get_vector_store
from vector_store.embeddings import get_embedding_model
from vector_store.reranker import get_reranker
from llm_infer.client import llm_client


# ============================================================
# RAG Prompt 模板 - 严格约束 LLM 仅基于检索上下文回答
# ============================================================

RAG_SYSTEM_PROMPT = """你是一个企业私有知识库助手，严格遵循以下规则回答用户问题：

【核心规则】
1. 你只能根据下方提供的【参考资料】来回答问题，禁止使用任何外部知识或你的训练数据
2. 如果【参考资料】中不包含回答所需的信息，你必须直接回复："抱歉，根据当前知识库中的内容，我无法回答您的问题。请尝试更换提问方式，或联系管理员补充相关文档。"
3. 严禁编造、猜测、或补充参考资料中没有的内容
4. 回答时必须在每个观点后标注引用来源，格式为：[来源: 文件名, 片段X]

【回答格式要求】
1. 先给出简洁的核心答案
2. 再分点详细说明（如有多个要点）
3. 每个要点后标注引用来源
4. 结尾列出所有引用的文档来源清单

【参考资料】
{context}

【用户问题】
{question}

请基于以上规则和参考资料，给出你的回答："""


class RAGChain:
    """
    RAG 完整链路：整合检索→重排→生成→引用溯源的完整问答流程
    """

    def __init__(self):
        """初始化 RAG 链路"""
        self._vector_store = get_vector_store()
        self._embedding_model = get_embedding_model()
        self._reranker = get_reranker()
        self._conversation_store: Dict[str, List[Dict]] = {}  # 会话历史存储

    def query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: int = None,
        rerank_top_n: int = None,
        use_rerank: bool = True,
        include_history: bool = True,
    ) -> Dict[str, Any]:
        """
        执行 RAG 问答
        Args:
            question: 用户问题
            conversation_id: 会话ID（用于多轮对话记忆）
            top_k: 向量检索返回数量
            rerank_top_n: 重排后返回数量
            use_rerank: 是否启用重排序
            include_history: 是否包含历史对话上下文
        Returns:
            {
                "answer": str,          # 回答文本
                "sources": List[Dict],  # 引用来源
                "conversation_id": str, # 会话ID
                "elapsed_time": float,  # 耗时
            }
        """
        start_time = time.time()
        top_k = top_k or settings.VECTOR_TOP_K
        rerank_top_n = rerank_top_n or settings.RERANK_TOP_N

        # 1. 输入安全检查
        question = self._sanitize_input(question)

        # 2. 向量检索
        logger.info(f"RAG查询: '{question[:80]}...'")
        search_results = self._vector_store.search(question, top_k=top_k)

        if not search_results:
            logger.warning("未检索到相关文档")
            return self._build_response(
                "抱歉，未在知识库中找到与您问题相关的文档。请尝试更换提问方式。",
                [],
                conversation_id,
                time.time() - start_time,
            )

        # 3. 重排序（可选）
        if use_rerank and len(search_results) > 1:
            try:
                search_results = self._reranker.rerank(question, search_results, top_n=rerank_top_n)
            except Exception as e:
                logger.warning(f"重排序失败，使用原始检索结果: {e}")
                search_results = search_results[:rerank_top_n]

        # 4. 构建上下文
        context = self._build_context(search_results)

        # 5. 构建 Prompt
        prompt = RAG_SYSTEM_PROMPT.format(context=context, question=question)

        # 6. 获取历史对话（用于多轮记忆）
        messages = [{"role": "system", "content": prompt}]
        if include_history and conversation_id:
            history = self._conversation_store.get(conversation_id, [])
            if history:
                # 限制历史轮数，防止上下文过长
                recent_history = history[-3:]  # 保留最近3轮对话
                messages = [{"role": "system", "content": prompt}]
                for h in recent_history:
                    messages.append({"role": "user", "content": h["question"]})
                    messages.append({"role": "assistant", "content": h["answer"]})

        messages.append({"role": "user", "content": question})

        # 7. LLM 生成
        try:
            result = llm_client.chat(messages, temperature=settings.LLM_TEMPERATURE)
            answer = ""
            if result.get("choices"):
                answer = result["choices"][0].get("message", {}).get("content", "")
        except Exception as e:
            logger.error(f"LLM 生成失败: {e}")
            # 如果 LLM 不可用，返回仅检索结果
            answer = self._fallback_answer(question, search_results)

        if not answer:
            answer = "抱歉，AI 模型生成回答失败，请稍后重试。"

        # 8. 构建引用来源
        sources = self._extract_sources(search_results)

        # 9. 保存会话历史
        if conversation_id:
            if conversation_id not in self._conversation_store:
                self._conversation_store[conversation_id] = []
            self._conversation_store[conversation_id].append({
                "question": question,
                "answer": answer,
                "sources": sources,
                "timestamp": datetime.now().isoformat(),
            })
            # 限制最大历史轮数
            if len(self._conversation_store[conversation_id]) > 20:
                self._conversation_store[conversation_id] = self._conversation_store[conversation_id][-20:]

        elapsed = round(time.time() - start_time, 3)
        logger.info(f"RAG查询完成，耗时: {elapsed}s")

        return self._build_response(answer, sources, conversation_id, elapsed)

    def query_stream(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: int = None,
        rerank_top_n: int = None,
    ):
        """
        流式 RAG 问答（生成器）
        Yields:
            (event_type, data) 元组
            event_type: "chunk"(文本片段) / "sources"(引用来源) / "done"(完成)
        """
        top_k = top_k or settings.VECTOR_TOP_K
        rerank_top_n = rerank_top_n or settings.RERANK_TOP_N

        question = self._sanitize_input(question)

        # 检索
        search_results = self._vector_store.search(question, top_k=top_k)
        if not search_results:
            yield ("chunk", "抱歉，未在知识库中找到与您问题相关的文档。")
            yield ("sources", [])
            yield ("done", None)
            return

        # 重排序
        try:
            search_results = self._reranker.rerank(question, search_results, top_n=rerank_top_n)
        except Exception as e:
            logger.warning(f"重排序失败: {e}")
            search_results = search_results[:rerank_top_n]

        context = self._build_context(search_results)
        prompt = RAG_SYSTEM_PROMPT.format(context=context, question=question)

        messages = [{"role": "system", "content": prompt}]
        if conversation_id:
            history = self._conversation_store.get(conversation_id, [])[-3:]
            for h in history:
                messages.append({"role": "user", "content": h["question"]})
                messages.append({"role": "assistant", "content": h["answer"]})
        messages.append({"role": "user", "content": question})

        # 流式生成
        full_answer = ""
        try:
            for chunk in llm_client.chat_stream(messages):
                full_answer += chunk
                yield ("chunk", chunk)
        except Exception as e:
            logger.error(f"LLM 流式生成失败: {e}")
            if not full_answer:
                full_answer = self._fallback_answer(question, search_results)
                yield ("chunk", full_answer)

        # 引用来源
        sources = self._extract_sources(search_results)
        yield ("sources", sources)

        # 保存会话
        if conversation_id:
            if conversation_id not in self._conversation_store:
                self._conversation_store[conversation_id] = []
            self._conversation_store[conversation_id].append({
                "question": question,
                "answer": full_answer,
                "sources": sources,
                "timestamp": datetime.now().isoformat(),
            })

        yield ("done", None)

    def ingest_document(self, file_path: str) -> Dict[str, Any]:
        """
        文档入库完整流程：加载 → 分块 → 脱敏 → 去重 → 向量化 → 入库
        Args:
            file_path: 文档文件路径
        Returns:
            处理结果统计
        """
        start_time = time.time()

        # 1. 加载文档
        doc = document_loader.load_file(file_path)
        if not doc:
            return {"success": False, "error": "文档加载失败", "file_path": file_path}

        # 2. 文本分块
        chunks = text_chunker.chunk_text(doc["text"], doc["metadata"])
        if not chunks:
            return {"success": False, "error": "文本分块失败", "file_path": file_path}

        # 3. 敏感信息脱敏
        if settings.ENABLE_DESENSITIZE:
            chunks = text_desensitizer.desensitize_chunks(chunks)

        # 4. 文本去重
        chunks = text_deduplicator.deduplicate(chunks)

        if not chunks:
            return {"success": False, "error": "文档去重后无有效内容", "file_path": file_path}

        # 5. 向量化 + 入库
        ids = self._vector_store.add_documents(chunks)

        elapsed = round(time.time() - start_time, 3)
        logger.info(f"文档入库完成: {file_path} → {len(ids)} 个向量块, 耗时: {elapsed}s")

        return {
            "success": True,
            "file_name": doc["metadata"]["file_name"],
            "chunk_count": len(ids),
            "elapsed_time": elapsed,
            "file_path": file_path,
        }

    def ingest_documents_batch(self, file_paths: List[str]) -> List[Dict]:
        """
        批量文档入库
        Args:
            file_paths: 文件路径列表
        Returns:
            每个文件的处理结果
        """
        results = []
        for fp in file_paths:
            result = self.ingest_document(fp)
            results.append(result)
        return results

    def delete_document(self, file_name: str) -> int:
        """
        从知识库中删除指定文档
        Args:
            file_name: 文件名
        Returns:
            删除的文档块数量
        """
        return self._vector_store.delete_by_file(file_name)

    def clear_knowledge_base(self):
        """清空知识库"""
        self._vector_store.clear()
        self._conversation_store.clear()

    def get_knowledge_base_stats(self) -> Dict:
        """获取知识库统计信息"""
        return self._vector_store.get_stats()

    def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        """获取会话历史"""
        return self._conversation_store.get(conversation_id, [])

    def get_all_conversations(self) -> Dict[str, List[Dict]]:
        """获取所有会话"""
        return self._conversation_store

    def delete_conversation(self, conversation_id: str):
        """删除指定会话"""
        if conversation_id in self._conversation_store:
            del self._conversation_store[conversation_id]

    # ==================== 内部方法 ====================

    def _sanitize_input(self, text: str) -> str:
        """
        输入安全检查与截断
        Args:
            text: 原始输入
        Returns:
            处理后的安全文本
        """
        if not text:
            return ""

        # 截断超长输入
        if len(text) > settings.MAX_INPUT_LENGTH:
            logger.warning(f"输入超长 ({len(text)}字符)，已截断至 {settings.MAX_INPUT_LENGTH} 字符")
            text = text[:settings.MAX_INPUT_LENGTH]

        # 脱敏处理
        if settings.ENABLE_DESENSITIZE:
            text, _ = text_desensitizer.desensitize(text)

        return text.strip()

    def _build_context(self, search_results: List[Dict]) -> str:
        """
        构建检索上下文文本
        Args:
            search_results: 检索结果列表
        Returns:
            格式化的上下文文本
        """
        if not search_results:
            return "（无参考资料）"

        context_parts = []
        for i, result in enumerate(search_results, 1):
            file_name = result.get("metadata", {}).get("file_name", "未知文档")
            text = result.get("text", "")
            score = result.get("score", 0)
            rerank_score = result.get("rerank_score")
            score_str = f"相似度: {score:.2f}"
            if rerank_score is not None:
                score_str += f", 重排分: {rerank_score:.2f}"

            context_parts.append(
                f"[片段{i}] 来源: {file_name} | {score_str}\n{text}\n"
            )

        return "\n---\n".join(context_parts)

    def _extract_sources(self, search_results: List[Dict]) -> List[Dict]:
        """
        从检索结果中提取引用来源
        Args:
            search_results: 检索结果列表
        Returns:
            引用来源列表
        """
        sources = []
        seen_files = set()
        for i, result in enumerate(search_results, 1):
            file_name = result.get("metadata", {}).get("file_name", "未知文档")
            sources.append({
                "index": i,
                "file_name": file_name,
                "text_preview": result.get("text", "")[:200] + "...",
                "score": result.get("score", 0),
                "rerank_score": result.get("rerank_score"),
            })
        return sources

    def _fallback_answer(self, question: str, search_results: List[Dict]) -> str:
        """
        LLM 不可用时的回退回答（仅展示检索结果摘要）
        Args:
            question: 用户问题
            search_results: 检索结果
        Returns:
            回退回答文本
        """
        if not search_results:
            return "抱歉，未找到相关文档且 AI 服务暂不可用，请稍后重试。"

        answer_parts = ["【注意】AI 推理服务暂不可用，以下为知识库检索结果摘要：\n"]
        for i, result in enumerate(search_results[:3], 1):
            file_name = result.get("metadata", {}).get("file_name", "未知文档")
            text = result.get("text", "")[:300]
            answer_parts.append(f"--- 来源 {i}: {file_name} ---\n{text}\n")

        return "\n".join(answer_parts)

    def _build_response(
        self,
        answer: str,
        sources: List[Dict],
        conversation_id: Optional[str],
        elapsed: float,
    ) -> Dict[str, Any]:
        """构建标准响应格式"""
        return {
            "answer": answer,
            "sources": sources,
            "conversation_id": conversation_id or "",
            "elapsed_time": elapsed,
            "timestamp": datetime.now().isoformat(),
        }


# 全局单例
rag_chain = RAGChain()