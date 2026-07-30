"""
API 路由模块 - 全部 FastAPI 接口定义
实现：问答对话、文档管理、知识库管理、问答日志、健康检查等接口
"""

import os
import json
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, Query
from fastapi.responses import StreamingResponse

from loguru import logger

from config.settings import settings
from rag_chain.chain import rag_chain
from llm_infer.client import llm_client
from api_server.models import (
    LoginRequest, LoginResponse, ChatRequest, ChatResponse,
    DocumentUploadResponse, DocumentDeleteRequest, DocumentDeleteResponse,
    KnowledgeBaseStats, APIResponse, HealthCheckResponse,
)
from api_server.auth import auth_manager, AuthManager
from utils.auth_utils import sanitize_filename

# 创建路由
router = APIRouter()

# 问答日志存储（内存中，生产环境应使用数据库）
qa_logs: List[dict] = []


def _save_qa_log(question: str, answer: str, sources: List[dict], conversation_id: str, username: str):
    """保存问答日志"""
    qa_logs.append({
        "id": str(uuid.uuid4()),
        "question": question,
        "answer": answer,
        "sources": sources,
        "conversation_id": conversation_id,
        "timestamp": datetime.now().isoformat(),
        "username": username,
    })
    # 限制日志数量，防止内存溢出
    if len(qa_logs) > 10000:
        qa_logs[:] = qa_logs[-5000:]


# ==================== 认证接口 ====================

@router.post("/api/auth/login", response_model=LoginResponse, tags=["认证"])
async def login(request: LoginRequest):
    """
    用户登录接口
    管理员账号默认从 .env 配置读取
    """
    try:
        result = auth_manager.login(request.username, request.password)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"登录失败: {e}")
        raise HTTPException(status_code=500, detail="登录服务异常")


# ==================== 问答接口 ====================

@router.post("/api/chat", response_model=ChatResponse, tags=["问答"])
async def chat(
    request: ChatRequest,
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    RAG 问答接口（内部格式）
    所有登录用户均可使用
    """
    try:
        result = rag_chain.query(
            question=request.question,
            conversation_id=request.conversation_id,
            top_k=request.top_k,
            use_rerank=request.use_rerank,
        )

        # 保存问答日志
        _save_qa_log(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
            conversation_id=result.get("conversation_id", ""),
            username=user.get("username", "unknown"),
        )

        return ChatResponse(**result)

    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"问答接口异常: {e}")
        raise HTTPException(status_code=500, detail=f"问答服务异常: {str(e)}")


@router.post("/api/chat/stream", tags=["问答"])
async def chat_stream(
    request: ChatRequest,
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    流式 RAG 问答接口（SSE 格式）
    """

    async def event_generator():
        full_answer = ""
        sources = []
        try:
            for event_type, data in rag_chain.query_stream(
                question=request.question,
                conversation_id=request.conversation_id,
                top_k=request.top_k,
            ):
                if event_type == "chunk":
                    full_answer += data
                    yield f"data: {data}\n\n"
                elif event_type == "sources":
                    sources = data
                elif event_type == "done":
                    yield "data: [DONE]\n\n"

            # 保存日志
            _save_qa_log(
                question=request.question,
                answer=full_answer,
                sources=sources,
                conversation_id=request.conversation_id or "",
                username=user.get("username", "unknown"),
            )

        except Exception as e:
            logger.error(f"流式问答异常: {e}")
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ==================== OpenAI 兼容接口 ====================

@router.post("/v1/chat/completions", tags=["OpenAI兼容"])
async def openai_chat_completions(
    request: dict,
    x_api_key: Optional[str] = None,
):
    """
    OpenAI 兼容格式的聊天接口
    可对接企业微信机器人、内部 OA 系统等
    """
    # API Key 鉴权
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")

    from utils.auth_utils import verify_api_key
    if not verify_api_key(x_api_key):
        raise HTTPException(status_code=403, detail="Invalid API Key")

    try:
        # 提取 messages
        messages = request.get("messages", [])
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")

        # 获取最后一条用户消息作为问题
        user_question = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_question = msg.get("content", "")
                break

        if not user_question:
            raise HTTPException(status_code=400, detail="No user message found")

        # 调用 RAG 链路
        stream = request.get("stream", False)
        if stream:
            # 流式响应
            async def generate():
                full = ""
                for event_type, data in rag_chain.query_stream(question=user_question):
                    if event_type == "chunk":
                        full += data
                        chunk_json = {
                            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                            "object": "chat.completion.chunk",
                            "created": int(datetime.now().timestamp()),
                            "model": "qwen-rag",
                            "choices": [{"index": 0, "delta": {"content": data}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk_json)}\n\n"
                    elif event_type == "done":
                        final = {
                            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                            "object": "chat.completion.chunk",
                            "created": int(datetime.now().timestamp()),
                            "model": "qwen-rag",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        yield f"data: {final}\n\n"
                        yield "data: [DONE]\n\n"

            return StreamingResponse(generate(), media_type="text/event-stream")
        else:
            # 非流式响应
            result = rag_chain.query(question=user_question)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(datetime.now().timestamp()),
                "model": "qwen-rag",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["answer"],
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": len(user_question),
                    "completion_tokens": len(result["answer"]),
                    "total_tokens": len(user_question) + len(result["answer"]),
                },
            }

    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"OpenAI兼容接口异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 文档管理接口（管理员） ====================

@router.post("/api/documents/upload", response_model=DocumentUploadResponse, tags=["文档管理"])
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(auth_manager.require_admin),
):
    """
    上传文档并入库（管理员权限）
    支持 PDF、Word、Excel、Markdown、TXT 格式
    """
    # 验证文件扩展名
    ext = os.path.splitext(file.filename)[1].lower().lstrip(".")
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: .{ext}，支持: {settings.ALLOWED_EXTENSIONS}",
        )

    # 验证文件大小
    file_content = await file.read()
    file_size_mb = len(file_content) / (1024 * 1024)
    if file_size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"文件大小 ({file_size_mb:.1f}MB) 超过限制 ({settings.MAX_UPLOAD_SIZE_MB}MB)",
        )

    # 保存文件到本地
    safe_filename = sanitize_filename(file.filename)
    save_path = settings.DOCUMENTS_DIR / safe_filename

    try:
        with open(save_path, "wb") as f:
            f.write(file_content)
        logger.info(f"文件已保存: {save_path}")
    except Exception as e:
        logger.error(f"文件保存失败: {e}")
        raise HTTPException(status_code=500, detail=f"文件保存失败: {str(e)}")

    # 入库处理
    try:
        result = rag_chain.ingest_document(str(save_path))
        return DocumentUploadResponse(**result)
    except Exception as e:
        logger.error(f"文档入库失败: {e}")
        return DocumentUploadResponse(
            success=False,
            file_name=file.filename,
            error=str(e),
        )


@router.post("/api/documents/delete", response_model=DocumentDeleteResponse, tags=["文档管理"])
async def delete_document(
    request: DocumentDeleteRequest,
    user: dict = Depends(auth_manager.require_admin),
):
    """
    删除知识库中的文档（管理员权限）
    """
    try:
        deleted = rag_chain.delete_document(request.file_name)
        # 同时删除本地文件
        local_file = settings.DOCUMENTS_DIR / request.file_name
        if local_file.exists():
            local_file.unlink()
            logger.info(f"本地文件已删除: {local_file}")

        return DocumentDeleteResponse(
            success=True,
            file_name=request.file_name,
            deleted_chunks=deleted,
        )
    except Exception as e:
        logger.error(f"文档删除失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除失败: {str(e)}")


@router.get("/api/documents/list", tags=["文档管理"])
async def list_documents(
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    获取知识库文档列表
    """
    try:
        stats = rag_chain.get_knowledge_base_stats()
        return {
            "success": True,
            "data": {
                "file_names": stats.get("file_names", []),
                "total_files": stats.get("total_files", 0),
                "total_chunks": stats.get("total_chunks", 0),
            },
        }
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 知识库管理接口（管理员） ====================

@router.post("/api/knowledge-base/clear", tags=["知识库管理"])
async def clear_knowledge_base(
    user: dict = Depends(auth_manager.require_admin),
):
    """
    清空知识库（管理员权限）
    """
    try:
        rag_chain.clear_knowledge_base()
        # 清空本地文档
        for f in settings.DOCUMENTS_DIR.iterdir():
            if f.is_file():
                f.unlink()
        logger.warning("知识库已清空")
        return APIResponse(success=True, message="知识库已清空")
    except Exception as e:
        logger.error(f"清空知识库失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/knowledge-base/stats", response_model=KnowledgeBaseStats, tags=["知识库管理"])
async def get_knowledge_base_stats(
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    获取知识库统计信息
    """
    try:
        stats = rag_chain.get_knowledge_base_stats()
        return KnowledgeBaseStats(**stats)
    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 问答日志接口（管理员） ====================

@router.get("/api/logs/qa", tags=["问答日志"])
async def get_qa_logs(
    limit: int = Query(default=100, ge=1, le=1000),
    user: dict = Depends(auth_manager.require_admin),
):
    """
    获取问答日志列表（管理员权限）
    """
    return {
        "success": True,
        "data": qa_logs[-limit:],
        "total": len(qa_logs),
    }


@router.get("/api/logs/qa/export", tags=["问答日志"])
async def export_qa_logs(
    user: dict = Depends(auth_manager.require_admin),
):
    """
    导出问答日志为 Excel 格式（管理员权限）
    """
    try:
        import pandas as pd
        from io import BytesIO
        from fastapi.responses import StreamingResponse

        if not qa_logs:
            raise HTTPException(status_code=404, detail="无问答日志可导出")

        df = pd.DataFrame(qa_logs)
        # 展开 sources 字段
        df["sources_str"] = df["sources"].apply(
            lambda x: "; ".join([s.get("file_name", "") for s in x]) if x else ""
        )
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df[["id", "question", "answer", "sources_str", "conversation_id", "timestamp", "username"]].to_excel(
                writer, sheet_name="问答日志", index=False
            )
        output.seek(0)

        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename=qa_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            },
        )
    except ImportError:
        raise HTTPException(status_code=500, detail="openpyxl 未安装，无法导出 Excel")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"导出日志失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 会话管理接口 ====================

@router.get("/api/conversations", tags=["会话管理"])
async def get_conversations(
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    获取用户的所有会话列表
    """
    try:
        all_convs = rag_chain.get_all_conversations()
        conv_list = []
        for conv_id, messages in all_convs.items():
            conv_list.append({
                "conversation_id": conv_id,
                "message_count": len(messages),
                "last_message": messages[-1]["question"][:50] if messages else "",
                "last_time": messages[-1]["timestamp"] if messages else "",
            })
        return {"success": True, "data": conv_list}
    except Exception as e:
        logger.error(f"获取会话列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/conversations/{conversation_id}", tags=["会话管理"])
async def get_conversation_history(
    conversation_id: str,
    user: dict = Depends(auth_manager.get_current_user),
):
    """
    获取指定会话的历史记录
    """
    try:
        history = rag_chain.get_conversation_history(conversation_id)
        return {"success": True, "data": history, "conversation_id": conversation_id}
    except Exception as e:
        logger.error(f"获取会话历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/api/conversations/{conversation_id}", tags=["会话管理"])
async def delete_conversation(
    conversation_id: str,
    user: dict = Depends(auth_manager.require_admin),
):
    """
    删除指定会话（管理员权限）
    """
    try:
        rag_chain.delete_conversation(conversation_id)
        return APIResponse(success=True, message=f"会话 {conversation_id} 已删除")
    except Exception as e:
        logger.error(f"删除会话失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 系统接口 ====================

@router.get("/health", response_model=HealthCheckResponse, tags=["系统"])
async def health_check():
    """
    系统健康检查
    """
    try:
        vector_stats = rag_chain.get_knowledge_base_stats()
        llm_healthy = llm_client.health_check()
    except Exception:
        vector_stats = {}
        llm_healthy = False

    return HealthCheckResponse(
        status="healthy" if llm_healthy else "degraded",
        vector_store=vector_stats,
        llm_server=llm_healthy,
        timestamp=datetime.now().isoformat(),
    )