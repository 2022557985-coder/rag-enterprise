"""
API 数据模型 - Pydantic 请求/响应模型定义
"""

from typing import List, Optional, Dict, Any
from datetime import datetime

from pydantic import BaseModel, Field


# ==================== 认证相关 ====================

class LoginRequest(BaseModel):
    """登录请求"""
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")


class LoginResponse(BaseModel):
    """登录响应"""
    access_token: str = Field(..., description="JWT 访问令牌")
    token_type: str = Field(default="bearer", description="令牌类型")
    role: str = Field(..., description="用户角色")
    username: str = Field(..., description="用户名")


# ==================== 问答相关 ====================

class ChatRequest(BaseModel):
    """聊天请求"""
    question: str = Field(..., min_length=1, max_length=5000, description="用户问题")
    conversation_id: Optional[str] = Field(default=None, description="会话ID（用于多轮对话）")
    top_k: Optional[int] = Field(default=None, ge=1, le=50, description="检索返回数量")
    use_rerank: Optional[bool] = Field(default=True, description="是否启用重排序")


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: str = Field(..., description="AI 回答")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="引用来源列表")
    conversation_id: str = Field(default="", description="会话ID")
    elapsed_time: float = Field(default=0.0, description="处理耗时（秒）")
    timestamp: str = Field(default="", description="响应时间戳")


class SourceInfo(BaseModel):
    """引用来源信息"""
    index: int = Field(..., description="序号")
    file_name: str = Field(..., description="文件名")
    text_preview: str = Field(..., description="文本预览")
    score: float = Field(..., description="相似度分数")
    rerank_score: Optional[float] = Field(default=None, description="重排分数")


# ==================== 文档管理相关 ====================

class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    success: bool = Field(..., description="是否成功")
    file_name: Optional[str] = Field(default=None, description="文件名")
    chunk_count: Optional[int] = Field(default=None, description="分块数量")
    elapsed_time: Optional[float] = Field(default=None, description="处理耗时")
    error: Optional[str] = Field(default=None, description="错误信息")


class DocumentDeleteRequest(BaseModel):
    """文档删除请求"""
    file_name: str = Field(..., description="要删除的文件名")


class DocumentDeleteResponse(BaseModel):
    """文档删除响应"""
    success: bool = Field(..., description="是否成功")
    file_name: str = Field(..., description="文件名")
    deleted_chunks: int = Field(default=0, description="删除的文档块数量")


# ==================== 知识库统计 ====================

class KnowledgeBaseStats(BaseModel):
    """知识库统计"""
    total_chunks: int = Field(..., description="总文档块数")
    total_files: int = Field(..., description="总文件数")
    file_names: List[str] = Field(default_factory=list, description="文件列表")
    collection_name: str = Field(default="", description="集合名称")


# ==================== 问答日志 ====================

class QALogEntry(BaseModel):
    """问答日志条目"""
    id: str = Field(..., description="日志ID")
    question: str = Field(..., description="问题")
    answer: str = Field(..., description="回答")
    sources: List[Dict] = Field(default_factory=list, description="引用来源")
    conversation_id: str = Field(default="", description="会话ID")
    timestamp: str = Field(default="", description="时间戳")
    username: Optional[str] = Field(default=None, description="用户名")


# ==================== 通用响应 ====================

class APIResponse(BaseModel):
    """通用 API 响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(default="", description="提示信息")
    data: Optional[Any] = Field(default=None, description="响应数据")


class HealthCheckResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    vector_store: Dict[str, Any] = Field(default_factory=dict, description="向量库状态")
    llm_server: bool = Field(default=False, description="LLM 服务状态")
    timestamp: str = Field(default="", description="检查时间戳")