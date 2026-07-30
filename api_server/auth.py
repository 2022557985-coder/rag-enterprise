"""
认证鉴权模块 - AK 密钥鉴权 + JWT Token 认证 + RBAC 权限控制
"""

from fastapi import Depends, HTTPException, status, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional, Dict

from loguru import logger

from utils.auth_utils import (
    verify_password,
    create_jwt_token,
    decode_jwt_token,
    is_admin,
    verify_api_key,
    hash_password,
    ROLE_ADMIN,
    ROLE_EMPLOYEE,
)
from config.settings import settings

# HTTP Bearer 安全方案
security = HTTPBearer(auto_error=False)


class AuthManager:
    """
    认证管理器：管理用户登录、Token 验证、API Key 鉴权
    """

    def __init__(self):
        """初始化认证管理器"""
        # 管理员用户信息（生产环境应使用数据库存储）
        self._users = {
            settings.ADMIN_USERNAME: {
                "username": settings.ADMIN_USERNAME,
                "password_hash": hash_password(settings.ADMIN_PASSWORD),
                "role": ROLE_ADMIN,
            }
        }

    def authenticate_user(self, username: str, password: str) -> Optional[Dict]:
        """
        验证用户登录
        Args:
            username: 用户名
            password: 密码
        Returns:
            用户信息字典，失败返回 None
        """
        user = self._users.get(username)
        if not user:
            return None
        if not verify_password(password, user["password_hash"]):
            return None
        return {
            "username": user["username"],
            "role": user["role"],
        }

    def login(self, username: str, password: str) -> Dict:
        """
        用户登录，返回 JWT Token
        Args:
            username: 用户名
            password: 密码
        Returns:
            {"access_token": str, "token_type": "bearer", "role": str, "username": str}
        """
        user = self.authenticate_user(username, password)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名或密码错误",
            )

        token = create_jwt_token(username=user["username"], role=user["role"])
        logger.info(f"用户登录成功: {username} [{user['role']}]")
        return {
            "access_token": token,
            "token_type": "bearer",
            "role": user["role"],
            "username": user["username"],
        }

    def create_employee_user(self, username: str, password: str) -> bool:
        """
        创建普通员工用户（管理员才有权限调用）
        Args:
            username: 用户名
            password: 密码
        Returns:
            是否创建成功
        """
        if username in self._users:
            return False
        self._users[username] = {
            "username": username,
            "password_hash": hash_password(password),
            "role": ROLE_EMPLOYEE,
        }
        logger.info(f"创建员工用户: {username}")
        return True

    def get_current_user(
        self,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
        x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    ) -> Dict:
        """
        获取当前用户信息（支持 JWT Token 和 API Key 两种方式）
        """
        # 方式1: API Key 鉴权
        if x_api_key:
            if not verify_api_key(x_api_key):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="无效的 API Key",
                )
            return {"username": "api_user", "role": ROLE_ADMIN}

        # 方式2: JWT Token 鉴权
        if credentials:
            payload = decode_jwt_token(credentials.credentials)
            if not payload:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="无效的认证令牌",
                )
            return {
                "username": payload.get("sub", "unknown"),
                "role": payload.get("role", ROLE_EMPLOYEE),
            }

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请提供认证凭据（Bearer Token 或 X-API-Key）",
        )

    def require_admin(self, user: Dict = Depends(get_current_user)) -> Dict:
        """
        要求管理员权限的依赖注入
        """
        if not is_admin(user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="需要管理员权限",
            )
        return user


# 全局认证管理器单例
auth_manager = AuthManager()