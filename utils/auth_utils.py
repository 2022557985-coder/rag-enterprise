"""
权限工具函数 - JWT Token 生成与验证、RBAC 角色权限判断
"""

import os
import re
import unicodedata
from datetime import datetime, timedelta
from typing import Optional, Dict

import bcrypt
from jose import JWTError, jwt
from loguru import logger

from config.settings import settings

# 角色定义
ROLE_ADMIN = "admin"       # 管理员：全部权限
ROLE_EMPLOYEE = "employee"  # 普通员工：仅提问对话


def hash_password(password: str) -> str:
    """
    对密码进行哈希加密（bcrypt 限制 72 字节，超长自动截断）
    Args:
        password: 明文密码
    Returns:
        哈希后的密码
    """
    # bcrypt 限制密码最大 72 字节，超出部分截断
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        password_bytes = password_bytes[:72]
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    验证密码
    Args:
        plain_password: 明文密码
        hashed_password: 哈希密码
    Returns:
        是否匹配
    """
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_jwt_token(
    username: str,
    role: str = ROLE_EMPLOYEE,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """
    创建 JWT 访问令牌
    Args:
        username: 用户名
        role: 角色 (admin/employee)
        expires_delta: 过期时间增量
    Returns:
        JWT token 字符串
    """
    if expires_delta is None:
        expires_delta = timedelta(hours=settings.JWT_EXPIRE_HOURS)

    expire = datetime.utcnow() + expires_delta
    to_encode = {
        "sub": username,
        "role": role,
        "exp": expire,
        "iat": datetime.utcnow(),
    }
    token = jwt.encode(to_encode, settings.JWT_SECRET_KEY, algorithm="HS256")
    return token


def decode_jwt_token(token: str) -> Optional[Dict]:
    """
    解码 JWT 令牌
    Args:
        token: JWT token 字符串
    Returns:
        解码后的 payload 字典，失败返回 None
    """
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
        return payload
    except JWTError as e:
        logger.warning(f"JWT 解码失败: {e}")
        return None
    except Exception as e:
        logger.error(f"JWT 解码异常: {e}")
        return None


def is_admin(token_payload: Dict) -> bool:
    """
    判断用户是否为管理员
    Args:
        token_payload: JWT 解码后的 payload
    Returns:
        是否为管理员
    """
    return token_payload.get("role") == ROLE_ADMIN


def is_employee(token_payload: Dict) -> bool:
    """
    判断用户是否为普通员工
    Args:
        token_payload: JWT 解码后的 payload
    Returns:
        是否为普通员工
    """
    return token_payload.get("role") == ROLE_EMPLOYEE


def verify_api_key(api_key: str) -> bool:
    """
    验证 API 密钥
    Args:
        api_key: 要验证的 API 密钥
    Returns:
        是否有效
    """
    return api_key in settings.API_KEYS


def get_default_admin_password_hash() -> str:
    """获取默认管理员密码哈希（首次运行时使用）"""
    return hash_password(settings.ADMIN_PASSWORD)


def sanitize_filename(filename: str) -> str:
    """
    清理文件名，防止路径穿越攻击，保留中文和常见字符
    Args:
        filename: 原始文件名
    Returns:
        安全的文件名
    """
    # 规范化 Unicode 字符
    filename = unicodedata.normalize("NFKC", filename)
    # 去除路径分隔符和危险字符
    filename = filename.replace("\\", "_").replace("/", "_")
    # 保留中文、字母、数字、._- 和空格
    filename = re.sub(r"[^\w\s.\-_\u4e00-\u9fff]", "_", filename)
    # 去除首尾空白和点
    filename = filename.strip(". ")
    # 限制长度
    if len(filename) > 200:
        name, ext = os.path.splitext(filename) if "." in filename else (filename, "")
        filename = name[:200 - len(ext)] + ext
    # 空文件名保护
    if not filename:
        filename = "unnamed_file"
    return filename