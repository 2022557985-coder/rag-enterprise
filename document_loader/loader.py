"""
文档加载器 - 负责从磁盘读取各类文档文件并提取原始文本内容
支持格式：PDF、Word(docx)、Excel(xlsx/csv)、Markdown、TXT
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from loguru import logger
from config.settings import settings


class DocumentLoader:
    """
    文档加载器：支持批量加载多种格式文档，提取原始文本及元数据
    支持格式：PDF、Word(docx)、Excel(xlsx/csv)、Markdown、TXT
    """

    # 支持的文件扩展名到格式名称的映射
    EXTENSION_MAP = {
        ".pdf": "PDF",
        ".docx": "Word",
        ".xlsx": "Excel",
        ".csv": "CSV",
        ".md": "Markdown",
        ".txt": "Text",
    }

    def __init__(self):
        """初始化文档加载器"""
        self._ensure_dirs()

    def _ensure_dirs(self):
        """确保文档存储目录存在"""
        settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    def _compute_file_hash(self, file_path: str) -> str:
        """计算文件的 MD5 哈希值，用于去重"""
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _validate_file(self, file_path: str) -> Tuple[bool, str]:
        """验证文件是否合法（格式、大小检查）"""
        ext = Path(file_path).suffix.lower()
        if ext not in self.EXTENSION_MAP:
            return False, f"不支持的文件格式: {ext}，支持: {list(self.EXTENSION_MAP.keys())}"
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if file_size_mb > settings.MAX_UPLOAD_SIZE_MB:
            return False, f"文件大小 ({file_size_mb:.1f}MB) 超过最大限制 ({settings.MAX_UPLOAD_SIZE_MB}MB)"
        return True, ""

    def load_file(self, file_path: str) -> Optional[Dict]:
        """
        加载单个文档文件，返回包含文本内容和元数据的字典
        Args:
            file_path: 文件路径
        Returns:
            {"text": str, "metadata": dict} 或 None
        """
        valid, error_msg = self._validate_file(file_path)
        if not valid:
            logger.error(f"文件验证失败 [{file_path}]: {error_msg}")
            return None

        ext = Path(file_path).suffix.lower()
        file_name = Path(file_path).name
        file_hash = self._compute_file_hash(file_path)

        logger.info(f"开始加载文档: {file_name} [{ext}]")

        try:
            # 根据文件类型选择对应的解析器
            text = ""
            if ext == ".pdf":
                text = self._load_pdf(file_path)
            elif ext in [".docx"]:
                text = self._load_docx(file_path)
            elif ext in [".xlsx", ".csv"]:
                text = self._load_excel_csv(file_path)
            elif ext == ".md":
                text = self._load_markdown(file_path)
            elif ext == ".txt":
                text = self._load_txt(file_path)
            else:
                logger.error(f"未知文件类型: {ext}")
                return None

            if not text or not text.strip():
                logger.warning(f"文件内容为空: {file_name}")
                return None

            # 构建元数据
            metadata = {
                "file_name": file_name,
                "file_path": file_path,
                "file_hash": file_hash,
                "file_type": self.EXTENSION_MAP.get(ext, "Unknown"),
                "file_size": os.path.getsize(file_path),
                "load_time": datetime.now().isoformat(),
                "text_length": len(text),
            }

            logger.info(f"文档加载成功: {file_name}，文本长度: {len(text)} 字符")
            return {"text": text, "metadata": metadata}

        except Exception as e:
            logger.error(f"加载文档失败 [{file_path}]: {e}")
            return None

    def load_files_from_dir(self, dir_path: str) -> List[Dict]:
        """
        批量加载目录下所有支持的文档文件
        Args:
            dir_path: 目录路径
        Returns:
            文档列表 [{"text": str, "metadata": dict}, ...]
        """
        docs = []
        dir_path = Path(dir_path)
        if not dir_path.exists():
            logger.error(f"目录不存在: {dir_path}")
            return docs

        for ext in self.EXTENSION_MAP.keys():
            for file_path in dir_path.glob(f"*{ext}"):
                doc = self.load_file(str(file_path))
                if doc:
                    docs.append(doc)

        logger.info(f"批量加载完成，共加载 {len(docs)} 个文档")
        return docs

    def load_files(self, file_paths: List[str]) -> List[Dict]:
        """
        批量加载指定的文档文件列表
        Args:
            file_paths: 文件路径列表
        Returns:
            文档列表
        """
        docs = []
        for fp in file_paths:
            doc = self.load_file(fp)
            if doc:
                docs.append(doc)
        logger.info(f"批量加载完成，成功 {len(docs)}/{len(file_paths)} 个文件")
        return docs

    # ==================== 各格式解析器 ====================

    def _load_pdf(self, file_path: str) -> str:
        """解析 PDF 文件，优先使用 PyPDF2，回退到 unstructured"""
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except Exception as e:
            logger.warning(f"PyPDF2 解析失败，尝试 unstructured: {e}")
            try:
                from unstructured.partition.pdf import partition_pdf
                elements = partition_pdf(filename=file_path)
                return "\n\n".join([str(el) for el in elements])
            except Exception as e2:
                logger.error(f"PDF 解析全部失败: {e2}")
                raise

    def _load_docx(self, file_path: str) -> str:
        """解析 Word 文档"""
        from docx import Document
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # 同时提取表格内容
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join([cell.text for cell in row.cells if cell.text.strip()])
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs)

    def _load_excel_csv(self, file_path: str) -> str:
        """解析 Excel/CSV 文件"""
        import pandas as pd
        ext = Path(file_path).suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8")
        else:
            df = pd.read_excel(file_path, engine="openpyxl")
        # 将 DataFrame 转换为 Markdown 表格格式文本
        return df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)

    def _load_markdown(self, file_path: str) -> str:
        """解析 Markdown 文件"""
        try:
            from markitdown import MarkItDown
            md = MarkItDown()
            result = md.convert(file_path)
            return result.text_content
        except Exception:
            # 回退到直接读取
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

    def _load_txt(self, file_path: str) -> str:
        """解析纯文本文件"""
        # 尝试多种编码
        for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法识别文件编码: {file_path}")


# 全局单例
document_loader = DocumentLoader()