"""
Gradio 管理后台 - 企业私有化 RAG 知识库系统前端界面
功能：
1. 文档拖拽批量上传
2. 知识库分组管理
3. 对话问答窗口
4. 历史对话查看
5. 问答记录导出
6. 引用原文跳转查看
"""

import os
import uuid
import time
from typing import List, Dict, Optional, Tuple

import gradio as gr
import httpx
from loguru import logger

from config.settings import settings
from rag_chain.chain import rag_chain
from utils.logger import setup_logger


# ============================================================
# 全局状态
# ============================================================

class UIState:
    """UI 全局状态管理"""

    def __init__(self):
        self.current_user: Optional[Dict] = None
        self.current_conversation_id: str = ""
        self.token: str = ""

    def login(self, username: str, password: str) -> Tuple[bool, str]:
        """登录"""
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"http://127.0.0.1:{settings.API_PORT}/api/auth/login",
                    json={"username": username, "password": password},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    self.token = data["access_token"]
                    self.current_user = {
                        "username": data["username"],
                        "role": data["role"],
                    }
                    return True, f"登录成功！角色: {data['role']}"
                else:
                    return False, resp.json().get("detail", "登录失败")
        except Exception as e:
            return False, f"连接失败: {str(e)}"

    def logout(self):
        """登出"""
        self.current_user = None
        self.token = ""
        self.current_conversation_id = ""


ui_state = UIState()

# 自定义 CSS 样式（模块级别，供 launch() 使用）
custom_css = """
.gradio-container { max-width: 1400px !important; margin: auto !important; }
.chat-message { padding: 15px; border-radius: 10px; margin: 10px 0; }
.source-card { background: #f5f5f5; border-left: 4px solid #4a90d9; padding: 10px; margin: 5px 0; border-radius: 5px; }
.source-card:hover { background: #e8f0fe; }
.admin-header { background: linear-gradient(135deg, #1a237e, #4a90d9); color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
"""


def create_admin_ui():
    """创建 Gradio 管理后台界面"""

    with gr.Blocks(
        title="企业私有化 RAG 知识库系统",
    ) as demo:
        # ==================== 顶部标题栏 ====================
        with gr.Row(elem_classes=["admin-header"]):
            gr.HTML("""
            <div style="text-align: center;">
                <h1>📚 企业私有化 RAG 智能问答知识库系统</h1>
                <p style="font-size: 14px; opacity: 0.9;">
                    完全本地私有化部署 | 文档解析 → 向量检索 → 大模型生成 → 引用溯源
                </p>
            </div>
            """)

        # 用户状态显示
        user_status = gr.Textbox(label="登录状态", value="未登录", interactive=False, visible=True)

        # ==================== 登录面板 ====================
        with gr.Column(visible=True) as login_panel:
            with gr.Group():
                gr.Markdown("### 🔐 用户登录")
                with gr.Row():
                    username_input = gr.Textbox(label="用户名", placeholder="请输入用户名")
                    password_input = gr.Textbox(label="密码", placeholder="请输入密码", type="password")
                login_btn = gr.Button("登录", variant="primary")
                login_msg = gr.Textbox(label="登录信息", interactive=False)

        # ==================== 主功能面板 ====================
        with gr.Column(visible=False) as main_panel:
            with gr.Tabs():
                # ---------- Tab 1: 知识库管理 ----------
                with gr.TabItem("📁 知识库管理"):
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=1):
                            gr.Markdown("### 📤 文档上传")
                            file_upload = gr.File(
                                label="拖拽或选择文档上传",
                                file_count="multiple",
                                file_types=[".pdf", ".docx", ".xlsx", ".md", ".txt", ".csv"],
                            )
                            upload_btn = gr.Button("批量上传并入库", variant="primary", size="lg")
                            upload_progress = gr.Textbox(label="上传进度", interactive=False)

                        with gr.Column(scale=1):
                            gr.Markdown("### 📊 知识库统计")
                            kb_stats = gr.JSON(label="知识库状态")

                            gr.Markdown("### 🗑️ 文档管理")
                            doc_list = gr.Dropdown(
                                label="选择要删除的文档",
                                choices=[],
                                interactive=True,
                            )
                            with gr.Row():
                                delete_btn = gr.Button("删除选中文档", variant="stop")
                                clear_btn = gr.Button("清空知识库", variant="stop")
                            delete_msg = gr.Textbox(label="操作结果", interactive=False)

                # ---------- Tab 2: 智能问答 ----------
                with gr.TabItem("💬 智能问答"):
                    with gr.Row():
                        with gr.Column(scale=3):
                            gr.Markdown("### 🤖 知识库问答")
                            chatbot = gr.Chatbot(
                                label="对话记录",
                                height=500,
                                avatar_images=("👤", "🤖"),
                            )
                            with gr.Row():
                                question_input = gr.Textbox(
                                    label="请输入您的问题",
                                    placeholder="输入问题后按回车发送...",
                                    scale=4,
                                    lines=2,
                                )
                                send_btn = gr.Button("发送", variant="primary", scale=1)

                            with gr.Row():
                                new_chat_btn = gr.Button("新建对话", size="sm")
                                clear_chat_btn = gr.Button("清空对话", size="sm")

                        with gr.Column(scale=2):
                            gr.Markdown("### 📖 引用来源")
                            sources_display = gr.HTML(
                                value="<p style='color: #999;'>发送问题后，引用来源将显示在这里</p>"
                            )

                            gr.Markdown("### 📋 历史对话")
                            conv_list = gr.Dropdown(
                                label="选择历史对话",
                                choices=[],
                            )
                            load_conv_btn = gr.Button("加载历史对话", size="sm")

                # ---------- Tab 3: 问答日志（管理员） ----------
                with gr.TabItem("📊 问答日志") as qa_log_tab:
                    gr.Markdown("### 📝 问答记录管理")
                    with gr.Row():
                        log_refresh_btn = gr.Button("刷新日志", variant="secondary")
                        log_export_btn = gr.Button("导出 Excel", variant="primary")
                    log_display = gr.Dataframe(
                        headers=["时间", "用户", "问题", "回答摘要", "引用来源"],
                        label="问答日志",
                        interactive=False,
                    )

                # ---------- Tab 4: 系统信息 ----------
                with gr.TabItem("⚙️ 系统信息"):
                    gr.Markdown("### 🖥️ 系统配置")
                    system_info = gr.JSON(
                        value={
                            "API 服务": f"http://{settings.API_HOST}:{settings.API_PORT}",
                            "LLM 服务": settings.llm_server_url,
                            "向量库目录": settings.CHROMA_PERSIST_DIR,
                            "嵌入模型": settings.EMBEDDING_MODEL_PATH,
                            "LLM 模型": settings.LLM_MODEL_PATH,
                            "分块大小": settings.CHUNK_SIZE,
                            "检索 TopK": settings.VECTOR_TOP_K,
                            "相似度阈值": settings.SIMILARITY_THRESHOLD,
                            "支持格式": settings.ALLOWED_EXTENSIONS,
                        },
                        label="系统配置信息",
                    )

        # ==================== 事件处理函数 ====================

        # -- 登录 --
        def handle_login(username, password):
            success, msg = ui_state.login(username, password)
            if success:
                return {
                    login_panel: gr.Column(visible=False),
                    main_panel: gr.Column(visible=True),
                    login_msg: msg,
                    user_status: f"已登录: {ui_state.current_user['username']} ({ui_state.current_user['role']})",
                    qa_log_tab: gr.TabItem(visible=ui_state.current_user["role"] == "admin"),
                }
            return {
                login_msg: msg,
                user_status: "未登录",
            }

        login_btn.click(
            fn=handle_login,
            inputs=[username_input, password_input],
            outputs=[login_panel, main_panel, login_msg, user_status, qa_log_tab],
        )

        # -- 文档上传 --
        def handle_upload(files):
            if not files:
                return "请选择文件", gr.update(), gr.update()

            results = []
            for file in files:
                file_path = file.name if hasattr(file, 'name') else file
                result = rag_chain.ingest_document(file_path)
                results.append(f"{'[OK]' if result['success'] else '[FAIL]'} {result.get('file_name', file_path)}: {result.get('chunk_count', 0)} chunks")

            # 刷新文档列表和统计
            stats = rag_chain.get_knowledge_base_stats()
            file_names = stats.get("file_names", [])

            return "\n".join(results), gr.update(choices=file_names, value=None), stats

        upload_btn.click(
            fn=handle_upload,
            inputs=[file_upload],
            outputs=[upload_progress, doc_list, kb_stats],
        )

        # -- 删除文档 --
        def handle_delete(file_name):
            if not file_name:
                return "请选择要删除的文档", gr.update(), gr.update()
            deleted = rag_chain.delete_document(file_name)
            stats = rag_chain.get_knowledge_base_stats()
            file_names = stats.get("file_names", [])
            return f"已删除 {file_name}（{deleted} 个文档块）", gr.update(choices=file_names, value=None), stats

        delete_btn.click(
            fn=handle_delete,
            inputs=[doc_list],
            outputs=[delete_msg, doc_list, kb_stats],
        )

        # -- 清空知识库 --
        def handle_clear():
            rag_chain.clear_knowledge_base()
            return "知识库已清空", gr.update(choices=[], value=None), {"total_chunks": 0, "total_files": 0, "file_names": []}

        clear_btn.click(
            fn=handle_clear,
            inputs=[],
            outputs=[delete_msg, doc_list, kb_stats],
        )

        # -- 问答 --
        def handle_chat(question, history):
            if not question or not question.strip():
                return history, "", ""

            # 生成或获取会话 ID
            if not ui_state.current_conversation_id:
                ui_state.current_conversation_id = str(uuid.uuid4())

            # 调用 RAG
            result = rag_chain.query(
                question=question,
                conversation_id=ui_state.current_conversation_id,
            )

            answer = result.get("answer", "抱歉，无法生成回答。")
            sources = result.get("sources", [])

            # 构建引用来源 HTML
            sources_html = "<div style='font-size: 14px;'>"
            if sources:
                sources_html += "<h4>📖 引用来源：</h4>"
                for src in sources:
                    score = src.get("score", 0)
                    rerank = src.get("rerank_score")
                    score_str = f"相似度: {score:.2f}"
                    if rerank:
                        score_str += f" | 重排: {rerank:.2f}"
                    sources_html += f"""
                    <div class="source-card">
                        <strong>📄 {src.get('file_name', '未知文档')}</strong> ({score_str})<br/>
                        <p style="color: #666; margin: 5px 0;">{src.get('text_preview', '')}</p>
                    </div>
                    """
            else:
                sources_html += "<p>暂无引用来源</p>"
            sources_html += "</div>"

            # 更新聊天历史（Gradio 6.0 使用字典格式）
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
            return history, "", sources_html

        send_btn.click(
            fn=handle_chat,
            inputs=[question_input, chatbot],
            outputs=[chatbot, question_input, sources_display],
        )

        question_input.submit(
            fn=handle_chat,
            inputs=[question_input, chatbot],
            outputs=[chatbot, question_input, sources_display],
        )

        # -- 新建对话 --
        def handle_new_chat():
            ui_state.current_conversation_id = str(uuid.uuid4())
            return [], "", "<p style='color: #999;'>新对话已开始，发送问题后引用来源将显示在这里</p>"

        new_chat_btn.click(
            fn=handle_new_chat,
            inputs=[],
            outputs=[chatbot, question_input, sources_display],
        )

        # -- 清空对话 --
        clear_chat_btn.click(
            fn=lambda: ([], "", ""),
            inputs=[],
            outputs=[chatbot, question_input, sources_display],
        )

        # -- 刷新文档列表 --
        def refresh_doc_list():
            stats = rag_chain.get_knowledge_base_stats()
            file_names = stats.get("file_names", [])
            return gr.update(choices=file_names), stats

        # 页面加载时刷新
        demo.load(
            fn=refresh_doc_list,
            inputs=[],
            outputs=[doc_list, kb_stats],
        )

        # -- 问答日志 --
        def refresh_logs():
            convs = rag_chain.get_all_conversations()
            rows = []
            for conv_id, msgs in convs.items():
                for msg in msgs:
                    sources_str = ", ".join([s.get("file_name", "") for s in msg.get("sources", [])])
                    rows.append([
                        msg.get("timestamp", ""),
                        msg.get("username", "unknown"),
                        msg.get("question", "")[:50],
                        msg.get("answer", "")[:50] + "...",
                        sources_str,
                    ])
            return rows[-50:]  # 最近50条

        log_refresh_btn.click(fn=refresh_logs, inputs=[], outputs=[log_display])

        def export_logs():
            import pandas as pd
            from io import BytesIO
            convs = rag_chain.get_all_conversations()
            rows = []
            for conv_id, msgs in convs.items():
                for msg in msgs:
                    rows.append({
                        "时间": msg.get("timestamp", ""),
                        "用户": msg.get("username", "unknown"),
                        "问题": msg.get("question", ""),
                        "回答": msg.get("answer", ""),
                        "引用来源": ", ".join([s.get("file_name", "") for s in msg.get("sources", [])]),
                    })
            df = pd.DataFrame(rows)
            output_path = settings.DATA_DIR / "logs" / f"qa_export_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
            df.to_excel(output_path, index=False, engine="openpyxl")
            return f"已导出至: {output_path}"

        log_export_btn.click(fn=export_logs, inputs=[], outputs=[delete_msg])

        # -- 历史对话列表 --
        def refresh_conv_list():
            convs = rag_chain.get_all_conversations()
            choices = []
            for conv_id, msgs in convs.items():
                label = f"{conv_id[:8]}... ({len(msgs)}条消息)"
                choices.append((label, conv_id))
            return gr.update(choices=choices)

        demo.load(fn=refresh_conv_list, inputs=[], outputs=[conv_list])

        def load_conversation(conv_id):
            if not conv_id:
                return [], "", ""
            history_data = rag_chain.get_conversation_history(conv_id)
            history = []
            for msg in history_data:
                history.append({"role": "user", "content": msg.get("question", "")})
                history.append({"role": "assistant", "content": msg.get("answer", "")})
            ui_state.current_conversation_id = conv_id
            return history, "", ""

        load_conv_btn.click(
            fn=load_conversation,
            inputs=[conv_list],
            outputs=[chatbot, question_input, sources_display],
        )

    return demo


def main():
    """启动 Gradio Web UI"""
    setup_logger()
    settings.ensure_directories()

    demo = create_admin_ui()
    logger.info("Gradio 管理后台启动中...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=custom_css,
        theme=gr.themes.Soft(primary_hue="blue"),
    )


if __name__ == "__main__":
    main()