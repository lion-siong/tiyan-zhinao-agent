"""论文写作工作空间。"""

import streamlit as st

from researchmind.research_cycle_ui import render_archive_draft
from services.llm_service import LLMService
from services.writing_service import write_paper, writing_arguments


def _continue_editing(mode: str) -> None:
    st.session_state.writing_mode = mode
    st.session_state.writing_original = st.session_state.writing_result


def render_writing(service: LLMService) -> None:
    st.title("论文写作")
    st.caption("提交后，输入内容将发送给配置的模型。请先脱敏，下载前核对事实、数据与引文。")
    if service.is_configured:
        st.caption(service.status_text())
    else:
        st.warning("请先配置大模型。本页不提供模拟生成。")
    mode = st.radio(
        "写作任务", ["按主题起草", "按论点写作", "语法纠错", "中英互译"],
        horizontal=True, key="writing_mode",
    )
    language = "原文语言"
    if mode != "语法纠错":
        language = st.radio("输出语言", ["中文", "English"], horizontal=True, key="writing_language")
    evidence = ""
    selected = ()
    drafting = mode in ("按主题起草", "按论点写作")
    if drafting:
        label = "论文主题" if mode == "按主题起草" else "核心论点（可分行填写）"
        source = st.text_area(label, key="writing_focus")
        if mode == "按论点写作":
            options = writing_arguments(source)
            if options:
                selected = st.multiselect(
                    "选择参与写作的论点", options, default=options,
                    help="每行输入一个论点。选择至少两个论点，初稿的讨论部分会进行对比。",
                )
            source = "\n".join(selected)
        evidence = st.text_area("支持材料（可选）", placeholder="粘贴已核实的原文、引文出处或研究数据。没有材料时将起草理论性文章。")
    else:
        source = st.text_area("原文", height=240, key="writing_original")
    action = "生成初稿" if drafting else mode
    if len(selected) > 1:
        action = "生成论点对比初稿"
    if st.button(
        action, type="primary",
        disabled=not service.is_configured or (mode == "按论点写作" and not selected),
    ):
        with st.spinner("正在处理文稿…"):
            response = write_paper(service, mode, source, language, evidence)
        if response.success:
            st.session_state.writing_result = response.answer
            result_mode = "论点对比" if len(selected) > 1 else mode
            st.session_state.writing_label = f"{result_mode} · {language}"
        else:
            st.error(response.message)

    if "writing_label" in st.session_state:
        st.subheader(f"上次成功生成 · {st.session_state.writing_label}")
        if "writing_result" not in st.session_state:
            st.session_state.writing_result = st.session_state.writing_saved
        draft = st.text_area("可编辑文稿", height=380, key="writing_result")
        st.session_state.writing_saved = draft
        with st.container(horizontal=True):
            for task in ("语法纠错", "中英互译"):
                st.button(f"将文稿用于{task}", on_click=_continue_editing, args=(task,))
            st.download_button("下载 Markdown", draft, "paper.md", "text/markdown")
        if draft.strip():
            render_archive_draft(st.session_state.writing_label, draft, key="writing-archive")
