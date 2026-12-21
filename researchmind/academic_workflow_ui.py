"""在科研问答中渲染学术写作子工作流。"""

import streamlit as st

from agents.academic_writing import ACADEMIC_TOOLS, ApprovedPaper, propose_paper_outline
from researchmind.research_cycle_ui import render_archive_draft
from services.llm_service import LLMService


def _pdf_download(key: str, title: str, markdown: str) -> None:
    if st.button("生成 PDF", key=f"{key}_export"):
        st.session_state.pop(key, None)
        try:
            st.session_state[key] = ACADEMIC_TOOLS["export_paper_to_pdf"](markdown, title)
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"PDF 导出失败：{exc}")
    path = st.session_state.get(key)
    if path and path.is_file():
        st.download_button("下载 PDF", path.read_bytes(), "paper.pdf", "application/pdf", key=f"{key}_download")


def _render_drafting(service: LLMService) -> None:
    language = st.radio("论文语言", ("中文", "English"), horizontal=True)
    topic = st.text_area("论文主题或核心论点")
    sources = st.text_area("支持材料（可选）", placeholder="可用 [S1]、[S2] 标注已核实的来源。")
    if st.button("生成大纲", type="primary", disabled=not service.is_configured):
        try:
            with st.spinner("正在拟定大纲…"):
                result = propose_paper_outline(service, topic, language, sources)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if result.success:
                st.session_state.academic_proposal = (topic, language, sources, result.answer)
                st.session_state.academic_outline_input = result.answer
                st.session_state.pop("academic_approved_paper", None)
                st.session_state.pop("academic_draft_pdf", None)
            else:
                st.error(result.message)

    proposal = st.session_state.get("academic_proposal")
    if proposal is None:
        return
    topic, language, sources, outline = proposal
    st.caption(f"大纲对应的任务：{topic}")
    st.session_state.setdefault("academic_outline_input", outline)
    outline = st.text_area("确认前可编辑大纲", height=260, key="academic_outline_input")
    st.session_state.academic_proposal = (topic, language, sources, outline)
    paper = st.session_state.get("academic_approved_paper")
    if st.button("确认大纲", disabled=paper is not None and paper.outline == outline):
        try:
            paper = ApprovedPaper.confirm(topic, language, sources, outline)
            st.session_state.academic_approved_paper = paper
            st.session_state.pop("academic_draft_pdf", None)
        except ValueError as exc:
            st.error(str(exc))
    if paper is None or paper.outline != outline:
        return

    section = st.selectbox("选择要撰写的章节", paper.sections)
    if st.button("撰写所选章节", type="primary", disabled=not service.is_configured):
        with st.spinner("正在撰写本节…"):
            result = paper.draft_section(service, section)
        if result.success:
            st.session_state.pop("academic_draft_pdf", None)
        else:
            st.error(result.message)
    if paper.drafts:
        draft = paper.markdown()
        st.caption(f"已完成 {len(paper.drafts)} / {len(paper.sections)} 节")
        st.markdown(draft)
        _pdf_download("academic_draft_pdf", paper.title, draft)
        render_archive_draft(paper.title, draft, key="academic-archive")


def render_academic_workflow(service: LLMService) -> None:
    task = st.radio("学术任务", ("论文起草", "纠错与润色", "中英互译", "导出 PDF"), horizontal=True)
    if task == "导出 PDF":
        title = st.text_input("论文标题")
        markdown = st.text_area("Markdown 正文", height=240)
        if st.session_state.get("academic_export_input") != (title, markdown):
            st.session_state.pop("academic_manual_pdf", None)
            st.session_state.academic_export_input = (title, markdown)
        _pdf_download("academic_manual_pdf", title, markdown)
        return

    if not service.is_configured:
        st.warning("请先配置模型以起草、润色或翻译文稿。")
    else:
        st.caption("提交后，输入会发送给当前配置的模型。")
    if task == "论文起草":
        _render_drafting(service)
        return

    translate = task == "中英互译"
    with st.form(f"academic_edit_{task}"):
        label = "待翻译原文" if translate else "待润色原文"
        text = st.text_area(label, height=240, key=f"academic_source_{task}")
        target = st.radio("目标语言", ("中文", "English"), horizontal=True) if translate else None
        submitted = st.form_submit_button(f"开始{task}", type="primary", disabled=not service.is_configured)
    result_key = f"academic_result_{task}"
    if submitted:
        st.session_state.pop(result_key, None)
        try:
            with st.spinner("正在处理文稿…"):
                if translate:
                    result = ACADEMIC_TOOLS["academic_translate"](service, text, target)
                else:
                    result = ACADEMIC_TOOLS["academic_polish_and_grammar"](service, text)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if result.success:
                st.session_state[result_key] = (text, target, result.answer)
            else:
                st.error(result.message)
    previous = st.session_state.get(result_key)
    if previous and previous[:2] == (text, target):
        st.markdown(previous[2])
