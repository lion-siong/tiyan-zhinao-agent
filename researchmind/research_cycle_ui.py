"""体研智脑的科研收件、整理和复盘入口。"""

from pathlib import Path
from collections.abc import Callable

import streamlit as st

from researchmind.obsidian_library import vault_path, vault_uri
from researchmind.research_cycle import (
    DRAFTS, INBOX, READING, cycle_notes, note_link, organize_intake,
    record_review, refresh_cycle, save_cycle_note,
)
from services.llm_service import LLMService


def render_research_cycle(service: LLMService, navigate: Callable[[str], None]) -> None:
    root = vault_path()
    st.title("科研知识闭环")
    try:
        refresh_cycle(root)
    except (OSError, ValueError) as exc:
        st.error(f"无法更新 Obsidian 工作流。{exc}")
        return
    st.link_button("打开 Obsidian 工作流", vault_uri(root, "科研知识闭环.md"))
    st.caption("收件 → AI 整理 → 知识框架 → 科研产出 → 复盘回流")
    with st.container(horizontal=True):
        for label, page in (
            ("导入论文 PDF", "我的论文库"),
            ("查看知识框架", "知识框架"),
            ("撰写论文", "论文写作"),
        ):
            if st.button(label):
                navigate(page)

    with st.form("research-intake", clear_on_submit=True):
        content = st.text_area("快速收件", placeholder="粘贴论文链接、摘录、研究问题或项目记录", max_chars=16000)
        capture = st.form_submit_button("存入收件箱")
    if capture:
        try:
            save_cycle_note(root, INBOX, content)
            st.success("已存入 Obsidian 收件箱。")
        except (OSError, ValueError) as exc:
            st.error(str(exc))

    inbox = cycle_notes(root, INBOX)
    if inbox:
        st.subheader("整理收件")
        selected = st.selectbox("选择收件", inbox, format_func=inbox.__getitem__)
        with st.expander("查看原始材料"):
            st.text(selected.read_text(encoding="utf-8-sig"))
        st.caption("整理会将所选笔记提交给已配置的模型。链接只作为线索提交，全文请通过论文库导入。")
        if st.button("AI 整理为科研卡", disabled=not service.is_configured):
            try:
                with st.spinner("正在整理资料…"):
                    st.session_state["research_cycle_card"] = organize_intake(root, selected, service)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success("科研卡已存入 Obsidian，并加入知识框架索引。")
        card = st.session_state.get("research_cycle_card")
        if card and card.is_file():
            st.link_button("打开最近整理的科研卡", vault_uri(root, card.relative_to(root)))

    st.subheader("科研成果与复盘")
    outputs = cycle_notes(root, DRAFTS)
    if outputs:
        with st.form("research-review", clear_on_submit=True):
            artifact = st.selectbox("选择要复盘的成果", outputs, format_func=outputs.__getitem__)
            review = st.text_area("核验结果与下一步")
            reviewed = st.form_submit_button("保存复盘并回流")
        if reviewed:
            try:
                record = record_review(root, artifact, review)
                st.success("复盘已保存，待办已回流收件箱。")
                st.link_button("打开本次复盘", vault_uri(root, record.relative_to(root)))
            except (OSError, ValueError) as exc:
                st.error(str(exc))
    else:
        st.caption("可从「论文写作」或「智能科研问答」中的论文起草归档文稿，再回来复盘。")


def render_archive_draft(title: str, draft: str, *, key: str) -> None:
    root = vault_path()
    with st.expander("归档到 Obsidian"):
        cards = cycle_notes(root, READING)
        card: Path | None = st.selectbox(
            "关联科研卡（可选）", [None, *cards],
            format_func=lambda path: cards[path] if path else "未选择", key=f"{key}-source",
        )
        if st.button("保存到科研成果库", key=key):
            reference = f"关联资料 · {note_link(root, card, cards[card])}\n\n" if card else ""
            try:
                path = save_cycle_note(root, DRAFTS, f"# {title}\n\n{reference}{draft}")
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success("已保存为本地科研成果。")
                st.link_button("打开归档文稿", vault_uri(root, path.relative_to(root)))
