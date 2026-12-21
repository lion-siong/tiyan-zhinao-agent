import pymupdf
import pytest

from agents.academic_writing import ACADEMIC_TOOLS, ApprovedPaper, propose_paper_outline
from config import Settings
from services.llm_service import LLMService
from services.writing_service import academic_section_issue
from tools import paper_pdf


OUTLINE = "# 论文\n## 摘要\n## 引言\n## 方法\n## 结果\n## 讨论\n## 结论"
ABSTRACT = "背景：训练恢复值得关注。\n方法：梳理已有资料。\n核心结果：尚无实测结果。\n意义：可为后续研究提供方向。"


def test_mixed_language_pdf_is_searchable_and_local(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_pdf, "settings", Settings(project_root=tmp_path))
    title = "运动参与 Sport Participation"
    sample = "运动表现 Training effect β = 0.42，95% CI。"
    markdown = (
        f"# {title}\n\n## 摘要 Abstract\n\n"
        "| 指标 | Variable |\n| --- | --- |\n| 心率 | Heart rate |\n\n"
        f"![受试者分组](private.png)\n\n{(sample + chr(10) * 2) * 100}"
    )
    path = ACADEMIC_TOOLS["export_paper_to_pdf"](markdown, title)
    assert path.parent == tmp_path / "outputs"
    with pymupdf.open(path) as document:
        assert len(document) > 1
        assert document.metadata["title"] == title
        first_page = document[0].get_text()
        assert first_page.count(title) == 1
        assert sample in first_page and "心率" in first_page and "Heart rate" in first_page
        assert "受试者分组" in first_page and "private.png" not in first_page
        assert sample in document[-1].get_text()
        assert not document[0].get_images()


def test_tool_errors_never_return_a_simulated_manuscript(monkeypatch):
    offline = LLMService(Settings())
    translation = ACADEMIC_TOOLS["academic_translate"](offline, "原文", "English")
    assert not translation.success and not translation.is_simulated
    service = LLMService(Settings(openai_api_key="test"))
    monkeypatch.setattr(service, "_call_chat_completions", lambda *_: "Missing change notes.")
    assert not ACADEMIC_TOOLS["academic_polish_and_grammar"](service, "原文").success


def test_section_job_enforces_outline_and_known_citations(monkeypatch):
    with pytest.raises(ValueError, match="大纲"):
        ApprovedPaper.confirm("主题", "中文", "", "不完整的大纲")
    with pytest.raises(ValueError, match="摘要"):
        ApprovedPaper.confirm("主题", "中文", "", "# 论文\n## 引言\n## 讨论")
    paper = ApprovedPaper.confirm("主题", "中文", "[S1] 用户材料", OUTLINE)
    service = LLMService(Settings(openai_api_key="test"))
    with pytest.raises(ValueError, match="确认"):
        paper.draft_section(service, "附录")
    responses = iter(("基于用户提供的材料 [S1]。", "不应采纳的材料 [S2]。"))
    monkeypatch.setattr(service, "_call_chat_completions", lambda *_: next(responses))
    assert paper.draft_section(service, "引言").success
    assert not paper.draft_section(service, "引言").success
    assert paper.markdown() == "# 论文\n\n## 引言\n\n基于用户提供的材料 [S1]。"


def test_abstract_and_result_evidence_checks():
    assert not academic_section_issue(ABSTRACT, "摘要", "中文", "")
    assert "摘要须按顺序" in academic_section_issue(
        ABSTRACT.replace("方法：梳理已有资料。", ""), "摘要", "中文", "",
    )
    assert "引文" in academic_section_issue(f"{ABSTRACT} [S1]", "摘要", "中文", "[S1] 材料")
    assert not academic_section_issue("样本包含24名学生 [S1]。", "结果", "中文", "[S1] 24名学生")
    assert "数值" in academic_section_issue("有42名学生 [S1]。", "结果", "中文", "[S1] 24名学生")
    assert "显著性" in academic_section_issue(
        "体育参与与同伴支持呈显著正相关 [S1]。", "结果", "中文", "[S1] 未做组间比较或显著性检验。",
    )
    assert "引文" in academic_section_issue("Prior work (Smith, 2023) found an effect.", "Discussion", "English", "")
    assert not academic_section_issue("This relationship is hypothetical [Citation Needed: evidence on youth sport].",
                                      "Discussion", "English", "")
    assert "写作指令" in academic_section_issue("结论部分需要明确回答研究问题。", "结论", "中文", "")


def test_empirical_sections_copy_only_selected_source_sentences(monkeypatch):
    sources = "[S1] 共调查24名学生。16名学生每周参加体育活动。未做显著性检验。"
    paper = ApprovedPaper.confirm("主题", "中文", sources, OUTLINE)
    service = LLMService(Settings(openai_api_key="test"))
    replies = iter(('{"methods":["1"],"results":["2","3"]}', '{"methods":["99"],"results":[]}'))
    monkeypatch.setattr(service, "_call_chat_completions", lambda *_: next(replies))
    assert paper.draft_section(service, "结果").answer == "16名学生每周参加体育活动。 [S1] 未做显著性检验。 [S1]"
    assert not paper.draft_section(service, "方法").success
    assert "99" not in paper.markdown()


def test_proposal_supplies_missing_title_without_approving(monkeypatch):
    service = LLMService(Settings(openai_api_key="test"))
    monkeypatch.setattr(service, "_call_chat_completions", lambda *_: "```md\n## 引言\n## 讨论\n```")
    result = propose_paper_outline(service, "训练与睡眠", "中文", "")
    assert result.answer == "# 训练与睡眠\n\n## 引言\n## 讨论"


def test_existing_qa_requires_approval_before_drafting(monkeypatch, tmp_path, signed_in_app):
    calls = []

    def complete(self, text, prompt):
        calls.append((text, prompt))
        return OUTLINE if len(calls) == 1 else ABSTRACT

    monkeypatch.setattr(LLMService, "_call_chat_completions", complete)
    monkeypatch.setattr(LLMService, "is_configured", property(lambda self: True))
    monkeypatch.setattr(paper_pdf, "settings", Settings(project_root=tmp_path))
    app = signed_in_app
    app.session_state["navigation"] = "智能科研问答"
    app.run()
    app.toggle(key="qa_academic_mode").set_value(True).run()
    next(a for a in app.text_area if a.label == "论文主题或核心论点").set_value("训练与恢复")
    next(b for b in app.button if b.label == "生成大纲").click().run()
    assert len(calls) == 1 and all(b.label != "撰写所选章节" for b in app.button)
    next(b for b in app.button if b.label == "确认大纲").click().run()
    next(b for b in app.button if b.label == "撰写所选章节").click().run()
    assert len(calls) == 2 and "本次章节" in calls[-1][0]
    next(b for b in app.button if b.label == "生成 PDF").click().run()
    assert not app.exception
    path = app.session_state["academic_draft_pdf"]
    with pymupdf.open(path) as document:
        assert "训练恢复值得关注。" in document[0].get_text()
