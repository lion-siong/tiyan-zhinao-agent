import pytest

from config import Settings
from services.llm_service import LLMService
from services.writing_service import write_paper


FULL_DRAFT = """# 校园体育研究
## 摘要
背景：体育参与值得讨论。
方法：梳理现有材料。
核心结果：尚无实测结果。
意义：提出后续研究方向。
## 引言
本文探讨同伴支持。
## 方法
本文采用理论推演。
## 结果
现有材料无实测结果。
## 讨论
学校环境可能影响参与。
## 结论
同伴支持的作用仍需验证。"""


def test_writing_requires_real_model_and_input():
    service = LLMService(Settings())
    assert write_paper(service, "按主题起草", " ", "中文").mode == "输入校验"
    result = write_paper(service, "按论点写作", "运动促进健康", "中文")
    assert not result.success and not result.answer and not result.is_simulated


@pytest.mark.parametrize("claim", ["研究发现显著正相关", "We surveyed 120 participants."])
def test_unsupported_study_blocked(monkeypatch, claim):
    service = LLMService(Settings(openai_api_key="test"))
    monkeypatch.setattr(service, "_call_chat_completions", lambda *_: FULL_DRAFT.replace("学校环境可能影响参与。", claim))
    result = write_paper(service, "按主题起草", "体育课", "中文")
    assert not result.success and not result.answer


def test_writing_page(monkeypatch, signed_in_app):
    calls = []

    def complete(self, source, prompt):
        calls.append((source, prompt))
        if "Select quoted evidence only" in prompt:
            return '{"methods":[],"results":[]}'
        return FULL_DRAFT if len(calls) == 1 else "Edited draft"

    monkeypatch.setattr(LLMService, "_call_chat_completions", complete)
    monkeypatch.setattr(LLMService, "is_configured", property(lambda self: True))
    app = signed_in_app
    app.session_state["navigation"] = "论文写作"
    app.run()
    app.radio(key="writing_mode").set_value("按论点写作").run()
    app.text_area(key="writing_focus").set_value("关注同伴支持").run()
    next(a for a in app.text_area if a.label.startswith("支持材料")).set_value("访谈记录一")
    next(b for b in app.button if b.label == "生成初稿").click().run()
    assert "访谈记录一" in calls[0][0] and "核心论点" in calls[0][1]
    app.text_area(key="writing_result").set_value("修改后的初稿").run()
    next(b for b in app.button if b.label == "将文稿用于中英互译").click().run()
    app.radio(key="writing_language").set_value("English").run()
    next(b for b in app.button if b.label == "中英互译").click().run()
    assert calls[-1][0] == "修改后的初稿" and "English" in calls[-1][1]
    assert app.text_area(key="writing_result").value == "Edited draft"
    assert not app.exception and len(calls) == 3
    for page in ("首页", "论文写作"):
        app.session_state["navigation"] = page
        app.run()
        assert not app.exception
    assert app.text_area(key="writing_result").value == "Edited draft"


def test_writing_compares_only_selected_arguments(monkeypatch, signed_in_app):
    calls = []

    def complete(self, source, prompt):
        calls.append((source, prompt))
        return FULL_DRAFT.replace(
            "学校环境可能影响参与。",
            "从适用条件看，[P1]关注互动支持，[P2]关注场地可及性。两者仍需可比证据。",
        )

    monkeypatch.setattr(LLMService, "_call_chat_completions", complete)
    monkeypatch.setattr(LLMService, "is_configured", property(lambda self: True))
    app = signed_in_app
    app.session_state["navigation"] = "论文写作"
    app.run()
    app.radio(key="writing_mode").set_value("按论点写作").run()
    choices = ["同伴支持有助于参与", "媒体宣传有助于参与", "场地开放有助于参与"]
    app.text_area(key="writing_focus").set_value("\n".join(choices)).run()
    app.multiselect[0].set_value([]).run()
    assert next(b for b in app.button if b.label == "生成初稿").disabled
    app.multiselect[0].set_value([choices[0], choices[2]]).run()
    next(b for b in app.button if b.label == "生成论点对比初稿").click().run()
    assert not app.exception and len(calls) == 1
    assert choices[1] not in calls[0][0]
    assert "同一维度" in calls[0][1]
    draft = app.text_area(key="writing_result").value
    assert f"[P1] {choices[0]}" in draft and f"[P2] {choices[2]}" in draft
    assert choices[1] not in draft
