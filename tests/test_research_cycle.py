from researchmind import research_cycle_ui
from researchmind.research_cycle import DRAFTS, INBOX, REVIEWS, cycle_notes, save_cycle_note


def test_research_cycle_routes_capture_and_review_to_obsidian(signed_in_app, tmp_path, monkeypatch):
    root = tmp_path / "vault"
    monkeypatch.setattr(research_cycle_ui, "vault_path", lambda: root)
    save_cycle_note(root, DRAFTS, "# 研究草稿\n\n待补正文。")
    app = signed_in_app
    app.session_state["navigation"] = "科研知识闭环"
    app.session_state["sidebar_navigation"] = "科研知识闭环"
    app.run()
    app.text_area[0].set_value("青少年体育干预的研究问题")
    next(b for b in app.button if b.label == "存入收件箱").click().run()
    assert not app.exception
    assert len(cycle_notes(root, INBOX)) == 1

    next(field for field in app.text_area if field.label == "核验结果与下一步").set_value("补充学校体育的证据。")
    next(b for b in app.button if b.label == "保存复盘并回流").click().run()
    assert not app.exception
    assert len(cycle_notes(root, REVIEWS)) == 1
    assert len(cycle_notes(root, INBOX)) == 2
