"""使用独立的本机账号测试 Streamlit 工作空间。"""

import secrets
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from services import local_account


@pytest.fixture
def login_app(tmp_path, monkeypatch):
    monkeypatch.setattr(local_account, "ACCOUNT_DB", tmp_path / "account.sqlite3")
    return AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60).run()


@pytest.fixture
def signed_in_app(login_app):
    password = secrets.token_urlsafe(16)
    login_app.text_input(key="login_username").set_value("研究员")
    login_app.text_input(key="login_password").set_value(password)
    login_app.text_input(key="login_confirmation").set_value(password)
    login_app.form_submit_button[0].click().run()
    assert not login_app.exception
    assert login_app.session_state["signed_in_user"] == "研究员"
    return login_app
