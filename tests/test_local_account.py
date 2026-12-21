import secrets

from services import local_account


def test_setup_validation_and_login(login_app):
    app = login_app
    assert not app.sidebar.selectbox
    password = secrets.token_urlsafe(16)
    app.text_input(key="login_username").set_value("体育研究员")
    app.text_input(key="login_password").set_value(password)
    app.text_input(key="login_confirmation").set_value("mismatch")
    app.form_submit_button[0].click().run()
    assert app.error and not local_account.has_account()
    app.text_input(key="login_password").set_value(password)
    app.text_input(key="login_confirmation").set_value(password)
    app.form_submit_button[0].click().run()
    assert app.sidebar.selectbox and not app.exception
    assert password.encode() not in local_account.ACCOUNT_DB.read_bytes()
    assert not local_account.create_account("其他账号", secrets.token_urlsafe(16))
    app.session_state["writing_saved"] = "本次会话的草稿"
    next(button for button in app.sidebar.button if button.label == "退出登录").click().run()
    assert "writing_saved" not in app.session_state
    assert not app.sidebar.selectbox and "signed_in_user" not in app.session_state
    app.text_input(key="login_username").set_value("体育研究员")
    app.text_input(key="login_password").set_value(password + "x")
    app.form_submit_button[0].click().run()
    assert app.error and not app.sidebar.selectbox
    app.text_input(key="login_password").set_value(password)
    app.form_submit_button[0].click().run()
    assert app.session_state["signed_in_user"] == "体育研究员"
    assert "login_password" not in app.session_state
    assert app.sidebar.selectbox and not app.exception
