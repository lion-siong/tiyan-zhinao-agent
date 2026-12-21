"""体研智脑本机登录页。"""

import base64
import sqlite3
from pathlib import Path

import streamlit as st

from services import local_account


_ASSETS = Path(__file__).resolve().parent.parent / "assets"


@st.cache_data(show_spinner=False)
def _track_photo() -> str:
    return base64.b64encode((_ASSETS / "login-track.webp").read_bytes()).decode("ascii")


def _submit(setup: bool) -> None:
    state = st.session_state
    username = state.login_username.strip()
    password = state.pop("login_password", "")
    confirmation = state.pop("login_confirmation", "")
    if not username or not password:
        state.login_error = "请填写账号和密码。"
        return
    try:
        if setup:
            if password != confirmation:
                state.login_error = "两次输入的密码不一致，请重新输入。"
                return
            if not local_account.create_account(username, password):
                state.login_error = "这台设备已有账号，请使用已有账号登录。"
                return
        elif not local_account.verify_account(username, password):
            state.login_error = "账号或密码有误，请重新输入。"
            return
    except ValueError as exc:
        state.login_error = str(exc)
        return
    except (OSError, sqlite3.Error):
        state.login_error = "暂时无法读写本机账号，请检查数据目录。"
        return
    state.clear()
    state.signed_in_user = username


def render_login() -> None:
    try:
        setup = not local_account.has_account()
    except (OSError, sqlite3.Error):
        st.error("无法读取本机账号，请检查数据目录。")
        return

    css = (_ASSETS / "login.css").read_text(encoding="utf-8")
    surface = "#121b2a" if getattr(st.context.theme, "type", "light") == "dark" else "#ffffff"
    css = css.replace("__SURFACE__", surface).replace("__TRACK__", _track_photo())
    st.html(f"<style>{css}</style>")
    with st.container(key="login_shell"):
        art, form = st.columns([1.1, 1], gap=None, vertical_alignment="center")
        with art:
            st.html("""
                <section class="login-track">
                    <div class="login-brand">
                        <span class="login-symbol" aria-hidden="true"><i></i><i></i><i></i></span>
                        体研智脑 Agent
                    </div>
                    <div class="login-story">
                        <span>SPORTS SCIENCE</span>
                        <h2>从赛场到实验室</h2>
                        <p>查阅文献、分析训练数据、撰写学术论文。</p>
                    </div>
                </section>
            """)
        with form:
            with st.container(key="login_panel"):
                subtitle = (
                    "首次使用，请创建本机账号。" if setup else "欢迎回来，继续你的体育科研项目。"
                )
                st.html(f'<div class="login-heading"><h1>登录工作空间</h1><p>{subtitle}</p></div>')
                with st.form("login_form", border=False):
                    st.text_input(
                        "账号", key="login_username", autocomplete="username", max_chars=40,
                        placeholder="设置账号名" if setup else "请输入账号名", icon=":material/person:",
                    )
                    st.text_input(
                        "密码", key="login_password", type="password", icon=":material/lock:",
                        autocomplete="new-password" if setup else "current-password",
                        placeholder="至少 8 个字符" if setup else "请输入密码",
                    )
                    if setup:
                        st.text_input(
                            "确认密码", key="login_confirmation", type="password",
                            icon=":material/lock:", autocomplete="new-password",
                            placeholder="请再次输入密码",
                        )
                    if error := st.session_state.pop("login_error", ""):
                        st.error(error)
                    st.form_submit_button(
                        "创建账号并登录" if setup else "登录",
                        type="primary", width="stretch", icon=":material/arrow_forward:",
                        on_click=_submit, args=(setup,),
                    )
                st.caption("本机单用户模式，账号凭据保存在此设备上。")
