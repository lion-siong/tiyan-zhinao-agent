"""本机工作空间的单账号凭据。"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from contextlib import closing

from config import settings


ACCOUNT_DB = settings.data_dir / "local_account.sqlite3"


def _password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000)


def _account() -> tuple[str, bytes, bytes] | None:
    if not ACCOUNT_DB.exists():
        return None
    with closing(sqlite3.connect(ACCOUNT_DB)) as db:
        return db.execute("SELECT username, salt, digest FROM account WHERE id = 1").fetchone()


def has_account() -> bool:
    return _account() is not None


def create_account(username: str, password: str) -> bool:
    """仅首次设置可写入，两个窗口同时提交时只接受一个。"""
    username = username.strip()
    if not username or len(username) > 40:
        raise ValueError("请输入 1 至 40 个字符的账号名。")
    if len(password) < 8 or not password.strip():
        raise ValueError("密码请至少使用 8 个字符，且不能全为空格。")
    salt = secrets.token_bytes(16)
    digest = _password_digest(password, salt)
    ACCOUNT_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ACCOUNT_DB)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK(id = 1), "
            "username TEXT NOT NULL, salt BLOB NOT NULL, digest BLOB NOT NULL)"
        )
        result = db.execute(
            "INSERT OR IGNORE INTO account VALUES (1, ?, ?, ?)", (username, salt, digest)
        )
        return result.rowcount == 1


def verify_account(username: str, password: str) -> bool:
    account = _account()
    if not account:
        return False
    name, salt, digest = account
    return secrets.compare_digest(_password_digest(password, salt), digest) and name == username.strip()
