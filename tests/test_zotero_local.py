"""Zotero 同步分页与已有论文保全。"""

import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from researchmind import zotero_local_service as zotero
from researchmind.storage import ResearchMindStore
from researchmind.workflow import ResearchMindWorkflow


@pytest.mark.parametrize("broken_page", ["empty", "duplicate"])
def test_zotero_sync_requires_complete_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken_page: str
) -> None:
    items = [
        {"key": key, "data": {
            "itemType": "journalArticle", "title": f"测试题录 {key}",
            "collections": [collection],
        }}
        for key, collection in (("FIRST", "A"), ("SECOND", "B"))
    ]
    collections = [
        {"key": key, "data": {"name": key}}
        for key in ("A", "B")
    ]
    break_items = False

    def open_page(url: str, *, timeout: int) -> io.BytesIO:
        route = urlsplit(url)
        start = int(parse_qs(route.query).get("start", ["0"])[0])
        rows = []
        if route.path.endswith("/items/top"):
            rows = items
        elif route.path.endswith("/collections"):
            rows = collections
        page = rows[start : start + 1]
        if rows is items and break_items and start == 1:
            page = [] if broken_page == "empty" else items[:1]
        response = io.BytesIO(json.dumps(page).encode("utf-8"))
        response.headers = {"Total-Results": str(len(rows))}
        return response

    monkeypatch.setattr(zotero.urllib.request, "urlopen", open_page)
    workflow = ResearchMindWorkflow(
        store=ResearchMindStore(tmp_path / "sync.sqlite3"),
        auto_sync_bundled=False,
    )

    first = zotero.sync_zotero_local_library(workflow)
    assert first.imported == 2
    assert zotero.probe_zotero_local()["active_items"] == 2
    domain_id = first.domain.domain_id
    papers = workflow.store.list_papers(domain_id)
    assert {paper.category for paper in papers} == {"A", "B"}

    repeated = zotero.sync_zotero_local_library(workflow)
    assert repeated.imported == repeated.deactivated == 0
    papers = workflow.store.list_papers(domain_id)

    break_items = True
    with pytest.raises(zotero.ZoteroLocalError, match="分页"):
        zotero.sync_zotero_local_library(workflow)
    assert workflow.store.list_papers(domain_id) == papers
    assert not workflow.store.list_deleted_papers(domain_id)
