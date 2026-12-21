"""三维图谱与原文定位入口。"""

import json
from hashlib import sha256
from pathlib import Path

import streamlit as st

from config import Settings
from researchmind.evidence_graph import bundled_graph, stored_graph
from researchmind.library_state import graph_fingerprint
from researchmind.storage import ResearchMindStorageError, ResearchMindStore
from tools.knowledge_base import BundledKnowledgeBase
from tools.literature_framework import LiteratureFramework
from tools.pdf_reader import fitz

ASSETS = Path(__file__).resolve().parents[1] / "assets"
COMPONENT = st.components.v2.component(
    "researchmind_evidence_atlas",
    html="""
<section class="atlas" aria-label="科研证据图谱">
  <header><h2>科研证据图谱</h2>
    <div class="controls">
      <select id="topic" aria-label="按主题筛选"></select>
      <select id="year" aria-label="按年份筛选"></select>
      <select id="kind" aria-label="按节点类型筛选"></select>
      <div class="searchbox"><input type="search" aria-label="搜索论文或概念" placeholder="搜索论文或概念"><div class="matches"></div></div>
      <button type="button" data-panels aria-pressed="false">收起面板</button>
      <button type="button" data-fullscreen aria-pressed="false">全屏视图</button>
    </div>
  </header>
  <div class="atlas-grid">
    <aside aria-label="当前图谱统计">
      <h3>当前视图</h3>
      <div class="counts" aria-live="polite">
        <div><strong data-metric="paper"></strong><small>论文</small></div>
        <div><strong data-metric="node"></strong><small>节点</small></div>
        <div><strong data-metric="edge"></strong><small>关系</small></div>
        <div><strong data-metric="citation"></strong><small>论文引用</small></div>
      </div>
      <h3>节点类型</h3><div class="distribution"></div>
      <h3>引用排名</h3><div class="citation-ranking"></div>
    </aside>
    <div class="orbit">
      <canvas tabindex="0" aria-label="三维图谱，拖动或方向键旋转，滚轮缩放"></canvas>
      <small class="mode"></small>
      <div class="orbit-tools">
        <button type="button" data-reset>返回全局</button>
        <button type="button" data-zoom="1.2" aria-label="放大">＋</button>
        <button type="button" data-zoom="0.83" aria-label="缩小">−</button>
      </div>
      <small class="orbit-hint">拖动旋转 · 滚轮缩放</small>
    </div>
    <aside class="inspector" aria-label="节点关系和原文证据"><h3>关系与证据</h3><div class="inspector-body"></div></aside>
  </div>
</section>
""",
    css=(ASSETS / "evidence-graph.css").read_text(encoding="utf-8"),
    js=(ASSETS / "evidence-graph.js").read_text(encoding="utf-8"),
)


@st.cache_data(show_spinner=False, max_entries=8)
def _bundle_payload(bundle, framework, root: Path, pdf_version):
    return bundled_graph(bundle, framework, root)


@st.cache_data(show_spinner=False, max_entries=12)
def _store_payload(path: Path, domain_id: str, version: str):
    return stored_graph(ResearchMindStore(path, read_only=True), domain_id)


@st.dialog("原文定位", width="large")
def _show_source(ref: dict, paper) -> None:
    st.subheader(ref["document_title"])
    st.caption(f"{ref['source_type']} · {ref['location']} · {ref['chunk_id']}")
    if ref["section_hint"]:
        st.caption(f"章节 · {ref['section_hint']}")
    st.text(ref["quote"])
    if paper.source_url.startswith(("https://", "http://")):
        st.link_button("打开论文来源", paper.source_url)
    if ref["source_type"] != "全文":
        return
    path = Path(paper.pdf_path)
    if not path.is_file() or fitz is None:
        st.info("当前无法打开本地 PDF，仍可按上方证据定位核对。")
        return
    try:
        with fitz.open(path) as pdf:
            page = pdf.load_page(ref["page_number"] - 1)
            image = page.get_pixmap(matrix=fitz.Matrix(1.45, 1.45)).tobytes("png")
    except (ValueError, OSError, RuntimeError) as exc:
        st.warning(f"无法定位 PDF 页 · {exc}")
        return
    st.image(image, caption=f"PDF 原文 · 第 {ref['page_number']} 页", width="stretch")


def render_evidence_graph(
    config: Settings, bundle: BundledKnowledgeBase, framework: LiteratureFramework,
) -> None:
    options = {"文献框架 · 项目论文": None}
    for label, path in (("专题库", config.adolescent_topic_db_path), ("历史库", config.legacy_db_path)):
        if not path.is_file():
            continue
        try:
            store = ResearchMindStore(path, read_only=True)
            for domain in store.list_domains():
                options[f"{label} · {domain.name}"] = (store, domain.domain_id)
        except ResearchMindStorageError as exc:
            st.warning(f"{label}暂不可用 · {exc}")
    selected = st.selectbox("图谱论文来源", options, key="atlas_source_library")
    with st.spinner("正在整理当前论文库的证据与关系…"):
        source = options[selected]
        if source is None:
            root = config.knowledge_base_dir
            paths = [root / "pdfs" / document.file_name for document in bundle.documents]
            version = tuple(path.stat().st_mtime_ns if path.is_file() else 0 for path in paths)
            payload, papers = _bundle_payload(bundle, framework, root, version)
        else:
            store, domain_id = source
            payload, papers = _store_payload(store.db_path, domain_id, graph_fingerprint(store, domain_id))
    version = sha256((selected + json.dumps(payload, ensure_ascii=False)).encode()).hexdigest()[:20]
    result = COMPONENT(data=payload, key=f"atlas-{version}", on_source_change=lambda: None)
    if isinstance(result.source, str) and result.source in payload["refs"]:
        ref = payload["refs"][result.source]
        paper = papers.get(ref["document_id"])
        if paper is not None:
            _show_source(ref, paper)
    st.caption("金色节点是本批次引用图中 PageRank 靠前且至少被引一次的论文。"
               "引用依据为参考文献中的 DOI、arXiv 标识，或无标识时唯一匹配的完整题名与年份。")
