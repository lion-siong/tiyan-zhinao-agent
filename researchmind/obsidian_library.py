"""将当前论文库单向同步到独立的本地 Obsidian 库。"""

import os
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode

from config import Settings
from researchmind.knowledge_map import KnowledgeMap, build_knowledge_map
from researchmind.storage import ResearchMindStore

START = "<!-- ResearchMind:begin -->"
END = "<!-- ResearchMind:end -->"
VAULT_NAME = "体研智脑论文库"


def vault_path() -> Path:
    if os.name == "nt":
        import winreg

        key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as folder:
            documents, _ = winreg.QueryValueEx(folder, "Personal")
        return Path(os.path.expandvars(documents)) / VAULT_NAME
    return Path.home() / "Documents" / VAULT_NAME


def vault_uri(root: Path, note: Path | str = "体研智脑.md") -> str:
    return "obsidian://open?" + urlencode({"path": str(root / note)}, quote_via=quote)


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        temporary.write(content)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _sync_note(path: Path, lines: list[str]) -> None:
    body = "\n".join(lines).replace(START, "").replace(END, "")
    block = f"{START}\n{body}\n{END}"
    if path.exists():
        current = path.read_text(encoding="utf-8")
        before, marker, rest = current.partition(START)
        _, end, after = rest.partition(END)
        if not marker or not end:
            raise ValueError(f"同步区标记缺失，请检查 {path}")
        updated = before + block + after
        if updated == current:
            return
    else:
        updated = block + "\n\n## 我的笔记\n"
    _atomic_write(path, updated.encode("utf-8"))


def framework_branches(knowledge_map: KnowledgeMap):
    """按现有主题、方向、变量组织可展开的框架。"""
    children = defaultdict(list)
    for node in (*knowledge_map.direction_nodes, *knowledge_map.variable_nodes):
        for parent in node.parent_ids:
            children[parent].append(node)
    return [
        (theme, [(node, children[node.node_id]) for node in children[theme.node_id]])
        for theme in knowledge_map.nodes
        if theme.level == 2
    ]


def sync_obsidian_vault(config: Settings, root: Path) -> tuple[int, int]:
    """同步活动论文与框架。返回论文记录数和去重后的可用 PDF 数。"""
    (root / ".obsidian").mkdir(parents=True, exist_ok=True)
    index = ["# 体研智脑论文库", "", "以下索引来自体研智脑当前在库记录。同步区下方可添加个人笔记。"]
    if (root / "科研知识闭环.md").is_file():
        index.extend(("", "[[科研知识闭环|进入科研知识闭环]]", ""))
    count = 0
    pdf_hashes = set()
    for source, db in (
        ("青少年专题", config.adolescent_topic_db_path),
        ("旧库", config.legacy_db_path),
    ):
        if not db.is_file():
            index.append(f"- {source}数据库未找到，跳过本次同步。")
            continue
        store = ResearchMindStore(db, read_only=True)
        for domain in store.list_domains():
            domain_key = sha256(domain.domain_id.encode()).hexdigest()[:16]
            folder = root / source / domain_key
            papers = store.list_papers(domain.domain_id)
            count += len(papers)
            index.append(f"- [[{source}/{domain_key}/知识框架|{domain.name}]] · {len(papers)} 条")
            links = {}
            attachments = {}
            evidence_by_paper = {}
            citations = defaultdict(list)
            for paper in papers:
                key = sha256(paper.paper_id.encode()).hexdigest()[:16]
                label = paper.title.replace("[", "（").replace("]", "）").replace("|", "｜")
                links[paper.paper_id] = f"[[{source}/{domain_key}/文献/{key}|{label}]]"
                evidence_by_paper[paper.paper_id] = store.list_evidence(paper.paper_id)
                pdf = Path(paper.pdf_path)
                if paper.pdf_path and pdf.is_file():
                    with pdf.open("rb") as stream:
                        digest = file_digest(stream, "sha256").hexdigest()
                        target = root / "PDF" / f"{digest}.pdf"
                        if not target.is_file():
                            stream.seek(0)
                            _atomic_write(target, stream.read())
                    pdf_hashes.add(digest)
                    attachments[paper.paper_id] = f"PDF/{digest}.pdf"

            framework = [f"# {domain.name}", "", f"来源 · {source} · {len(papers)} 条在库记录"]
            if source == "青少年专题":
                mapping = build_knowledge_map(
                    domain_name=domain.name,
                    papers=papers,
                    analyses={paper.paper_id: store.get_analysis(paper.paper_id) for paper in papers},
                    evidence_by_paper=evidence_by_paper,
                )
                for theme, directions in framework_branches(mapping):
                    framework.extend(("", f"## {theme.label}", theme.description))
                    if not directions:
                        framework.append("当前没有可定位到原文证据的研究方向。")
                    for direction, variables in directions:
                        framework.extend(("", f"### {direction.label}", direction.description))
                        if variables:
                            framework.append("研究变量 · " + "、".join(node.label for node in variables))
                        for ref in direction.evidence[:3]:
                            link = links[ref.document_id]
                            pdf_link = attachments.get(ref.document_id)
                            location = ref.location_label
                            if pdf_link and ref.source_type == "全文":
                                location = f"[[{pdf_link}#page={ref.page_number}|{location}]]"
                            framework.append(f"- {link} · {location} · {' '.join(ref.quote.split())}")
                for edge in mapping.edges:
                    if edge.edge_kind == "paper_citation":
                        citing, cited = edge.paper_ids
                        citations[citing].append(f"- {links[cited]} · {edge.evidence[0].location_label}")

            framework.extend(("", "## 在库论文"))
            by_category = defaultdict(list)
            for paper in papers:
                link = links[paper.paper_id]
                by_category[paper.category or "待分类"].append(link)
                attachment = attachments.get(paper.paper_id)
                details = [
                    f"# {paper.title}", "", paper.citation, "",
                    f"- 解析状态 · {paper.parse_status}",
                    f"- 本地全文 · [[{attachment}|打开 PDF]]" if attachment else "- 本地全文 · 缺少可用 PDF",
                ]
                if paper.source_url.startswith(("https://", "http://")):
                    details.append(f"- 来源 · <{paper.source_url}>")
                if citations[paper.paper_id]:
                    details.extend(("", "## 已核验库内引用", *citations[paper.paper_id]))
                if paper.abstract:
                    details.extend(("", "## 摘要", paper.abstract))
                key = sha256(paper.paper_id.encode()).hexdigest()[:16]
                _sync_note(folder / "文献" / f"{key}.md", details)
            for category, entries in by_category.items():
                framework.extend(("", f"### {category}", *(f"- {link}" for link in entries)))
            _sync_note(folder / "知识框架.md", framework)

    index.extend(("", "旧笔记和附件会保留。各分区的「在库论文」反映最近一次同步的活动记录。"))
    _sync_note(root / "体研智脑.md", index)
    return count, len(pdf_hashes)
