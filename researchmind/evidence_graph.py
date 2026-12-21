"""论文框架页面使用的可追溯图谱投影。"""

from collections import defaultdict
from pathlib import Path

from researchmind.agents import PaperReader
from researchmind.evidence_quality import evidence_quality_flags
from researchmind.knowledge_map import THEMES, _match_themes, _match_metadata_themes, _metadata_evidence, _reference_citation_edges
from researchmind.models import EvidenceRef, PaperRecord
from researchmind.pdf_references import pdf_reference_entries
from researchmind.storage import ResearchMindStore
from tools.knowledge_base import BundledKnowledgeBase
from tools.literature_framework import LiteratureFramework

STRUCTURE = (
    ("population", "研究人群", "报告研究人群", "方法"),
    ("methods", "研究方法", "使用方法", "方法"),
    ("interventions", "干预方式", "报告干预", "方法"),
    ("measures", "结局指标", "报告结局指标", "方法"),
    ("results", "研究结局", "报告结局", "结果"),
)


def bundled_graph(bundle: BundledKnowledgeBase, framework: LiteratureFramework, root: Path):
    papers = {}
    sources = {}
    for document in bundle.documents:
        papers[document.document_id] = PaperRecord(
            paper_id=document.document_id, domain_id="bundled", title=document.title,
            authors=document.authors, year=str(document.year), journal=document.journal,
            doi=document.doi, source_url=document.source_url, abstract="",
            keywords=document.keywords, pdf_path=str(root / "pdfs" / document.file_name),
            source=bundle.library_name, verification_status="", created_at="",
        )
        sources[document.file_name] = document
    evidence = defaultdict(list)
    for chunk in bundle.chunks:
        document = sources[chunk.document_name]
        evidence[document.document_id].append(EvidenceRef(
            chunk.chunk_id, document.document_id, document.title,
            document.file_name, chunk.page_number, chunk.text,
        ))
    topics = []
    for dimension in framework.dimensions:
        refs = defaultdict(list)
        for item in dimension.evidence:
            if item.document_id in papers:
                refs[item.document_id].append(EvidenceRef(
                    item.chunk_id, item.document_id, item.document_title,
                    item.file_name, item.page_number, item.excerpt,
                ))
        topics.append((dimension.key, dimension.title, refs))
    entries = {key: pdf_reference_entries(Path(paper.pdf_path), key, paper.title)
               for key, paper in papers.items()}
    return _project(papers, {key: tuple(items) for key, items in evidence.items()}, topics,
                    original_entries=entries)


def stored_graph(store: ResearchMindStore, domain_id: str):
    papers = {paper.paper_id: paper for paper in store.list_papers(domain_id)}
    evidence = {key: store.list_evidence(key) for key in papers}
    analyses = {key: store.get_analysis(key) or PaperReader.extract(paper, evidence[key])
                for key, paper in papers.items()}
    by_theme = defaultdict(dict)
    for key, paper in papers.items():
        matches = _match_themes(paper, evidence[key], analyses[key])
        metadata = _metadata_evidence(paper)
        if metadata is not None:
            for theme, refs in _match_metadata_themes(paper, metadata).items():
                matches.setdefault(theme, refs)
        for theme, refs in matches.items():
            by_theme[theme][key] = refs
    topics = [(theme.theme_id, theme.label, by_theme[theme.theme_id]) for theme in THEMES]
    return _project(papers, evidence, topics, analyses)


def _citation_ranking(paper_nodes, citations):
    incoming = {node: set() for node in paper_nodes}
    outgoing = {node: set() for node in paper_nodes}
    for edge in citations:
        outgoing[edge.source_id].add(edge.target_id)
        incoming[edge.target_id].add(edge.source_id)
    size = len(incoming)
    if not citations:
        return []
    rank = dict.fromkeys(incoming, 1 / size)
    for _ in range(100):
        baseline = (0.15 + 0.85 * sum(rank[node] for node in rank if not outgoing[node])) / size
        updated = {node: baseline + 0.85 * sum(rank[src] / len(outgoing[src]) for src in sorted(sources))
                   for node, sources in incoming.items()}
        if sum(abs(updated[node] - rank[node]) for node in rank) < 1e-10:
            rank = updated
            break
        rank = updated
    scores = [{"id": node, "pagerank": rank[node], "in_degree": len(incoming[node]),
               "degree": len(incoming[node] | outgoing[node]) / (size - 1)}
              for node in rank if incoming[node] or outgoing[node]]
    return sorted(scores, key=lambda row: (-row["pagerank"], -row["degree"], row["id"]))


def _project(papers, evidence, topics, analyses=None, original_entries=None):
    nodes = {}
    edges = []
    refs = {}
    membership = defaultdict(list)
    paper_nodes = {key: f"paper:{key}" for key in papers}

    def add_edge(source, target, relation, paper_ids, items):
        evidence_ids = []
        for item in items[:2]:
            key = f"{item.document_id}:{item.chunk_id}"
            refs[key] = {**item.to_dict(), "location": item.location_label}
            if key not in evidence_ids:
                evidence_ids.append(key)
        edges.append({"source": source, "target": target, "relation": relation,
                      "papers": list(paper_ids), "refs": evidence_ids})
        return evidence_ids

    for topic_id, title, grouped in topics:
        if not grouped:
            continue
        topic_id = f"topic:{topic_id}"
        nodes[topic_id] = {"id": topic_id, "label": title, "type": "研究主题",
                           "papers": list(grouped), "topics": [topic_id]}
        for paper_id, items in grouped.items():
            membership[paper_id].append(topic_id)
            add_edge(paper_nodes[paper_id], topic_id, "共同主题", (paper_id,), items)

    for key, paper in papers.items():
        node_id = paper_nodes[key]
        data = {"papers": [key], "topics": membership[key], "year": paper.year}
        nodes[node_id] = {"id": node_id, "label": paper.title, "type": "论文",
                          "description": paper.citation, **data}
        analysis = analyses[key] if analyses is not None else PaperReader.extract(paper, evidence.get(key, ()))
        for field, kind, relation, section in STRUCTURE:
            items = tuple(ref for ref in analysis.field_evidence(field) if ref.document_id == key)
            if not items:
                continue
            confirmed_section = tuple(
                ref for ref in items
                if evidence_quality_flags(ref.quote, section_hint=ref.section_hint, source_type=ref.source_type)[1] == section
            )
            if confirmed_section:
                items = confirmed_section
            else:
                relation = f"{kind}线索"
            concept = f"{field}:{key}"
            preview = " ".join(items[0].quote.split())
            nodes[concept] = {"id": concept, "label": preview[:62],
                              "type": kind, **data}
            evidence_ids = add_edge(node_id, concept, relation, (key,), items)
            evidence_id = evidence_ids[0]
            evidence_node = f"evidence:{evidence_id}"
            nodes[evidence_node] = {"id": evidence_node, "label": items[0].location_label,
                                    "type": "证据", **data}
            add_edge(concept, evidence_node, "证据定位", (key,), items[:1])

    citations = _reference_citation_edges(paper_nodes, papers, evidence, original_entries)
    for citation in citations:
        add_edge(citation.source_id, citation.target_id, "论文引用", citation.paper_ids, citation.evidence)
        edges[-1]["origin"] = citation.relation_origin
    ranking = _citation_ranking(paper_nodes.values(), citations)
    for item in ranking:
        nodes[item["id"]]["citation_score"] = item
    for item in [score for score in ranking if score["in_degree"]][:3]:
        nodes[item["id"]]["cornerstone"] = True
    return {"nodes": list(nodes.values()), "edges": edges, "refs": refs, "ranking": ranking}, papers
