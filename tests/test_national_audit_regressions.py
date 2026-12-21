"""Targeted regressions from the independent acceptance run."""

import pymupdf
import pytest

from researchmind.evidence_quality import RESEARCH_QUESTIONS, classify_result_direction
from services.llm_service import LLMResponse
from services.rag_service import EvidenceRAGService, HybridEvidenceIndex, LocalEvidenceIndex
from services.vector_service import EvidenceVectorStore
from tools.document_chunker import EvidenceChunk
from tools.pdf_reader import extract_pdf_text


class FixedReply:
    is_configured = True

    def __init__(self, reply):
        self.reply = reply

    def answer(self, question, *, allow_simulation, system_prompt):
        assert allow_simulation is False
        return LLMResponse(self.reply, "大模型回答")


@pytest.mark.parametrize("reply", ['{"evidence":[2]}', '{"evidence":[true]}',
                                    '{"evidence":[1],"answer":"invented claim"}'])
def test_invalid_model_selection_is_never_displayed(reply):
    index = LocalEvidenceIndex([EvidenceChunk("sample", "sample.pdf", 4, "Recorded oxygen uptake.")])
    result = EvidenceRAGService(index, FixedReply(reply)).answer_question("oxygen", use_llm=True)

    assert not result.success
    assert not result.answer
    assert result.evidence[0].chunk.page_number == 4


def test_model_can_select_only_existing_verbatim_evidence():
    chunk = EvidenceChunk("sample", "sample.pdf", 4, "Recorded oxygen uptake.")
    index = LocalEvidenceIndex([chunk])
    result = EvidenceRAGService(index, FixedReply('{"evidence":[1]}')).answer_question("oxygen", use_llm=True)

    assert result.success
    assert chunk.citation in result.answer
    assert chunk.text in result.answer


def test_explicit_model_abstention_has_no_selected_excerpt():
    index = LocalEvidenceIndex([EvidenceChunk("sample", "sample.pdf", 4, "Recorded oxygen uptake.")])
    result = EvidenceRAGService(index, FixedReply('{"evidence":[]}')).answer_question("oxygen", use_llm=True)

    assert result.mode == "证据不足"
    assert "Recorded oxygen uptake." not in result.answer


class ScopeEncoder:
    def encode_documents(self, texts):
        return [[0.8, 0.6] if text == "selected" else [1.0, 0.0] for text in texts]

    def encode_query(self, text):
        return [1.0, 0.0]


def test_chroma_limits_candidates_to_selected_paper_before_ranking(tmp_path):
    index = EvidenceVectorStore(tmp_path, encoder=ScopeEncoder())
    selected = EvidenceChunk("selected", "selected.pdf", 1, "selected")
    unselected = [EvidenceChunk(f"other-{i}", "other.pdf", i + 1, "other") for i in range(15)]
    try:
        index.sync_chunks([selected, *unselected])
        hits = HybridEvidenceIndex([selected], index, restrict_vector_scope=True).search("query", mode="semantic")
        assert [hit.chunk for hit in hits] == [selected]
    finally:
        index.close()


@pytest.mark.parametrize(("quote", "expected"), [
    ("干预没有显著改善心肺耐力。", "无显著关系"),
    ("干预未改善心肺耐力。", "待评估"),
    ("干预没有显著改善心肺耐力，但提高最大摄氧量。", "混合结果"),
])
def test_negated_benefit_is_not_a_directional_effect(quote, expected):
    direction, _ = classify_result_direction(quote, RESEARCH_QUESTIONS[0])
    assert direction == expected


def test_processing_count_only_includes_pages_actually_read():
    with pymupdf.open() as document:
        for _ in range(10):
            document.new_page().insert_text((30, 30), "Additional PDF text " * 10)
        result = extract_pdf_text(document.tobytes(), max_chars=70)

    assert result.truncated
    assert result.page_count == 10
    assert result.processed_pages == 1
    assert [page.page_number for page in result.pages] == [1]


def test_citation_edges_require_original_numbered_reference_identifier():
    from types import SimpleNamespace

    from researchmind.knowledge_map import _reference_citation_edges
    from researchmind.models import EvidenceRef

    records = {
        "citing": SimpleNamespace(doi="10.1000/source", source_url=""),
        "cited": SimpleNamespace(doi="10.48550/arxiv.1607.06450", source_url=""),
    }
    nodes = {paper: f"paper:{paper}" for paper in records}
    abstract = EvidenceRef("ab", "citing", "Test", "test.pdf", 1,
                           "References\n[1] arXiv:1607.06450", source_type="摘要")
    body = EvidenceRef("body", "citing", "Test", "test.pdf", 2,
                       "We use work available at arXiv:1607.06450.")
    records_without_reference = {"citing": (abstract, body)}
    assert not _reference_citation_edges(nodes, records, records_without_reference)

    reference = EvidenceRef("ref", "citing", "Test", "test.pdf", 9,
                            "References\n[1] Ba et al. Layer Normalization. arXiv:1607.06450, 2016.")
    result, = _reference_citation_edges(nodes, records, {"citing": (abstract, body, reference)})
    assert result.source_id == "paper:citing"
    assert result.target_id == "paper:cited"
    assert result.evidence == (reference,)


def test_pdf_references_and_directed_ranking(tmp_path):
    from dataclasses import replace

    from researchmind.evidence_graph import _citation_ranking
    from researchmind.knowledge_map import _reference_citation_edges
    from researchmind.models import PaperRecord
    from researchmind.pdf_references import pdf_reference_entries

    path = tmp_path / "citing.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text(
            (72, 72), "Body mention 10.1234/outside\nReferences\n"
            "1. Lee, A. Reliable outcomes in controlled field trials. 2022.\n"
            "2. Li, B. Physical activity dataset report. 2021. doi:10.1234/outside",
        )
        document.save(path)
    citing = PaperRecord("citing", "domain", "Citing", (), "2024", "", "", "", "", (), str(path), "", "", "")
    cited = replace(citing, paper_id="cited", title="Reliable outcomes in controlled field trials", year="2022")
    conflict = replace(citing, paper_id="conflict", title="Physical activity dataset report", year="2021")
    papers = {item.paper_id: item for item in (citing, cited, conflict)}
    nodes = {key: key for key in papers}
    entries = pdf_reference_entries(path, citing.paper_id, citing.title)
    assert len(entries) == 2 and all(item.page_number == 1 for item in entries)
    edges = _reference_citation_edges(nodes, papers, {}, {citing.paper_id: entries})
    edge, = edges
    assert edge.target_id == "cited"
    assert edge.evidence == (entries[0],)
    ranking = _citation_ranking(nodes, edges)
    assert [item["id"] for item in ranking] == ["cited", "citing"]
    assert ranking[0]["in_degree"] == 1 and ranking[0]["degree"] == 0.5


def test_arxiv_updates_are_identified_without_deleting_old_versions(tmp_path):
    from services.user_paper_rag import UserPaperRAGService

    def edition(version):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((30, 30), f"arXiv:1706.03762v{version} [cs.CL]\nAttention mechanism")
            return document.tobytes()

    service = UserPaperRAGService(base_dir=tmp_path)
    earlier = service.ingest_pdf("paper.pdf", edition(1), sync_vector=False)
    later = service.ingest_pdf("paper.pdf", edition(7), sync_vector=False)
    assert earlier.record.arxiv_id == later.record.arxiv_id == "1706.03762"
    assert later.record.arxiv_version == 7
    assert "最高版本为 v7" in later.warning
    assert len(service.list_papers()) == 2
    hit = service.answer("attention", [later.record.paper_key], retrieval_mode="bm25").evidence[0]
    assert "arXiv:1706.03762v7" in hit.chunk.citation
