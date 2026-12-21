"""基于 Function Calling 的公开文献检索与综述 Agent。

Agent 的公开检索由统一多源编排器按
Semantic Scholar → arXiv → OpenAlex → Crossref → PubMed 顺序聚合与回退，
只读取公开元数据。它不会爬取知网，也不会把外部论文自动写入用户上传
PDF 的本地 RAG 知识库。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from config import Settings, settings as default_settings
from researchmind.models import CandidatePaper
from services.llm_service import LLMConfigurationError, LLMService
from tools.arxiv_search import ArxivSearchError, arxiv_search
from tools.citation_formatter import format_gbt7714
from tools.semantic_scholar import (
    SemanticScholarError,
    SemanticScholarPaper,
    semantic_scholar_search,
)


SEMANTIC_SCHOLAR_TOOL = {
    "type": "function",
    "function": {
        "name": "semantic_scholar_search",
        "description": (
            "检索 Semantic Scholar 公开论文元数据。只返回题名、作者、"
            "年份、摘要、DOI 和开放获取链接，不下载论文全文。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "根据用户研究问题优化后的检索式，可包含中英文关键词、"
                        "研究对象、变量和结局指标。"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "需要返回的论文条数。",
                    "minimum": 1,
                    "maximum": 20,
                },
            },
            "required": ["query", "limit"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class LiteratureResearchResult:
    """一次公开文献 Agent 运行结果。"""

    original_query: str
    optimized_query: str
    papers: tuple[SemanticScholarPaper, ...]
    review: str
    references: tuple[str, ...]
    mode: str
    source: str
    warnings: tuple[str, ...] = ()
    success: bool = True
    message: str = ""
    report: dict[str, Any] | None = None
    candidates: tuple[CandidatePaper, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """转换供界面或后续模块使用的普通字典。"""

        return {
            "original_query": self.original_query,
            "optimized_query": self.optimized_query,
            "papers": [paper.to_dict() for paper in self.papers],
            "review": self.review,
            "references": list(self.references),
            "mode": self.mode,
            "source": self.source,
            "warnings": list(self.warnings),
            "success": self.success,
            "message": self.message,
            "report": self.report,
            "candidates": [candidate.__dict__ for candidate in self.candidates],
        }


class LiteratureResearchAgent:
    """通过模型 Function Calling 自动检索并整理公开文献。"""

    def __init__(
        self,
        config: Settings | None = None,
        llm_service: LLMService | None = None,
        search_tool: Callable[..., tuple[SemanticScholarPaper, ...]] | None = None,
        preprint_tool: Callable[..., tuple[SemanticScholarPaper, ...]] | None = None,
        fallback_tool: Callable[..., tuple[SemanticScholarPaper, ...]] | None = None,
        retriever: Any = None,
    ) -> None:
        self.config = config or default_settings
        self.llm_service = llm_service or LLMService(self.config)
        self.search_tool = search_tool or semantic_scholar_search
        self.preprint_tool = preprint_tool or arxiv_search
        # 第三回退源（如 OpenAlex/Crossref 适配层）；未注入时保持原两源链路。
        self.fallback_tool = fallback_tool
        # 统一多源编排器；注入后优先走多源聚合，未注入时保留旧回退链。
        self.retriever = retriever
        self._report_payload: dict[str, Any] | None = None
        self._last_candidates: tuple[CandidatePaper, ...] = ()

    def run(
        self,
        research_question: str,
        *,
        limit: int = 8,
    ) -> LiteratureResearchResult:
        """执行“理解问题 -> 优化检索式 -> 工具检索 -> 整理综述”。"""

        clean_question = research_question.strip()
        if not clean_question:
            return LiteratureResearchResult(
                original_query="",
                optimized_query="",
                papers=(),
                review="",
                references=(),
                mode="输入校验",
                source="",
                success=False,
                message="研究问题不能为空。",
            )
        if not 1 <= limit <= self.config.semantic_scholar_max_results:
            return LiteratureResearchResult(
                original_query=clean_question,
                optimized_query="",
                papers=(),
                review="",
                references=(),
                mode="输入校验",
                source="",
                success=False,
                message=(
                    "检索条数必须在 1 到 "
                    f"{self.config.semantic_scholar_max_results} 之间。"
                ),
            )

        if self.llm_service.is_configured:
            try:
                return self._run_with_function_calling(
                    clean_question,
                    limit=limit,
                )
            except LLMConfigurationError as exc:
                # 网络或服务商兼容性问题不应阻止公开文献检索。
                result = self._run_without_llm(
                    clean_question,
                    limit=limit,
                    extra_warnings=(
                        f"Function Calling 未完成，已切换到规则检索模式：{exc}",
                    ),
                )
                return result

        return self._run_without_llm(clean_question, limit=limit)

    def _run_with_function_calling(
        self,
        research_question: str,
        *,
        limit: int,
    ) -> LiteratureResearchResult:
        """执行标准两阶段 Function Calling 流程。"""

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是体育科研文献检索 Agent。先理解用户研究问题，"
                    "把研究对象、核心变量、结局指标和可能同义词整理成"
                    "适合 Semantic Scholar 的检索式，然后必须调用 "
                    "semantic_scholar_search 工具。不要直接编造检索结果。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"研究问题：{research_question}\n"
                    f"请最多检索 {limit} 条论文，并只通过工具获取真实元数据。"
                ),
            },
        ]
        assistant_message = self.llm_service.chat_messages(
            messages,
            tools=[SEMANTIC_SCHOLAR_TOOL],
            tool_choice="auto",
            temperature=0.1,
        )
        tool_calls = assistant_message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            raise LLMConfigurationError(
                "模型未返回 semantic_scholar_search 工具调用。"
            )

        selected_call = _select_semantic_scholar_call(tool_calls)
        arguments = _parse_tool_arguments(selected_call)
        optimized_query = str(arguments.get("query") or "").strip()
        if not optimized_query:
            raise LLMConfigurationError("模型返回的检索关键词为空。")
        requested_limit = _safe_limit(arguments.get("limit"), limit)

        search_warnings: list[str] = []
        papers, source = self._search_public_literature(
            optimized_query,
            limit=requested_limit,
            warnings=search_warnings,
        )
        references = tuple(format_gbt7714(paper) for paper in papers)

        if not papers:
            review = _build_empty_review(optimized_query)
            return LiteratureResearchResult(
                original_query=research_question,
                optimized_query=optimized_query,
                papers=(),
                review=review,
                references=(),
                mode="Function Calling",
                source=source,
                warnings=tuple(search_warnings),
                message="公开来源没有返回可核验论文，未生成综述或虚构引用。",
                report=self._report_payload,
                candidates=self._last_candidates,
            )

        messages.append(_sanitize_assistant_message(assistant_message))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": str(selected_call.get("id") or ""),
                "name": "semantic_scholar_search",
                "content": json.dumps(
                    [{"reference_id": f"P{i}", **paper.to_dict()} for i, paper in enumerate(papers, 1)],
                    ensure_ascii=False,
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    'Select papers whose supplied abstract directly addresses the research question. '
                    'Return only JSON like {"papers":["P1","P2"]}, using the exact paper IDs. '
                    'If no abstract provides direct evidence, return {"papers":[]}. '
                    'Do not write a prose review or use information beyond the tool results.'
                ),
            }
        )

        review_warning = ""
        try:
            review_message = self.llm_service.chat_messages(messages, temperature=0.2)
            raw = _message_text(review_message).strip()
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
            selection = json.loads(fenced[1] if fenced else raw)
            indices = selection.get("papers") if isinstance(selection, dict) else None
            if isinstance(indices, list):
                indices = [
                    int(index[1:]) if isinstance(index, str) and re.fullmatch(r"P[1-9][0-9]?", index) else index
                    for index in indices
                ]
            if (
                not isinstance(indices, list)
                or selection.keys() != {"papers"}
                or any(
                    type(index) is not int or not 1 <= index <= len(papers)
                    for index in indices
                )
            ):
                raise ValueError("模型没有返回有效的论文编号。")
            selected = tuple(
                index for index in dict.fromkeys(indices) if papers[index - 1].abstract.strip()
            )
            review = (
                _build_rule_based_review(papers, optimized_query, selected=selected)
                if selected else "当前返回的公开摘要不足以支持研究结论。请查看真实题录或获取全文。"
            )
        except (LLMConfigurationError, ValueError, RecursionError) as exc:
            review_warning = f"模型摘要筛选未完成，已展示规则整理的原始题录和摘要：{exc}"
            review = _build_rule_based_review(papers, optimized_query)
        if review_warning:
            search_warnings.append(review_warning)

        return LiteratureResearchResult(
            original_query=research_question,
            optimized_query=optimized_query,
            papers=papers,
            review=review,
            references=references,
            mode=(
                "模型筛选 · 公开摘要原文"
                if not review_warning
                else "Function Calling + 规则整理"
            ),
            source=source,
            warnings=tuple(search_warnings),
            message=(
                "筛选结果展示公开来源返回的题录和摘要，"
                "不能替代阅读论文全文。"
            ),
            report=self._report_payload,
            candidates=self._last_candidates,
        )

    def _run_without_llm(
        self,
        research_question: str,
        *,
        limit: int,
        extra_warnings: tuple[str, ...] = (),
    ) -> LiteratureResearchResult:
        """无模型密钥时保留真实检索，并明确使用规则整理。"""

        optimized_query = _rule_based_query(research_question)
        warnings = list(extra_warnings)
        papers, source = self._search_public_literature(
            optimized_query,
            limit=limit,
            warnings=warnings,
        )
        references = tuple(format_gbt7714(paper) for paper in papers)
        if not papers:
            return LiteratureResearchResult(
                original_query=research_question,
                optimized_query=optimized_query,
                papers=(),
                review=_build_empty_review(optimized_query),
                references=(),
                mode="规则检索",
                source=source,
                warnings=tuple(warnings),
                message=(
                    "未获得可核验元数据；本轮不生成综述或引用。"
                ),
                report=self._report_payload,
                candidates=self._last_candidates,
            )

        warnings.append(
            "当前为规则整理模式，只复述检索到的元数据和摘要，"
            "不会生成大模型式综合分析。"
        )
        return LiteratureResearchResult(
            original_query=research_question,
            optimized_query=optimized_query,
            papers=papers,
            review=_build_rule_based_review(papers, optimized_query),
            references=references,
            mode="规则整理（非大模型综述）",
            source=source,
            warnings=tuple(warnings),
            message=(
                "检索结果来自公开学术来源；摘要可能由来源缺失或截断，"
                "正式引用前必须打开原文核验。"
            ),
            report=self._report_payload,
            candidates=self._last_candidates,
        )

    def _search_public_literature(
        self,
        query: str,
        *,
        limit: int,
        warnings: list[str],
    ) -> tuple[tuple[SemanticScholarPaper, ...], str]:
        """优先统一多源编排器；未注入时按 SS→arXiv→备用来源回退。"""

        if self.retriever is not None:
            return self._search_with_retriever(query, limit, warnings)

        try:
            papers = self.search_tool(query, limit)
            if papers:
                return papers, "Semantic Scholar"
            warnings.append(
                "Semantic Scholar 未返回匹配论文，已尝试 arXiv 公共预印本。"
            )
        except (SemanticScholarError, ValueError, OSError) as exc:
            warnings.append(
                f"Semantic Scholar 检索失败，已尝试 arXiv：{exc}"
            )

        try:
            papers = self.preprint_tool(query, limit)
            if papers:
                return papers, "arXiv"
            warnings.append("arXiv 也未返回匹配预印本。")
        except (ArxivSearchError, ValueError, OSError) as exc:
            warnings.append(f"arXiv 检索失败：{exc}")

        if self.fallback_tool is not None:
            try:
                papers = self.fallback_tool(query, limit)
                if papers:
                    return papers, papers[0].source or "备用公开来源"
                warnings.append("备用公开来源也未返回匹配论文。")
            except (RuntimeError, ValueError, OSError) as exc:
                warnings.append(f"备用公开来源检索失败：{exc}")
        return (), "Semantic Scholar / arXiv / 备用来源"

    def _search_with_retriever(
        self,
        query: str,
        limit: int,
        warnings: list[str],
    ) -> tuple[tuple[SemanticScholarPaper, ...], str]:
        """调用统一多源编排器，聚合结果并保留各源状态报告。"""

        report = self.retriever.search(query, limit=limit)
        # The retriever collects up to `limit` per source. Apply the user-facing
        # total bound after merging, preferring titles that cover the query terms.
        terms = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", query.casefold()))

        def title_matches(candidate: CandidatePaper) -> int:
            title = candidate.title.casefold()
            words = set(re.findall(r"[a-z0-9]+", title))
            return sum(term in words or (not term.isascii() and term in title) for term in terms)

        self._last_candidates = tuple(sorted(report.candidates, key=title_matches, reverse=True)[:limit])
        self._report_payload = _report_to_payload(report)
        warnings.extend(report.warnings)

        papers = tuple(_candidate_to_paper(c) for c in self._last_candidates)
        success_sources = [
            source.source
            for source in report.sources
            if source.status == "success" and source.returned > 0
        ]
        source = "、".join(success_sources) if success_sources else "全部数据源失败"
        return papers, source


def _candidate_to_paper(candidate: CandidatePaper) -> SemanticScholarPaper:
    """把统一候选元数据适配为综述/引用/展示使用的论文对象。"""

    return SemanticScholarPaper(
        paper_id=candidate.candidate_id,
        title=candidate.title,
        authors=candidate.authors,
        year=candidate.year,
        abstract=candidate.abstract,
        doi=candidate.doi,
        pdf_url=candidate.pdf_url,
        url=candidate.source_url,
        venue=candidate.journal,
        publication_types=candidate.keywords,
        source=candidate.source,
    )


def _report_to_payload(report: Any) -> dict[str, Any]:
    """把多源检索报告序列化为界面可展示的字典。"""

    return {
        "query": report.query,
        "expanded_queries": list(report.expanded_queries),
        "total_raw": report.total_raw,
        "total_unique": report.total_unique,
        "verified_doi_count": report.verified_doi_count,
        "incomplete_count": report.incomplete_count,
        "unverifiable_count": report.unverifiable_count,
        "abstract_count": report.abstract_count,
        "fulltext_count": report.fulltext_count,
        "all_failed": report.all_failed,
        "sources": [
            {
                "source": source.source,
                "status": source.status,
                "requested": source.requested,
                "returned": source.returned,
                "elapsed_ms": source.elapsed_ms,
                "http_status": source.http_status,
                "error": source.error,
                "retryable": source.retryable,
                "attempts": source.attempts,
                "suggestion": source.suggestion,
            }
            for source in report.sources
        ],
        "warnings": list(report.warnings),
    }


def _select_semantic_scholar_call(
    tool_calls: list[Any],
) -> dict[str, Any]:
    """找到第一个 semantic_scholar_search 调用。"""

    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if (
            isinstance(function, dict)
            and function.get("name") == "semantic_scholar_search"
        ):
            return call
    raise LLMConfigurationError(
        "工具调用中没有 semantic_scholar_search。"
    )


def _parse_tool_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
    """兼容字符串和对象两种工具参数格式。"""

    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise LLMConfigurationError("工具调用缺少 function 字段。")
    raw_arguments = function.get("arguments")
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if not isinstance(raw_arguments, str):
        raise LLMConfigurationError("工具参数不是有效 JSON。")
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise LLMConfigurationError(
            "模型返回的工具参数不是有效 JSON。"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMConfigurationError("工具参数必须是 JSON 对象。")
    return parsed


def _safe_limit(value: Any, maximum: int) -> int:
    """限制模型请求的返回条数，防止异常超量调用。"""

    try:
        requested = int(value)
    except (TypeError, ValueError):
        requested = maximum
    return max(1, min(requested, maximum))


def _sanitize_assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    """保留 Function Calling 所需字段，避免传入无用响应字段。"""

    sanitized: dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content") or "",
    }
    if message.get("tool_calls"):
        sanitized["tool_calls"] = message["tool_calls"]
    return sanitized


def _message_text(message: dict[str, Any]) -> str:
    """从字符串或多段内容中提取 assistant 文本。"""

    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict)
        ).strip()
    return str(content or "").strip()


def _rule_based_query(question: str) -> str:
    """无模型时的保守检索式清理，不臆造英文术语。"""

    removals = ("研究", "关系研究", "影响因素研究")
    normalized = " ".join(question.split())
    for token in removals:
        normalized = normalized.replace(token, " ")
    return " ".join(normalized.split()) or question


def _build_empty_review(query: str) -> str:
    """没有真实结果时只说明检索状态，不生成学术结论。"""

    return (
        "## 检索结果\n\n"
        f"本轮使用检索式“{query}”查询公开学术来源，但没有获得"
        "可核验论文元数据。\n\n"
        "因此当前证据不足以生成研究现状、共识或研究空白。"
        "请调整关键词、稍后重试，或在获得真实论文后阅读全文核验。"
    )


def _build_rule_based_review(
    papers: tuple[SemanticScholarPaper, ...],
    query: str,
    *,
    selected: tuple[int, ...] | None = None,
) -> str:
    """仅整理真实元数据和摘要，并保留题录的原始编号。"""

    indices = selected if selected is not None else tuple(range(1, len(papers) + 1))
    included = tuple(papers[index - 1] for index in indices)
    years = [paper.year for paper in included if paper.year.isdigit()]
    venues = Counter(
        paper.venue for paper in included if paper.venue.strip()
    )
    year_range = (
        f"{min(years)}-{max(years)}"
        if years
        else "年份信息不足"
    )
    venue_text = (
        "、".join(
            f"{name}（{count} 篇）"
            for name, count in venues.most_common(3)
        )
        if venues
        else "来源未提供期刊或会议信息"
    )

    blocks = [
        "## 公开摘要（模型筛选）" if selected is not None else "## 研究现状概览（规则整理）",
        "",
        f"- 检索式：{query}",
        f"- 本节展示：{len(included)} 篇",
        f"- 年份范围：{year_range}",
        f"- 主要来源：{venue_text}",
        "",
        "## 逐篇摘要线索",
    ]
    for index, paper in zip(indices, included, strict=True):
        citation_line = "，".join(
            item
            for item in (
                paper.year or "年份信息缺失",
                paper.venue or "来源信息缺失",
            )
            if item
        )
        abstract = paper.abstract.strip()
        abstract_text = (
            abstract[:800] + ("..." if len(abstract) > 800 else "")
            if abstract
            else "来源未提供摘要，当前不能概括该文研究结论。"
        )
        blocks.extend(
            [
                "",
                f"### [P{index}] {paper.title}",
                f"{paper.authors_text}｜{citation_line}",
                "",
                abstract_text,
            ]
        )
    blocks.extend(
        [
            "",
            "## 证据边界",
            "",
            "以上内容只是对公开元数据和摘要的逐篇整理，"
            "不是系统综述。研究设计、样本、统计结果、局限和学术争议"
            "必须回到论文全文核验，当前不据此宣称形成学术共识。",
        ]
    )
    return "\n".join(blocks)
