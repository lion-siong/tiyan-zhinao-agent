"""科研问答可调用的学术工具和分节写作子工作流。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from services.llm_service import LLMResponse, LLMService
from services.prompt_service import (
    ACADEMIC_ABSTRACT_LABELS,
    ACADEMIC_HEADINGS,
    ACADEMIC_INTEGRITY_RULES,
    ACADEMIC_PROSE_RULES,
    ACADEMIC_SECTION_RULES,
    academic_heading_instruction,
)
from services.writing_service import (
    academic_section_issue,
    ground_abstract,
    grounded_research_sections,
    validate_academic_sections,
)
from tools.academic_editing import academic_polish_and_grammar, academic_translate
from tools.paper_pdf import export_paper_to_pdf


ACADEMIC_TOOLS = {
    "academic_polish_and_grammar": academic_polish_and_grammar,
    "academic_translate": academic_translate,
    "export_paper_to_pdf": export_paper_to_pdf,
}


def propose_paper_outline(
    service: LLMService, topic: str, language: str, sources: str,
) -> LLMResponse:
    """提出研究问题、中心论点和章节安排，等待用户确认。"""
    if not topic.strip():
        raise ValueError("请填写论文主题或核心论点。")
    template = "\n".join(
        f"## {heading}\n- {rule}" for heading, rule in
        zip(ACADEMIC_HEADINGS[language], ACADEMIC_SECTION_RULES, strict=True)
    )
    result = service.answer(
        json.dumps({"主题或论点": topic, "支持材料": sources}, ensure_ascii=False),
        allow_simulation=False,
        system_prompt=(
            f"请用 {language} 仅拟论文大纲。第一行以 '# ' 开头写论文标题。"
            "照下面的标题模板安排大纲，在每个标题后写一两条拟写要点与证据缺口。"
            "采用 CARS 安排引言。大纲描述拟写事项，不写已做的研究或未证实的发现。"
            f"不要输出代码围栏。{ACADEMIC_INTEGRITY_RULES}\n{academic_heading_instruction(language)}\n"
            f"保留各二级标题，把每条通用要点换成与当前主题相关的安排：\n{template}"
        ),
    )
    if not result.success:
        return result
    outline = result.answer.strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?[^\S\n]*\n(.*?)\n```", outline, re.I | re.S)
    if fenced:
        outline = fenced[1].strip()
    if not re.search(r"^# \S", outline, re.M):
        title = topic.strip().splitlines()[0].strip(" #")[:300] or "论文大纲"
        outline = f"# {title}\n\n{outline}"
    return LLMResponse(outline, result.mode)


@dataclass
class ApprovedPaper:
    """已确认的大纲及逐节生成的正文。"""

    topic: str
    language: str
    sources: str
    outline: str
    title: str
    sections: tuple[str, ...]
    drafts: dict[str, str] = field(default_factory=dict, init=False)

    @classmethod
    def confirm(cls, topic: str, language: str, sources: str, outline: str) -> ApprovedPaper:
        titles = re.findall(r"^# ([^\n]+)", outline, re.M)
        sections = tuple(name.strip() for name in re.findall(r"^## ([^\n]+)", outline, re.M))
        if len(titles) != 1 or not titles[0].strip():
            raise ValueError("大纲须包含一个 # 论文标题。")
        validate_academic_sections(sections, language)
        return cls(topic, language, sources, outline, titles[0].strip(), sections)

    def draft_section(self, service: LLMService, section: str) -> LLMResponse:
        if section not in self.sections:
            raise ValueError("只能撰写已确认大纲中的章节。")
        section_index = ACADEMIC_HEADINGS[self.language].index(section)
        if section_index in (3, 4):
            kind = "methods" if section_index == 3 else "results"
            try:
                text = grounded_research_sections(service, self.sources, self.language)[kind]
            except ValueError as exc:
                return LLMResponse("", "证据筛选", False, str(exc))
            self.drafts[section] = text
            return LLMResponse(text, "原文依据")
        abstract_format = ""
        research = None
        if section_index == 0:
            labels = "、".join(ACADEMIC_ABSTRACT_LABELS[self.language])
            abstract_format = f"摘要依次使用 {labels} 四个标签，每个标签后跟冒号和内容。"
            try:
                headings = ACADEMIC_HEADINGS[self.language]
                if headings[3] in self.drafts and headings[4] in self.drafts:
                    research = {"methods": self.drafts[headings[3]], "results": self.drafts[headings[4]]}
                else:
                    research = grounded_research_sections(service, self.sources, self.language)
            except ValueError as exc:
                return LLMResponse("", "证据筛选", False, str(exc))
        result = service.answer(
            json.dumps(
                {
                    "主题或论点": self.topic,
                    "已确认大纲": self.outline,
                    "支持材料": self.sources,
                    "从材料提取的方法与结果": research,
                    "已有章节": {name: text for name, text in self.drafts.items() if name != section},
                    "本次章节": section,
                },
                ensure_ascii=False,
            ),
            allow_simulation=False,
            system_prompt=(
                f"用 {self.language} 只写「{section}」正文。{ACADEMIC_SECTION_RULES[section_index]}\n"
                f"{ACADEMIC_PROSE_RULES}\n{ACADEMIC_INTEGRITY_RULES}\n"
                f"{abstract_format}禁止生成标题、其他章节或参考文献表。"
            ),
        )
        if not result.success:
            return result
        body = result.answer.removeprefix(f"## {section}\n").strip()
        if re.search(r"^#{1,2}\s", body, flags=re.M):
            return LLMResponse("", "输出校验", False, "该节包含其他章节标题，请重试。")
        if research is not None:
            try:
                body = ground_abstract(body, self.language, research)
            except ValueError:
                body = ""
        issue = academic_section_issue(body, section, self.language, self.sources)
        if issue and research is not None:
            labels = ACADEMIC_ABSTRACT_LABELS[self.language]
            topic = self.topic.strip().splitlines()[0]
            background, implications = (
                (f"本文围绕「{topic}」提出研究问题。", "本稿可用于明确证据缺口和后续研究方向。")
                if self.language == "中文" else
                (f"This paper addresses the following research topic: {topic}.",
                 "The draft identifies evidence gaps and priorities for further research.")
            )
            fallback = "\n".join(f"{label}：{value}" for label, value in
                                 zip(labels, (background, research["methods"], research["results"], implications),
                                     strict=True))
            body = ground_abstract(fallback, self.language, research)
            issue = academic_section_issue(body, section, self.language, self.sources)
            if not issue:
                self.drafts[section] = body
                return LLMResponse(body, "材料摘要")
        if issue:
            return LLMResponse("", "输出校验", False, issue)
        self.drafts[section] = body
        return LLMResponse(body, result.mode)

    def markdown(self) -> str:
        """按已确认的顺序拼接成功生成的章节。"""
        return "\n\n".join([
            f"# {self.title}",
            *(f"## {section}\n\n{self.drafts[section]}"
              for section in self.sections if section in self.drafts),
        ])
