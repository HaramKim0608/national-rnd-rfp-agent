"""Live Web Research Agent with Gemini Google Search Grounding, Tavily API, and Open Web RSS/Academic fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

from .llm_client import _extract_json_block, load_dotenv_if_present
from .schemas import ResearchFinding, RfpCoreInput, WebResearchReport


USER_AGENT = "NationalRndRfpAgent/1.0 (+https://localhost)"


def _http_get_bytes(url: str, timeout: int = 12) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: int = 35) -> Dict[str, Any]:
    req_headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_html_tags(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_rss_date(raw_date: str) -> str:
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y.%m.%d")
    except Exception:
        return raw_date[:16]


class WebResearchAgent:
    """Real-time web researcher for National R&D policy, research, and market trends.

    Supported backends:
        - "auto": Gemini Google Search Grounding (if GEMINI_API_KEY) -> Tavily (if TAVILY_API_KEY) -> open_web (Google News RSS + Crossref)
        - "gemini_grounding": Gemini API native Google Search Grounding (`google_search` tool)
        - "tavily": Tavily Search API (`TAVILY_API_KEY`)
        - "open_web": Zero-key official feeds (Google News RSS for Korean policy/market trends + Crossref open academic API for research trends)
        - "off": Disabled
    """

    def __init__(
        self,
        backend: str = "off",
        gemini_model: Optional[str] = None,
        timeout_seconds: int = 15,
    ) -> None:
        load_dotenv_if_present()
        self.requested_backend = (backend or "off").lower().strip()
        self.timeout_seconds = timeout_seconds
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.gemini_model = gemini_model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.tavily_api_key = os.environ.get("TAVILY_API_KEY")

    def resolve_backend(self) -> str:
        if self.requested_backend == "off":
            return "off"
        if self.requested_backend == "auto":
            if self.gemini_api_key:
                return "gemini_grounding"
            if self.tavily_api_key:
                return "tavily"
            return "open_web"
        return self.requested_backend

    def research(self, core_input: RfpCoreInput, max_findings: int = 6) -> WebResearchReport:
        backend = self.resolve_backend()
        if backend == "off":
            return WebResearchReport(enabled=False, backend_used="off")

        if backend == "gemini_grounding":
            if not self.gemini_api_key:
                return WebResearchReport(
                    enabled=True,
                    backend_used="gemini_grounding",
                    warnings=["GEMINI_API_KEY가 설정되지 않아 Gemini Google Search Grounding을 실행할 수 없음"],
                )
            return self._run_gemini_grounding(core_input, max_findings=max_findings)

        if backend == "tavily":
            if not self.tavily_api_key:
                return WebResearchReport(
                    enabled=True,
                    backend_used="tavily",
                    warnings=["TAVILY_API_KEY가 설정되지 않아 Tavily 웹 검색을 실행할 수 없음"],
                )
            return self._run_tavily(core_input, max_findings=max_findings)

        if backend == "open_web":
            return self._run_open_web(core_input, max_findings=max_findings)

        return WebResearchReport(
            enabled=True,
            backend_used=backend,
            warnings=["지원하지 않는 웹 리서치 백엔드: {}".format(backend)],
        )

    # ------------------------------------------------------------------
    # Backend 1: Gemini Google Search Grounding
    # ------------------------------------------------------------------
    def _run_gemini_grounding(self, inp: RfpCoreInput, max_findings: int = 6) -> WebResearchReport:
        queries = [
            "{} 국내외 정책동향 정부 계획".format(inp.tech_field),
            "{} 최신 연구개발 기술동향".format(inp.project_title),
            "{} 글로벌 국내 시장 규모 동향 CAGR".format(inp.tech_field),
        ]
        prompt = (
            "당신은 대한민국 국가 R&D RFP 리서치 에이전트입니다.\n"
            "Google 검색 도구를 사용하여 아래 과제와 관련된 최신 [정책동향], [연구동향], [시장동향] 근거를 조사하고 "
            "반드시 실제 검색된 사실만 JSON으로 정리하세요.\n\n"
            "- 과제명: {}\n"
            "- 기술분야: {}\n"
            "- 사업명: {}\n"
            "- 핵심 연구내용: {}\n\n"
            "출력 JSON 스키마:\n"
            "{{\n"
            '  "synthesized_summary": "검색된 최신 동향 핵심 요약 (2문장, 개조식)",\n'
            '  "findings": [\n'
            "    {{\n"
            '      "category": "정책동향 또는 연구동향 또는 시장동향",\n'
            '      "region": "국내 또는 국외",\n'
            '      "title": "핵심 동향 소제목",\n'
            '      "summary": "명사형 개조식 근거 요약 (수치·법령·사례 포함)",\n'
            '      "source_name": "출처 기관/매체/보고서명",\n'
            '      "source_url": "https://...",\n'
            '      "published_date": "YYYY 또는 YYYY.MM"\n'
            "    }}\n"
            "  ]\n"
            "}}\n"
            "최대 {}건 이내로 정확하고 검증 가능한 항목만 작성하세요."
        ).format(
            inp.project_title,
            inp.tech_field,
            inp.program_name,
            ", ".join(inp.core_research_topics[:3]),
            max_findings,
        )

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "{}:generateContent?key={}".format(self.gemini_model, self.gemini_api_key)
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.2},
        }

        warnings: List[str] = []
        findings: List[ResearchFinding] = []
        summary = ""
        executed_queries = list(queries)

        try:
            body = _http_post_json(url, payload, timeout=max(30, self.timeout_seconds))
            cand = (body.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts", [])
            raw_text = "".join(p.get("text", "") for p in parts)

            # Extract Google Grounding metadata (verified search queries & URLs)
            gm = cand.get("groundingMetadata") or {}
            if gm.get("webSearchQueries"):
                executed_queries = [str(q) for q in gm["webSearchQueries"]]
            grounding_urls: List[Dict[str, str]] = []
            for chunk in gm.get("groundingChunks") or []:
                web_info = chunk.get("web") or {}
                if web_info.get("uri"):
                    grounding_urls.append(
                        {
                            "title": str(web_info.get("title") or ""),
                            "uri": str(web_info.get("uri") or ""),
                        }
                    )

            try:
                parsed = _extract_json_block(raw_text)
                summary = str(parsed.get("synthesized_summary") or "").strip()
                for idx, item in enumerate(parsed.get("findings") or []):
                    if not isinstance(item, dict):
                        continue
                    src_url = str(item.get("source_url") or "").strip()
                    src_name = str(item.get("source_name") or "").strip()
                    if (not src_url or not src_url.startswith("http")) and idx < len(grounding_urls):
                        src_url = grounding_urls[idx]["uri"]
                        if not src_name:
                            src_name = grounding_urls[idx]["title"]
                    findings.append(
                        ResearchFinding(
                            category=str(item.get("category") or "연구동향"),
                            region=str(item.get("region") or "국내"),
                            title=str(item.get("title") or "").strip(),
                            summary=str(item.get("summary") or "").strip(),
                            source_name=src_name or "Google Search Grounding",
                            source_url=src_url,
                            published_date=str(item.get("published_date") or "").strip(),
                        )
                    )
            except Exception:
                # Fallback if model returned prose with grounding chunks
                summary = raw_text.strip()[:400]
                for g in grounding_urls[:max_findings]:
                    findings.append(
                        ResearchFinding(
                            category="연구동향",
                            region="국내",
                            title=g["title"] or inp.tech_field,
                            summary=g["title"],
                            source_name="Google Search",
                            source_url=g["uri"],
                        )
                    )
        except Exception as exc:
            warnings.append("Gemini Google Search Grounding 호출 실패: {}".format(exc))

        return WebResearchReport(
            enabled=True,
            backend_used="gemini_grounding",
            queries_executed=executed_queries,
            findings=findings[:max_findings],
            synthesized_summary=summary,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Backend 2: Tavily Search API
    # ------------------------------------------------------------------
    def _run_tavily(self, inp: RfpCoreInput, max_findings: int = 6) -> WebResearchReport:
        query_specs = [
            ("정책동향", "국내", "{} 정책 기본계획 국가 R&D".format(inp.tech_field)),
            ("연구동향", "국외", "{} technology trend research 2025 2026".format(inp.tech_field)),
            ("시장동향", "국내", "{} 시장 규모 동향 성장률".format(inp.tech_field)),
        ]
        findings: List[ResearchFinding] = []
        warnings: List[str] = []
        executed: List[str] = []

        for cat, region, q in query_specs:
            executed.append(q)
            try:
                resp = _http_post_json(
                    "https://api.tavily.com/search",
                    {
                        "api_key": self.tavily_api_key,
                        "query": q,
                        "search_depth": "basic",
                        "max_results": max(1, max_findings // 3),
                    },
                    timeout=self.timeout_seconds,
                )
                for item in resp.get("results") or []:
                    findings.append(
                        ResearchFinding(
                            category=cat,
                            region=region,
                            title=str(item.get("title") or "").strip(),
                            summary=str(item.get("content") or "").strip()[:260],
                            source_name=urllib.parse.urlparse(str(item.get("url") or "")).netloc or "Tavily",
                            source_url=str(item.get("url") or ""),
                            published_date=str(item.get("published_date") or "")[:10],
                        )
                    )
            except Exception as exc:
                warnings.append("Tavily 검색 실패 ({}): {}".format(cat, exc))

        return WebResearchReport(
            enabled=True,
            backend_used="tavily",
            queries_executed=executed,
            findings=findings[:max_findings],
            synthesized_summary="Tavily 실시간 웹 검색을 통해 {} 분야 최신 정책·연구·시장 동향 {}건 수집".format(
                inp.tech_field, len(findings[:max_findings])
            ),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Backend 3: Zero-Key Open Web (Google News RSS + Crossref Academic API)
    # ------------------------------------------------------------------
    def _run_open_web(self, inp: RfpCoreInput, max_findings: int = 6) -> WebResearchReport:
        findings: List[ResearchFinding] = []
        warnings: List[str] = []
        executed: List[str] = []

        # Use the most specific part of tech_field (after '/' if present) + project title keywords
        field_parts = [p.strip() for p in re.split(r"[/,·]", inp.tech_field) if p.strip()]
        specific_kw = " ".join(field_parts[-2:]) if len(field_parts) >= 2 else (field_parts[0] if field_parts else inp.project_title[:20])
        title_clean = re.sub(r"\s*기획\s*$", "", inp.project_title).strip()
        short_title = " ".join(title_clean.split()[:5])

        rss_specs = [
            ("정책동향", "국내", "{} 정책 R&D".format(specific_kw)),
            ("시장동향", "국내", "{} 시장 전망".format(specific_kw)),
            ("연구동향", "국내", "{} 기술개발".format(short_title)),
        ]

        per_cat = max(1, (max_findings - 1) // 3)
        for cat, region, q in rss_specs:
            executed.append("[Google News RSS] " + q)
            rss_url = (
                "https://news.google.com/rss/search?q={}&hl=ko&gl=KR&ceid=KR:ko".format(
                    urllib.parse.quote(q)
                )
            )
            try:
                raw_xml = _http_get_bytes(rss_url, timeout=self.timeout_seconds)
                root = ET.fromstring(raw_xml)
                items = root.findall(".//item")
                added = 0
                for item in items:
                    if added >= per_cat:
                        break
                    title = _clean_html_tags(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    pub = _format_rss_date(item.findtext("pubDate") or "")
                    src_el = item.find("source")
                    src_name = (src_el.text or "").strip() if src_el is not None else "Google News"
                    # Remove trailing " - 매체명" from Google News title if redundant
                    if src_name and title.endswith(" - " + src_name):
                        title = title[: -(len(src_name) + 3)].strip()
                    if not title:
                        continue
                    findings.append(
                        ResearchFinding(
                            category=cat,
                            region=region,
                            title=title,
                            summary="{} ({}, {})".format(title, src_name, pub) if pub else title,
                            source_name=src_name,
                            source_url=link,
                            published_date=pub,
                        )
                    )
                    added += 1
            except Exception as exc:
                warnings.append("공개 뉴스 RSS 조회 실패({}): {}".format(cat, exc))

        # Academic international research trend via Crossref open API
        acad_q = "{} {}".format(specific_kw, inp.core_research_topics[0][:40] if inp.core_research_topics else "")
        executed.append("[Crossref Academic API] " + acad_q.strip())
        crossref_url = (
            "https://api.crossref.org/works?query={}&rows=2&sort=relevance&filter=from-pub-date:2023".format(
                urllib.parse.quote(acad_q.strip())
            )
        )
        try:
            raw_json = _http_get_bytes(crossref_url, timeout=self.timeout_seconds)
            data = json.loads(raw_json.decode("utf-8"))
            for work in (data.get("message", {}).get("items") or [])[:2]:
                titles = work.get("title") or []
                if not titles:
                    continue
                paper_title = _clean_html_tags(str(titles[0]))
                journal = (work.get("container-title") or ["Academic Publication"])[0]
                doi = str(work.get("DOI") or "")
                url = "https://doi.org/{}".format(doi) if doi else str(work.get("URL") or "")
                yr = ""
                issued = work.get("issued", {}).get("date-parts") or []
                if issued and issued[0]:
                    yr = str(issued[0][0])
                findings.append(
                    ResearchFinding(
                        category="연구동향",
                        region="국외",
                        title=paper_title,
                        summary="{} ({}, {})".format(paper_title, journal, yr) if yr else paper_title,
                        source_name=str(journal),
                        source_url=url,
                        published_date=yr,
                    )
                )
        except Exception as exc:
            warnings.append("Crossref 학술 검색 실패: {}".format(exc))

        summary = (
            "공개 실시간 웹 리서치(뉴스 RSS·Crossref 학술 DB)를 통해 {} 관련 최신 동향 {}건 수집"
            if findings
            else "실시간 웹 리서치에서 수집된 외부 근거가 없음(네트워크 상태 또는 검색어 확인 필요)"
        ).format(inp.tech_field, len(findings[:max_findings]))

        return WebResearchReport(
            enabled=True,
            backend_used="open_web",
            queries_executed=executed,
            findings=findings[:max_findings],
            synthesized_summary=summary,
            warnings=warnings,
        )
