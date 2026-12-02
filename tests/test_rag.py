"""Tests for PDF/HWP/HWPX/DOCX parsing and Hybrid Korean RAG integration."""

from __future__ import annotations

import json
import struct
import zipfile
import zlib
from pathlib import Path

from unittest.mock import patch

from rfp_agent.agent import NationalRndRfpAgent
from rfp_agent.document_loader import (
    _parse_hwp_section_records,
    extract_text_from_file,
)
from rfp_agent.exporter import render_html, render_markdown
from rfp_agent.rag import NationalRndRagStore
from rfp_agent.researcher import WebResearchAgent
from rfp_agent.schemas import RfpCoreInput


ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
KB_ROOT = ROOT / "knowledge_base"
KB_RFPS = KB_ROOT / "rfps"


def _make_sample_docx(path: Path) -> None:
    """Create a minimal valid OOXML .docx with Korean paragraphs and a KPI table."""
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>1. 과제 개요</w:t></w:r></w:p>
    <w:p><w:r><w:t>차세대 전고체 이차전지 전해질 핵심소재 개발 과제제안요구서</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>평가항목</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>목표치</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>이온전도도</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>10 mS/cm 이상</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(str(path), "w") as zf:
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))


def _make_sample_hwpx(path: Path) -> None:
    """Create a minimal valid OWPML .hwpx with Korean National R&D text."""
    section_xml = """<?xml version="1.0" encoding="UTF-8"?>
<hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section"
        xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">
  <hp:p><hp:run><hp:t>1. 과제 개요</hp:t></hp:run></hp:p>
  <hp:p><hp:run><hp:t>자율제조 로봇 제어 및 스마트팩토리 디지털트윈 국가 R&amp;D RFP</hp:t></hp:run></hp:p>
  <hp:p><hp:run><hp:t>2. 특기사항</hp:t></hp:run></hp:p>
  <hp:p><hp:run><hp:t>산업통상자원부 KEIT 기준 공인시험성적서 제출 필수</hp:t></hp:run></hp:p>
</hs:sec>"""
    with zipfile.ZipFile(str(path), "w") as zf:
        zf.writestr("Contents/section0.xml", section_xml.encode("utf-8"))


def _make_sample_pdf(path: Path) -> None:
    """Create a minimal valid PDF with a FlateDecode stream containing UTF-16BE Korean text."""
    korean_hex = (b"\xfe\xff" + "국가 R&D 양자암호통신 핵심모듈 RFP".encode("utf-16be")).hex().upper()
    content = "BT /F1 12 Tf <{}> Tj (TRL 3 to 6 Quantum Security) Tj ET".format(korean_hex).encode("ascii")
    compressed = zlib.compress(content)
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\n"
        b"stream\n" + compressed + b"\nendstream\nendobj\n%%EOF\n"
    )
    path.write_bytes(pdf_bytes)


def test_docx_hwpx_pdf_extractors(tmp_path: Path) -> None:
    docx_p = tmp_path / "battery_rfp.docx"
    hwpx_p = tmp_path / "robot_rfp.hwpx"
    pdf_p = tmp_path / "quantum_rfp.pdf"

    _make_sample_docx(docx_p)
    _make_sample_hwpx(hwpx_p)
    _make_sample_pdf(pdf_p)

    doc_docx = extract_text_from_file(docx_p)
    assert doc_docx.file_type == "DOCX"
    assert "전고체 이차전지" in doc_docx.text
    assert "이온전도도 | 10 mS/cm 이상" in doc_docx.text

    doc_hwpx = extract_text_from_file(hwpx_p)
    assert doc_hwpx.file_type == "HWPX"
    assert "자율제조 로봇" in doc_hwpx.text
    assert "KEIT" in doc_hwpx.text

    doc_pdf = extract_text_from_file(pdf_p)
    assert doc_pdf.file_type == "PDF"
    assert "양자암호통신" in doc_pdf.text
    assert "Quantum Security" in doc_pdf.text


def test_hwp_binary_record_decoder_skips_controls() -> None:
    # Build synthetic HWPTAG_PARA_TEXT (tag_id=67) record with Korean text + inline control (code=9 TAB = 16 bytes) + newline
    part1 = "국가연구개발사업 ".encode("utf-16le")
    tab_ctrl = struct.pack("<H", 9) + b"\x00" * 14  # 8 uint16 inline control
    part2 = "초저전력 AI 반도체".encode("utf-16le")
    para_end = struct.pack("<H", 13)
    payload = part1 + tab_ctrl + part2 + para_end

    tag_id = 67
    level = 0
    size = len(payload)
    header = (size << 20) | (level << 10) | tag_id
    stream = struct.pack("<I", header) + payload

    extracted = _parse_hwp_section_records(stream)
    assert "국가연구개발사업" in extracted
    assert "초저전력 AI 반도체" in extracted


def test_rag_store_indexing_caching_and_ranking(tmp_path: Path) -> None:
    docs_dir = tmp_path / "rfps"
    docs_dir.mkdir()
    _make_sample_docx(docs_dir / "battery_rfp.docx")
    _make_sample_hwpx(docs_dir / "robot_rfp.hwpx")
    _make_sample_pdf(docs_dir / "quantum_rfp.pdf")

    cache = tmp_path / "index.json"
    store = NationalRndRagStore()
    stats1 = store.index_directory(docs_dir, index_cache_path=cache)
    assert stats1["total_files"] == 3
    assert stats1["newly_indexed"] == 3
    assert cache.is_file()

    # Incremental second run should index 0 new files
    store2 = NationalRndRagStore()
    stats2 = store2.index_directory(docs_dir, index_cache_path=cache)
    assert stats2["total_files"] == 3
    assert stats2["newly_indexed"] == 0

    # Domain ranking check
    hits_battery = store2.search("전고체 이차전지 이온전도도 전해질", top_k=2)
    assert hits_battery and hits_battery[0].source_file == "battery_rfp.docx"

    hits_robot = store2.search("자율제조 로봇 디지털트윈 KEIT", top_k=2)
    assert hits_robot and hits_robot[0].source_file == "robot_rfp.hwpx"

    hits_quantum = store2.search("양자암호통신 핵심모듈 Quantum", top_k=2)
    assert hits_quantum and hits_quantum[0].source_file == "quantum_rfp.pdf"


def test_agent_end_to_end_with_rag_knowledge_base() -> None:
    npu_data = json.loads((EXAMPLES / "ai_semiconductor.json").read_text(encoding="utf-8"))
    bio_data = json.loads((EXAMPLES / "smart_bio_minimal.json").read_text(encoding="utf-8"))

    agent = NationalRndRfpAgent(provider="local", rag_dir=KB_RFPS, rag_top_k=3)

    # 1) NPU input should retrieve the AI semiconductor precedent #1
    res_npu = agent.run(RfpCoreInput.from_dict(npu_data))
    assert len(res_npu.rag_references) >= 1
    assert "엣지AI_반도체" in res_npu.rag_references[0].source_file
    assert any("RAG 참조" in chk for chk in res_npu.review.passed_checks)
    md = render_markdown(res_npu)
    assert "참조한 내부 지식베이스 문헌 (RAG 검색 결과)" in md
    html = render_html(res_npu)
    assert "참조한 내부 지식베이스 문헌 (RAG)" in html

    # 2) Bio input should retrieve the Bio antibody precedent #1 and enrich IRB/생명윤리 note
    res_bio = agent.run(RfpCoreInput.from_dict(bio_data))
    assert len(res_bio.rag_references) >= 1
    assert "AI신약_항체발굴" in res_bio.rag_references[0].source_file
    assert any("IRB" in note or "생명윤리" in note for note in res_bio.rfp.special_notes)


def test_categorized_rag_and_web_research_integration() -> None:
    road_data = json.loads((EXAMPLES / "smart_road_planning.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(road_data)

    fake_rss = (
        '<?xml version="1.0" encoding="UTF-8"?><rss><channel>'
        "<item><title>국토부 스마트 도로관리 AI R&amp;D 확대 - 국토일보</title>"
        "<link>https://example.org/policy-news</link>"
        "<pubDate>Mon, 01 Dec 2026 09:00:00 GMT</pubDate>"
        "<source>국토일보</source></item>"
        "</channel></rss>"
    ).encode("utf-8")

    fake_crossref = json.dumps(
        {
            "message": {
                "items": [
                    {
                        "title": ["Closed LLM Framework for Smart Pavement Management"],
                        "container-title": ["Automation in Construction"],
                        "DOI": "10.1016/j.autcon.2026.00001",
                        "issued": {"date-parts": [[2026]]},
                    }
                ]
            }
        }
    ).encode("utf-8")

    def _fake_http_get(url: str, timeout: int = 12) -> bytes:
        if "crossref.org" in url:
            return fake_crossref
        return fake_rss

    with patch("rfp_agent.researcher._http_get_bytes", side_effect=_fake_http_get):
        agent = NationalRndRfpAgent(
            provider="local",
            rag_dir=KB_ROOT,
            rag_top_k=6,
            web_search_backend="open_web",
            web_search_max_findings=6,
        )
        result = agent.run(core_input)

    # Verify all 3 RAG categories (rfp, trend, policy) retrieved and reflected
    cats = {r.doc_category for r in result.rag_references}
    assert "policy" in cats
    assert "trend" in cats

    # Verify live web research findings captured and reflected into RFP + exports
    assert result.web_research.enabled is True
    assert result.web_research.backend_used == "open_web"
    assert len(result.web_research.findings) >= 2
    assert any("실시간 웹 리서치" in chk for chk in result.review.passed_checks)

    md = render_markdown(result)
    assert "내부 정책자료 반영" in md
    assert "실시간 웹 리서치 근거" in md
    assert "Automation in Construction" in md

    html_doc = render_html(result)
    assert "실시간 웹 리서치 근거 (Web Grounding: open_web)" in html_doc
    assert "https://doi.org/10.1016/j.autcon.2026.00001" in html_doc


def test_gemini_grounding_research_backend_mocked() -> None:
    road_data = json.loads((EXAMPLES / "smart_road_planning.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(road_data)

    fake_gemini_resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "synthesized_summary": "국내외 스마트 도로관리 AI 정책 및 시장 확대 중",
                                    "findings": [
                                        {
                                            "category": "정책동향",
                                            "region": "국내",
                                            "title": "제2차 국토교통과학기술 R&D 종합계획",
                                            "summary": "SOC 디지털화 및 AI 유지관리 기술개발 집중 지원",
                                            "source_name": "국토교통부",
                                            "source_url": "https://www.molit.go.kr",
                                            "published_date": "2026.01",
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        }
                    ]
                },
                "groundingMetadata": {
                    "webSearchQueries": ["스마트 도로관리 AI 정책동향"],
                    "groundingChunks": [
                        {"web": {"title": "국토교통부", "uri": "https://www.molit.go.kr"}}
                    ],
                },
            }
        ]
    }

    researcher = WebResearchAgent(backend="gemini_grounding")
    researcher.gemini_api_key = "fake-test-key"
    with patch("rfp_agent.researcher._http_post_json", return_value=fake_gemini_resp):
        rep = researcher.research(core_input)

    assert rep.backend_used == "gemini_grounding"
    assert len(rep.findings) == 1
    assert rep.findings[0].source_url == "https://www.molit.go.kr"

