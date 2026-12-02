"""Exporters for National R&D RFPs in official Korean government 7-section boxed format."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Optional

from .rag import CATEGORY_LABELS
from .schemas import AgentExecutionResult, BulletNode


def _section_labels(rfp_type: str) -> dict:
    if rfp_type == "기획연구":
        return {
            "s1": "1. 연구기획 목표",
            "s2": "2. 연구기획 필요성 및 동향",
            "s3": "3. 연구기획 범위",
            "s4": "4. 연구기획 내용",
            "s5": "5. 연구기획 추진방법",
            "s6": "6. 연구개발기간 및 연구개발비",
            "s7": "7. 기 타",
        }
    return {
        "s1": "1. 연구개발 목표",
        "s2": "2. 연구개발 필요성 및 동향",
        "s3": "3. 연구개발 범위",
        "s4": "4. 연구개발 내용",
        "s5": "5. 연구개발 추진방법",
        "s6": "6. 연구개발기간 및 연구개발비",
        "s7": "7. 기 타",
    }


def _md_bullet_nodes(nodes: List[BulletNode]) -> List[str]:
    out: List[str] = []
    for node in nodes:
        out.append("○ {}".format(node.lead))
        for sub in node.sub_items:
            out.append("  - {}".format(sub))
        for note in node.notes:
            out.append("    * {}".format(note))
        if node.conclusion:
            out.append("  ☞ **{}**".format(node.conclusion))
        out.append("")
    return out


def render_markdown(result: AgentExecutionResult, include_agent_notes: bool = True) -> str:
    """Render the generated RFP into official Korean government 7-section Markdown."""
    rfp = result.rfp
    lbl = _section_labels(rfp.rfp_type)
    title = result.normalized_input.project_title
    title_display = title if "(RFP)" in title else "{}(RFP)".format(title)

    lines: List[str] = []
    lines.append("# [{}] {}".format(rfp.rfp_number, title_display))
    lines.append("")
    lines.append("> **사업명**: {} | **소관부처/전문기관**: {} | **지원유형**: {} | **문서코드**: `{}`".format(
        result.normalized_input.program_name,
        result.normalized_input.ministry_or_agency or "-",
        result.normalized_input.support_type or "-",
        rfp.rfp_code,
    ))
    lines.append("")

    # 1. 연구기획(개발) 목표
    lines.append("## {}".format(lbl["s1"]))
    lines.append("")
    lines.append("○ {}".format(rfp.final_objective))
    for sub in rfp.goal_sub_items:
        lines.append("  - {}".format(sub))
    for note in rfp.goal_notes:
        lines.append("  * {}".format(note))
    lines.append("")

    # 2. 연구기획(개발) 필요성 및 동향
    lines.append("## {}".format(lbl["s2"]))
    lines.append("")
    lines.append("### □ 필요성")
    lines.extend(_md_bullet_nodes(rfp.necessity_blocks))

    if rfp.policy_trends:
        lines.append("### □ 정책동향")
        lines.extend(_md_bullet_nodes(rfp.policy_trends))

    if rfp.research_trends:
        lines.append("### □ 국내외 연구동향")
        lines.extend(_md_bullet_nodes(rfp.research_trends))

    if rfp.market_trends:
        lines.append("### □ 시장동향")
        lines.extend(_md_bullet_nodes(rfp.market_trends))

    # 3. 연구기획(개발) 범위
    lines.append("## {}".format(lbl["s3"]))
    lines.append("")
    if rfp.scope_notice:
        lines.append("※ {}".format(rfp.scope_notice))
        lines.append("")
    for grp in rfp.scope_groups:
        lines.append("### □ {}".format(grp.group_title))
        lines.extend(_md_bullet_nodes(grp.items))
    if rfp.strategy_blocks:
        lines.append("### □ 사업 전략")
        lines.extend(_md_bullet_nodes(rfp.strategy_blocks))

    # 4. 연구기획(개발) 내용
    lines.append("## {}".format(lbl["s4"]))
    lines.append("")
    for stg in rfp.content_stages:
        lines.append("### □ {}".format(stg.stage_title))
        lines.extend(_md_bullet_nodes(stg.items))

    lines.append("### □ 주요 산출물")
    for d in rfp.deliverables_list:
        lines.append("○ {}".format(d))
    lines.append("")

    lines.append("### □ 보고서 제출")
    for rep in rfp.report_submission:
        lines.append("○ {}".format(rep))
    lines.append("")

    # 5. 연구기획(개발) 추진방법
    lines.append("## {}".format(lbl["s5"]))
    lines.append("")
    lines.extend(_md_bullet_nodes(rfp.promotion_methods))

    # 6. 연구개발기간 및 연구개발비
    lines.append("## {}".format(lbl["s6"]))
    lines.append("")
    lines.append("○ {}".format(rfp.period_text))
    lines.append("○ {}".format(rfp.budget_text))
    for note in rfp.period_budget_notes:
        lines.append("  ※ {}".format(note))
    lines.append("")

    # 본사업(기술개발형)일 경우 KPI 및 연차별 예산표/선정평가 기준 부기
    if rfp.rfp_type != "기획연구":
        lines.append("### □ 핵심 성능지표(KPI) 및 연차별 예산(안)")
        lines.append("")
        lines.append("| ID | 평가항목 | 단위 | 1단계 목표 | 최종 목표 | 검증방법 |")
        lines.append("| :--- | :--- | :---: | :--- | :--- | :--- |")
        for kpi in rfp.kpi_table:
            lines.append("| {} | {} | {} | {} | {} | {} |".format(
                kpi.kpi_id,
                kpi.metric_name.replace("|", "/"),
                kpi.unit.replace("|", "/"),
                kpi.stage1_target.replace("|", "/"),
                kpi.final_target.replace("|", "/"),
                kpi.verification_method.replace("|", "/"),
            ))
        lines.append("")
        lines.append("| 연차 | 단계 | 기간 | 정부지원연구개발비(백만원) | 목표 TRL | 주요 마일스톤 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
        for yp in rfp.yearly_budget_plan:
            lines.append("| {}년차 | {} | {}개월 | {:,} | TRL {} | {} |".format(
                yp.year, yp.stage, yp.months, yp.budget_krw_million, yp.trl_target, yp.milestone
            ))
        lines.append("")
        lines.append("### □ 선정평가 기준(안)")
        lines.append("")
        lines.append("| 평가항목 | 세부 검토내용 | 배점 |")
        lines.append("| :--- | :--- | :---: |")
        for ec in rfp.evaluation_criteria:
            lines.append("| **{}** | {} | {}점 |".format(ec.category, ec.sub_items, ec.weight))
        lines.append("| **합계** | | **{}점** |".format(sum(e.weight for e in rfp.evaluation_criteria)))
        lines.append("")

    # 7. 기 타
    lines.append("## {}".format(lbl["s7"]))
    lines.append("")
    for note in rfp.special_notes:
        lines.append("○ {}".format(note))
    lines.append("")

    # Optional: AI Agent Intake, RAG & Quality Audit Appendix
    if include_agent_notes:
        lines.append("---")
        lines.append("")
        lines.append("## [부록] AI 에이전트 사전 진단 및 자가검증 리포트")
        lines.append("")
        lines.append("- **자동 품질 점수**: **{} / 100점**".format(result.review.quality_score))
        lines.append("- **검토 총평**: {}".format(result.review.reviewer_summary))
        lines.append("")

        if result.intake_analysis.applied_defaults:
            lines.append("### 자동 보완된 선택 항목(국가 R&D 기본값)")
            for k, v in result.intake_analysis.applied_defaults.items():
                lines.append("- **{}**: {}".format(k, v))
            lines.append("")

        if result.intake_analysis.clarifying_questions:
            lines.append("### 기획 담당자 추가 확인 권장 질문")
            for q in result.intake_analysis.clarifying_questions:
                lines.append("- **[우선순위: {}]** {} *(현재 적용 기본값: {})*".format(
                    q.priority, q.question, q.default_applied
                ))
            lines.append("")

        if result.intake_analysis.risk_flags:
            lines.append("### 사전 리스크 진단")
            for flag in result.intake_analysis.risk_flags:
                lines.append("- ⚠️ {}".format(flag))
            lines.append("")

        if result.web_research.enabled and result.web_research.findings:
            lines.append("### 실시간 웹 리서치 근거 (Web Grounding: `{}`)".format(result.web_research.backend_used))
            lines.append("")
            lines.append("| 구분 | 지역 | 제목 / 요약 | 출처 | 발행일 |")
            lines.append("| :---: | :---: | :--- | :--- | :---: |")
            for f in result.web_research.findings:
                src_cell = "[{}]({})".format(f.source_name, f.source_url) if f.source_url else f.source_name
                lines.append("| {} | {} | {} | {} | {} |".format(
                    f.category,
                    f.region,
                    (f.summary or f.title).replace("|", "/"),
                    src_cell.replace("|", "/"),
                    f.published_date or "-",
                ))
            lines.append("")

        if result.rag_references:
            lines.append("### 참조한 내부 지식베이스 문헌 (RAG 검색 결과)")
            lines.append("")
            lines.append("| 순위 | 분류 | 출처 파일 | 형식 | 섹션 | 유사도 | 매칭 키워드 |")
            lines.append("| :---: | :---: | :--- | :---: | :--- | :---: | :--- |")
            for idx, ref in enumerate(result.rag_references, start=1):
                lines.append(
                    "| {} | {} | {} | {} | {} | {:.3f} | {} |".format(
                        idx,
                        CATEGORY_LABELS.get(ref.doc_category, ref.doc_category),
                        ref.source_file.replace("|", "/"),
                        ref.file_type,
                        ref.section_title.replace("|", "/"),
                        ref.score,
                        ", ".join(ref.matched_terms[:5]),
                    )
                )
            lines.append("")
            for idx, ref in enumerate(result.rag_references, start=1):
                lines.append(
                    "> **[참조 {} / {}] {} — {}**: {}".format(
                        idx,
                        CATEGORY_LABELS.get(ref.doc_category, ref.doc_category),
                        ref.source_file,
                        ref.section_title,
                        ref.excerpt.replace("\n", " "),
                    )
                )
            lines.append("")

        lines.append("### 자가검증 통과 항목")
        for pc in result.review.passed_checks:
            lines.append("- ✅ {}".format(pc))
        lines.append("")

        if result.review.issues:
            lines.append("### 검토 의견 및 보완 권고")
            for iss in result.review.issues:
                tag = "[자동보정 완료] " if iss.auto_fixed else ""
                lines.append("- **[{} / {}]** {}{}".format(iss.severity, iss.section, tag, iss.message))
            lines.append("")

    return "\n".join(lines)


def _html_bullet_nodes(nodes: List[BulletNode]) -> str:
    esc = html.escape
    parts: List[str] = []
    for node in nodes:
        parts.append("<div class='item-l1'><span class='glyph'>○</span><div class='txt'>{}</div></div>".format(
            esc(node.lead)
        ))
        for sub in node.sub_items:
            parts.append("<div class='item-l2'><span class='glyph'>-</span><div class='txt'>{}</div></div>".format(
                esc(sub)
            ))
        for note in node.notes:
            parts.append("<div class='item-note'><span class='glyph'>*</span><div class='txt'>{}</div></div>".format(
                esc(note)
            ))
        if node.conclusion:
            parts.append("<div class='item-concl'><span class='glyph'>☞</span><div class='txt'><strong>{}</strong></div></div>".format(
                esc(node.conclusion)
            ))
    return "\n".join(parts)


def render_html(result: AgentExecutionResult, include_agent_notes: bool = True) -> str:
    """Render an authentic Korean government boxed RFP HTML document (A4 print-ready)."""
    rfp = result.rfp
    lbl = _section_labels(rfp.rfp_type)
    esc = html.escape

    title = result.normalized_input.project_title
    title_display = title if "(RFP)" in title else "{}(RFP)".format(title)

    # Section 1
    s1_subs = "\n".join(
        "<div class='item-l2'><span class='glyph'>-</span><div class='txt'>{}</div></div>".format(esc(s))
        for s in rfp.goal_sub_items
    )
    s1_notes = "\n".join(
        "<div class='item-note'><span class='glyph'>*</span><div class='txt'>{}</div></div>".format(esc(n))
        for n in rfp.goal_notes
    )

    # Section 2
    s2_parts = ["<div class='subhead'>□ 필요성</div>", _html_bullet_nodes(rfp.necessity_blocks)]
    if rfp.policy_trends:
        s2_parts.extend(["<div class='subhead'>□ 정책동향</div>", _html_bullet_nodes(rfp.policy_trends)])
    if rfp.research_trends:
        s2_parts.extend(["<div class='subhead'>□ 국내외 연구동향</div>", _html_bullet_nodes(rfp.research_trends)])
    if rfp.market_trends:
        s2_parts.extend(["<div class='subhead'>□ 시장동향</div>", _html_bullet_nodes(rfp.market_trends)])

    # Section 3
    s3_parts = []
    if rfp.scope_notice:
        s3_parts.append("<div class='notice'>※ {}</div>".format(esc(rfp.scope_notice)))
    for grp in rfp.scope_groups:
        s3_parts.append("<div class='subhead'>□ {}</div>".format(esc(grp.group_title)))
        s3_parts.append(_html_bullet_nodes(grp.items))
    if rfp.strategy_blocks:
        s3_parts.append("<div class='subhead'>□ 사업 전략</div>")
        s3_parts.append(_html_bullet_nodes(rfp.strategy_blocks))

    # Section 4
    s4_parts = []
    for stg in rfp.content_stages:
        s4_parts.append("<div class='subhead'>□ {}</div>".format(esc(stg.stage_title)))
        s4_parts.append(_html_bullet_nodes(stg.items))

    deliv_html = "\n".join(
        "<div class='item-l1'><span class='glyph'>○</span><div class='txt'>{}</div></div>".format(esc(d))
        for d in rfp.deliverables_list
    )
    report_html = "\n".join(
        "<div class='item-l1'><span class='glyph'>○</span><div class='txt'>{}</div></div>".format(esc(r))
        for r in rfp.report_submission
    )

    # Section 5
    s5_html = _html_bullet_nodes(rfp.promotion_methods)

    # Section 6
    s6_notes = "\n".join(
        "<div class='item-note'><span class='glyph'>※</span><div class='txt'>{}</div></div>".format(esc(n))
        for n in rfp.period_budget_notes
    )

    extra_tables_html = ""
    if rfp.rfp_type != "기획연구":
        kpi_rows = "\n".join(
            "<tr><td>{}</td><td>{}</td><td class='ctr'>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                esc(k.kpi_id), esc(k.metric_name), esc(k.unit),
                esc(k.stage1_target), esc(k.final_target), esc(k.verification_method)
            )
            for k in rfp.kpi_table
        )
        yearly_rows = "\n".join(
            "<tr><td class='ctr'>{}년차</td><td class='ctr'>{}</td><td class='ctr'>{}개월</td><td class='num'>{:,}</td><td class='ctr'>TRL {}</td><td>{}</td></tr>".format(
                y.year, esc(y.stage), y.months, y.budget_krw_million, y.trl_target, esc(y.milestone)
            )
            for y in rfp.yearly_budget_plan
        )
        eval_rows = "\n".join(
            "<tr><td><strong>{}</strong></td><td>{}</td><td class='ctr'>{}점</td></tr>".format(
                esc(e.category), esc(e.sub_items), e.weight
            )
            for e in rfp.evaluation_criteria
        )
        extra_tables_html = """
        <div class="subhead" style="margin-top:16px;">□ 핵심 성능지표(KPI) 및 연차별 예산(안)</div>
        <table class="official-tbl">
          <thead><tr><th>ID</th><th>평가항목</th><th>단위</th><th>1단계 목표</th><th>최종 목표</th><th>검증방법</th></tr></thead>
          <tbody>{kpis}</tbody>
        </table>
        <table class="official-tbl">
          <thead><tr><th>연차</th><th>단계</th><th>기간</th><th>정부지원비(백만원)</th><th>목표 TRL</th><th>주요 마일스톤</th></tr></thead>
          <tbody>{yearly}</tbody>
        </table>
        <div class="subhead">□ 선정평가 기준(안)</div>
        <table class="official-tbl">
          <thead><tr><th>평가항목</th><th>세부 검토내용</th><th>배점</th></tr></thead>
          <tbody>{evals}</tbody>
        </table>
        """.format(kpis=kpi_rows, yearly=yearly_rows, evals=eval_rows)

    # Section 7
    s7_html = "\n".join(
        "<div class='item-l1'><span class='glyph'>○</span><div class='txt'>{}</div></div>".format(esc(n))
        for n in rfp.special_notes
    )

    # Appendix
    appendix_html = ""
    if include_agent_notes:
        q_html = "".join(
            "<li><strong>[{}]</strong> {} <em>(기본값: {})</em></li>".format(
                esc(q.priority), esc(q.question), esc(q.default_applied)
            )
            for q in result.intake_analysis.clarifying_questions
        )
        p_html = "".join("<li>✅ {}</li>".format(esc(p)) for p in result.review.passed_checks)
        i_html = "".join(
            "<li><strong>[{} / {}]</strong> {}</li>".format(
                esc(i.severity), esc(i.section), esc(i.message)
            )
            for i in result.review.issues
        )
        web_html = ""
        if result.web_research.enabled and result.web_research.findings:
            web_rows = "".join(
                "<tr><td class='ctr'>{} ({})</td><td>{}</td><td>{}</td><td class='ctr'>{}</td></tr>".format(
                    esc(f.category),
                    esc(f.region),
                    esc(f.summary or f.title),
                    ("<a href='{}' target='_blank' rel='noopener'>{}</a>".format(esc(f.source_url), esc(f.source_name)) if f.source_url else esc(f.source_name)),
                    esc(f.published_date or "-"),
                )
                for f in result.web_research.findings
            )
            web_html = (
                "<h3>실시간 웹 리서치 근거 (Web Grounding: {})</h3>"
                "<table class='official-tbl'><thead><tr><th>구분</th><th>핵심 동향 근거</th><th>출처</th><th>발행일</th></tr></thead>"
                "<tbody>{}</tbody></table>"
            ).format(esc(result.web_research.backend_used), web_rows)

        rag_html = ""
        if result.rag_references:
            rag_rows = "".join(
                "<tr><td class='ctr'>{}</td><td>{} ({})</td><td>{}</td><td class='ctr'>{:.3f}</td><td>{}</td></tr>".format(
                    esc(CATEGORY_LABELS.get(r.doc_category, r.doc_category)),
                    esc(r.source_file),
                    esc(r.file_type),
                    esc(r.section_title),
                    r.score,
                    esc(r.excerpt),
                )
                for r in result.rag_references
            )
            rag_html = (
                "<h3>참조한 내부 지식베이스 문헌 (RAG)</h3>"
                "<table class='official-tbl'><thead><tr><th>분류</th><th>출처 파일</th><th>섹션</th><th>유사도</th><th>참조 발췌</th></tr></thead>"
                "<tbody>{}</tbody></table>"
            ).format(rag_rows)
        appendix_html = """
        <section class="appendix">
            <h2>[부록] AI 에이전트 사전 진단 및 자가검증 리포트</h2>
            <p><strong>자동 품질 점수:</strong> {score} / 100점 | <strong>실행 모드:</strong> {mode} ({model})</p>
            <p><strong>검토 총평:</strong> {summary}</p>
            {web_block}
            {rag_block}
            {q_block}
            <h3>자가검증 통과 항목</h3>
            <ul>{passed}</ul>
            {i_block}
        </section>
        """.format(
            score=result.review.quality_score,
            mode=esc(result.mode_used),
            model=esc(result.model_name),
            summary=esc(result.review.reviewer_summary),
            web_block=web_html,
            rag_block=rag_html,
            q_block=("<h3>추가 확인 권장 질문</h3><ul>{}</ul>".format(q_html) if q_html else ""),
            passed=p_html,
            i_block=("<h3>검토 의견</h3><ul>{}</ul>".format(i_html) if i_html else ""),
        )

    return """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{
    font-family: 'Malgun Gothic', '맑은 고딕', 'Apple SD Gothic Neo', sans-serif;
    color: #111111;
    background: #ffffff;
    max-width: 820px;
    margin: 24px auto;
    padding: 0 20px 36px 20px;
    line-height: 1.65;
    font-size: 13.5px;
  }}
  .top-header {{
    display: flex;
    gap: 12px;
    margin-bottom: 14px;
    align-items: stretch;
  }}
  .rfp-num-box {{
    width: 64px;
    flex-shrink: 0;
    border: 1.5px solid #111;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 17px;
    font-weight: 700;
  }}
  .rfp-title-box {{
    flex: 1;
    border: 1.5px solid #111;
    padding: 10px 16px;
    font-size: 17.5px;
    font-weight: 700;
    line-height: 1.4;
  }}
  .rfp-meta-bar {{
    font-size: 11.5px;
    color: #475569;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .rfp-frame {{
    border: 1.5px solid #111;
    background: #fff;
  }}
  .sec-block {{
    border-top: 1px solid #111;
  }}
  .sec-block:first-child {{
    border-top: none;
  }}
  .sec-tab-row {{
    border-bottom: 1px solid #111;
    display: flex;
  }}
  .sec-tab {{
    display: inline-block;
    min-width: 225px;
    padding: 6px 14px;
    font-size: 14px;
    font-weight: 700;
    border-right: 1px solid #111;
    background: #f8fafc;
  }}
  .sec-body {{
    padding: 14px 20px 16px 20px;
  }}
  .sub-divider {{
    border-top: 1px solid #111;
    padding: 12px 20px 14px 20px;
  }}
  .subhead {{
    font-size: 14px;
    font-weight: 700;
    margin: 12px 0 8px 0;
  }}
  .subhead:first-child {{
    margin-top: 0;
  }}
  .notice {{
    font-size: 12.5px;
    font-weight: 600;
    margin-bottom: 10px;
    padding-left: 8px;
  }}
  .item-l1, .item-l2, .item-note, .item-concl {{
    display: flex;
    align-items: flex-start;
    gap: 7px;
    margin-bottom: 6px;
  }}
  .item-l1 {{ margin-left: 10px; }}
  .item-l2 {{ margin-left: 26px; }}
  .item-note {{ margin-left: 34px; font-size: 12.5px; color: #334155; }}
  .item-concl {{ margin-left: 24px; margin-top: 4px; margin-bottom: 10px; }}
  .glyph {{ flex-shrink: 0; font-weight: 600; }}
  .txt {{ flex: 1; word-break: keep-all; }}
  table.official-tbl {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 14px 0;
    font-size: 12.5px;
  }}
  table.official-tbl th, table.official-tbl td {{
    border: 1px solid #334155;
    padding: 6px 8px;
    vertical-align: top;
  }}
  table.official-tbl th {{
    background: #f1f5f9;
    font-weight: 700;
    text-align: center;
  }}
  td.ctr {{ text-align: center; white-space: nowrap; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  .appendix {{
    margin-top: 28px;
    border: 1px dashed #64748b;
    background: #f8fafc;
    padding: 14px 18px;
    font-size: 12.5px;
  }}
  .appendix h2 {{ font-size: 15px; margin-top: 0; }}
  .appendix h3 {{ font-size: 13.5px; margin: 12px 0 6px 0; }}
  @media print {{
    body {{ margin: 0; max-width: 100%; padding: 8mm; }}
    .appendix {{ page-break-before: always; }}
  }}
</style>
</head>
<body>
  <div class="rfp-meta-bar">
    <span>사업명: {program} | 소관부처/전문기관: {ministry}</span>
    <span>유형: {rfp_type}형 ({support}) | 코드: {code}</span>
  </div>

  <div class="top-header">
    <div class="rfp-num-box">{num}</div>
    <div class="rfp-title-box">{title}</div>
  </div>

  <div class="rfp-frame">
    <!-- 1. 목표 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s1}</div></div>
      <div class="sec-body">
        <div class="item-l1"><span class="glyph">○</span><div class="txt">{final_obj}</div></div>
        {s1_subs}
        {s1_notes}
      </div>
    </div>

    <!-- 2. 필요성 및 동향 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s2}</div></div>
      <div class="sec-body">
        {s2_html}
      </div>
    </div>

    <!-- 3. 범위 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s3}</div></div>
      <div class="sec-body">
        {s3_html}
      </div>
    </div>

    <!-- 4. 내용 + 주요 산출물 + 보고서 제출 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s4}</div></div>
      <div class="sec-body">
        {s4_html}
      </div>
      <div class="sub-divider">
        <div class="subhead">□ 주요 산출물</div>
        {deliv_html}
      </div>
      <div class="sub-divider">
        <div class="subhead">□ 보고서 제출</div>
        {report_html}
      </div>
    </div>

    <!-- 5. 추진방법 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s5}</div></div>
      <div class="sec-body">
        {s5_html}
      </div>
    </div>

    <!-- 6. 연구개발기간 및 연구개발비 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s6}</div></div>
      <div class="sec-body">
        <div class="item-l1"><span class="glyph">○</span><div class="txt">{period}</div></div>
        <div class="item-l1"><span class="glyph">○</span><div class="txt">{budget}</div></div>
        {s6_notes}
        {extra_tables}
      </div>
    </div>

    <!-- 7. 기 타 -->
    <div class="sec-block">
      <div class="sec-tab-row"><div class="sec-tab">{lbl_s7}</div></div>
      <div class="sec-body">
        {s7_html}
      </div>
    </div>
  </div>

  {appendix}
</body>
</html>""".format(
        title=esc(title_display),
        num=esc(rfp.rfp_number),
        program=esc(result.normalized_input.program_name),
        ministry=esc(result.normalized_input.ministry_or_agency or "-"),
        rfp_type=esc(rfp.rfp_type),
        support=esc(result.normalized_input.support_type or "-"),
        code=esc(rfp.rfp_code),
        lbl_s1=esc(lbl["s1"]),
        lbl_s2=esc(lbl["s2"]),
        lbl_s3=esc(lbl["s3"]),
        lbl_s4=esc(lbl["s4"]),
        lbl_s5=esc(lbl["s5"]),
        lbl_s6=esc(lbl["s6"]),
        lbl_s7=esc(lbl["s7"]),
        final_obj=esc(rfp.final_objective),
        s1_subs=s1_subs,
        s1_notes=s1_notes,
        s2_html="\n".join(s2_parts),
        s3_html="\n".join(s3_parts),
        s4_html="\n".join(s4_parts),
        deliv_html=deliv_html,
        report_html=report_html,
        s5_html=s5_html,
        period=esc(rfp.period_text),
        budget=esc(rfp.budget_text),
        s6_notes=s6_notes,
        extra_tables=extra_tables_html,
        s7_html=s7_html,
        appendix=appendix_html,
    )


def export_docx_if_available(result: AgentExecutionResult, output_path: Path) -> Optional[Path]:
    """Export to Word (.docx) if python-docx is installed; otherwise return None."""
    try:
        import docx  # type: ignore
    except ImportError:
        return None

    rfp = result.rfp
    lbl = _section_labels(rfp.rfp_type)
    doc = docx.Document()
    doc.add_heading("[{}] {}(RFP)".format(rfp.rfp_number, result.normalized_input.project_title), level=0)

    doc.add_heading(lbl["s1"], level=1)
    doc.add_paragraph("○ " + rfp.final_objective)
    for s in rfp.goal_sub_items:
        doc.add_paragraph("  - " + s)

    doc.add_heading(lbl["s2"], level=1)
    doc.add_paragraph("□ 필요성")
    for b in rfp.necessity_blocks:
        doc.add_paragraph("○ " + b.lead)
        for s in b.sub_items:
            doc.add_paragraph("  - " + s)

    doc.add_heading(lbl["s3"], level=1)
    for grp in rfp.scope_groups:
        doc.add_paragraph("□ " + grp.group_title)
        for it in grp.items:
            doc.add_paragraph("○ " + it.lead)

    doc.add_heading(lbl["s4"], level=1)
    for stg in rfp.content_stages:
        doc.add_paragraph("□ " + stg.stage_title)
        for it in stg.items:
            doc.add_paragraph("○ " + it.lead)

    doc.add_heading(lbl["s5"], level=1)
    for pm in rfp.promotion_methods:
        doc.add_paragraph("○ " + pm.lead)

    doc.add_heading(lbl["s6"], level=1)
    doc.add_paragraph("○ " + rfp.period_text)
    doc.add_paragraph("○ " + rfp.budget_text)

    doc.add_heading(lbl["s7"], level=1)
    for note in rfp.special_notes:
        doc.add_paragraph("○ " + note)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def save_all_outputs(
    result: AgentExecutionResult,
    output_dir: Path,
    stem: str = "rfp_output",
) -> dict:
    """Save Markdown, HTML, JSON, and optional DOCX files to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "{}.md".format(stem)
    html_path = output_dir / "{}.html".format(stem)
    json_path = output_dir / "{}.json".format(stem)

    md_path.write_text(render_markdown(result), encoding="utf-8")
    html_path.write_text(render_html(result), encoding="utf-8")
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    saved = {
        "markdown": str(md_path),
        "html": str(html_path),
        "json": str(json_path),
    }
    docx_path = export_docx_if_available(result, output_dir / "{}.docx".format(stem))
    if docx_path is not None:
        saved["docx"] = str(docx_path)

    return saved
