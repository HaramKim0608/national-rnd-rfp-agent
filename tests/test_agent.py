"""Automated tests for the National R&D RFP AI Agent (official 7-section format & tone)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from rfp_agent.agent import NationalRndRfpAgent
from rfp_agent.exporter import render_html, render_markdown, save_all_outputs
from rfp_agent.schemas import RfpCoreInput


ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_validation_rejects_missing_and_invalid_fields() -> None:
    bad = RfpCoreInput(
        project_title="",
        program_name="",
        tech_field="AI",
        background_and_purpose="목적",
        core_research_topics=[],
        total_budget_krw_million=-100,
        duration_months=1,
        trl_start=7,
        trl_end=4,
        support_type="잘못된유형",
    )
    errors = bad.validate()
    assert len(errors) >= 6
    with pytest.raises(ValueError):
        NationalRndRfpAgent(provider="local").run(bad)


def test_official_planning_rfp_format_and_tone(tmp_path: Path) -> None:
    data = json.loads((EXAMPLES / "smart_road_planning.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(data)

    agent = NationalRndRfpAgent(provider="local")
    result = agent.run(core_input)

    assert result.rfp.rfp_type == "기획연구"
    assert result.review.quality_score == 100
    assert any("개조식·공문서 어투" in c for c in result.review.passed_checks)

    md = render_markdown(result)
    for heading in [
        "1. 연구기획 목표",
        "2. 연구기획 필요성 및 동향",
        "□ 필요성",
        "□ 정책동향",
        "□ 국내외 연구동향",
        "3. 연구기획 범위",
        "4. 연구기획 내용",
        "□ 주요 산출물",
        "□ 보고서 제출",
        "5. 연구기획 추진방법",
        "6. 연구개발기간 및 연구개발비",
        "7. 기 타",
    ]:
        assert heading in md

    # Official style assertions: no polite endings, official clauses present
    assert "합니다." not in md
    assert "입니다." not in md
    assert "본 공모과제의 보안등급은 “일반과제”임" in md
    assert "도모할 것" in md

    html_doc = render_html(result)
    assert "rfp-frame" in html_doc
    assert "rfp-num-box" in html_doc


def test_full_input_ai_semiconductor_local_mode(tmp_path: Path) -> None:
    data = json.loads((EXAMPLES / "ai_semiconductor.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(data)

    agent = NationalRndRfpAgent(provider="local")
    result = agent.run(core_input)

    assert result.mode_used == "local"
    assert result.rfp.rfp_type == "기술개발"
    assert sum(c.weight for c in result.rfp.evaluation_criteria) == 100
    assert sum(y.budget_krw_million for y in result.rfp.yearly_budget_plan) == 4500
    assert sum(y.months for y in result.rfp.yearly_budget_plan) == 36
    assert len(result.rfp.kpi_table) == 4
    assert result.review.quality_score == 100

    saved = save_all_outputs(result, tmp_path, stem="test_npu")
    assert Path(saved["markdown"]).is_file()
    assert Path(saved["html"]).is_file()
    assert Path(saved["json"]).is_file()

    md = render_markdown(result)
    assert "온디바이스 생성형 AI용 초저전력 NPU" in md
    assert "1. 연구개발 목표" in md
    assert "100점" in md


def test_minimal_input_auto_fills_defaults_and_questions() -> None:
    data = json.loads((EXAMPLES / "smart_bio_minimal.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(data)

    agent = NationalRndRfpAgent(provider="local")
    result = agent.run(core_input)

    assert result.normalized_input.support_type == "지정공모"
    assert "보건복지부" in (result.normalized_input.ministry_or_agency or "")
    assert result.normalized_input.security_grade == "일반과제"
    assert len(result.intake_analysis.clarifying_questions) >= 3
    assert len(result.rfp.kpi_table) >= 3
    assert sum(y.budget_krw_million for y in result.rfp.yearly_budget_plan) == 2400
    assert sum(c.weight for c in result.rfp.evaluation_criteria) == 100


def test_aggressive_trl_jump_triggers_risk_flag() -> None:
    risky = RfpCoreInput(
        project_title="초고속 TRL 점프 테스트 과제",
        program_name="테스트 국가 R&D 사업",
        tech_field="로봇 / 자율제조",
        background_and_purpose="짧은 기간 내 상용화 목표",
        core_research_topics=["자율제조 제어 알고리즘", "현장 로봇 통합"],
        total_budget_krw_million=1000,
        duration_months=18,
        trl_start=2,
        trl_end=7,
    )
    result = NationalRndRfpAgent(provider="local").run(risky)
    assert any("촉박" in flag for flag in result.intake_analysis.risk_flags)
    assert any("공인시험" in note or "실증" in note for note in result.rfp.special_notes)


def test_llm_pipeline_assembly_with_mocked_llm() -> None:
    data = json.loads((EXAMPLES / "smart_bio_minimal.json").read_text(encoding="utf-8"))
    core_input = RfpCoreInput.from_dict(data)

    fake_writer_json = {
        "final_objective": "AI 기반 자가면역질환 항체 후보물질 10종 이상 발굴 및 TRL 4 검증 구현",
        "goal_sub_items": ["(AI 설계) 항원-항체 결합력 예측 모델 개발"],
        "goal_notes": ["후보 항체 결합친화도(KD) 1.0 nM 이하 확보"],
        "necessity_blocks": [
            {
                "lead": "(항체 신약개발 기간 단축 필요) 기존 실험 중심 발굴의 고비용·장기간 한계 극복 필요",
                "sub_items": ["생성형 AI 기반 고속 발굴 체계 구축 시급"],
                "notes": ["글로벌 제약사 중심 AI 신약 플랫폼 확산 추세"],
                "conclusion": "AI 기반 항체 후보물질 고속 발굴 플랫폼 구축 추진 필요",
            }
        ],
        "kpi_table": [
            {
                "kpi_id": "KPI-01",
                "metric_name": "후보 항체 결합친화도(KD)",
                "unit": "nM",
                "world_best_level": "<= 1.0 nM",
                "stage1_target": "<= 5.0 nM",
                "final_target": "<= 1.0 nM",
                "verification_method": "SPR/BLI 공인 분석 성적서",
            }
        ],
        "etc_notes": [
            "본 공모과제의 보안등급은 “일반과제”임",
            "연구데이터관리계획(DMP) 수립 및 이행 필수",
        ],
    }

    fake_reviewer_json = {
        "reviewer_summary": "LLM 검토 완료 : 공식 개조식 어투 및 바이오 R&D 정량지표 정합성 우수함",
        "additional_issues": [
            {
                "severity": "INFO",
                "section": "KPI",
                "message": "면역원성 검증 기준 수치 추가 권장",
            }
        ],
        "refined_final_objective": "",
    }

    agent = NationalRndRfpAgent(provider="local")
    with patch.object(type(agent.llm), "is_llm_enabled", True), patch.object(
        agent.llm, "generate_json", side_effect=[fake_writer_json, fake_reviewer_json]
    ):
        result = agent.run(core_input)

    assert "LLM 검토 완료" in result.review.reviewer_summary
    assert result.rfp.kpi_table[0].metric_name == "후보 항체 결합친화도(KD)"
    assert any("면역원성" in i.message for i in result.review.issues)
