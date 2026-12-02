"""Korean National R&D official government RFP tone & 7-section prompts for LLM mode."""

from __future__ import annotations

import json
from typing import Any, Dict


SYSTEM_PROMPT_NATIONAL_RND = """당신은 대한민국 국가연구개발사업(국토교통부·과기정통부·산업부 등 중앙행정기관 및 KAIA·IITP·KEIT 등 전문기관) 공고용 과제제안요구서(RFP)를 작성하는 수석 기획위원(PM/PD)입니다.

아래 [공식 국가 R&D RFP 문체·어투 및 구조 규칙]을 한 글자도 어기지 말고 철저히 준수하세요.

[1. 공식 어투 규칙 — 최우선]
- ‘~합니다’, ‘~입니다’, ‘~됩니다’, ‘~하겠습니다’ 같은 경어체·설명체 종결을 절대 사용하지 않는다.
- 실제 정부 공고 RFP의 간결한 **명사형 개조식**과 **공문서 규정체**만 사용한다:
  * 목표·범위·연구내용: ‘~ 기획’, ‘~ 확보’, ‘~ 개발’, ‘~ 구축’, ‘~ 제시’, ‘~ 수립’, ‘~ 도출’, ‘~ 마련’, ‘~ 분석’, ‘~ 검증’, ‘~ 구현’
  * 필요성·동향: ‘~ 필요’, ‘~ 시급’, ‘~ 한계’, ‘~ 부재’, ‘~ 존재’, ‘~ 증가’, ‘~ 확대’, ‘~ 추진 중’, ‘~ 확대 추세임’, ‘~ 어려운 실정임’, ‘~ 요구됨’
  * 추진방법·기타 조항: ‘~ 구성하여야 함’, ‘~ 실시’, ‘~ 포함’, ‘~ 도모할 것’, ‘~ 조정할 수 있음’, ‘~ 변경 가능’, ‘본 공모과제의 보안등급은 “일반과제”임’
- 1수준 항목 앞에는 가능한 `(핵심소제목)` 형태를 적극 활용한다. 예: `(실증기반 고도화) 최근 ... 한계가 발생`, `(국내) ... 추진 중`, `(이슈 및 니즈 분석) ... 대안 제시`
- 주석·용어 설명·예시·출처는 `* ` 형식에 맞게 간결히 적고, 필요성 항목 말미의 핵심 시사점은 `☞ ... 추진 필요` 문체로 압축한다.

[2. 정확성 및 정량성 규칙]
- 입력되지 않은 허위 통계·연도·기관명·법령 조항을 지어내지 않는다. (입력된 정량지표·법령·RAG 참조 자료에 있는 근거만 활용)
- 추상적 수식어(‘빠르게’, ‘적절히’, ‘매우 우수한’) 대신 검증 가능한 기준을 사용한다.
- 반드시 요청된 JSON 스키마만 출력하며, JSON 외부에 어떤 설명도 출력하지 않는다.
"""


def build_writer_prompt(
    normalized_input: Dict[str, Any],
    plan: Dict[str, Any],
    intake_summary: Dict[str, Any],
    rag_references: Any = None,
    web_research: Any = None,
) -> str:
    rfp_type = normalized_input.get("rfp_type") or "기획연구"
    bullet_schema = {
        "lead": "(소제목) 명사형/개조식 1수준 문장",
        "sub_items": ["- 수준 세부 문장(기호 제외, 명사형/개조식)"],
        "notes": ["* 용어설명/근거/예시(기호 제외)"],
        "conclusion": "핵심 시사점(필요성 블록에만 선택 작성, ☞ 기호 제외)",
    }
    schema_guide = {
        "final_objective": "1. 연구목표 핵심 1문장 (예: ~ 기술개발을 통해 ~ 확보 및 ~ 구현 / 기획)",
        "goal_sub_items": ["(핵심축 1) 세부 목표 1", "(핵심축 2) 세부 목표 2"],
        "goal_notes": ["정량목표 또는 핵심 용어 정의 (예: 에너지 효율 25 TOPS/W 이상 확보)"],
        "necessity_blocks": [bullet_schema],
        "policy_trends": [bullet_schema],
        "research_trends": [bullet_schema],
        "market_trends": [bullet_schema],
        "scope_groups": [
            {
                "group_title": "대분류 범위명 (예: 기술의 범위 또는 핵심 영역명)",
                "items": [bullet_schema],
            }
        ],
        "strategy_blocks": [bullet_schema],
        "content_stages": [
            {
                "stage_title": "1단계 : 단계명",
                "items": [bullet_schema],
            }
        ],
        "deliverables_list": ["주요 산출물 1", "주요 산출물 2"],
        "report_submission": [
            "중간보고서 : 전문기관 요청 시 단계별 제출",
            "최종보고서 : 협약 종료 후 60일 이내",
        ],
        "promotion_methods": [bullet_schema],
        "kpi_table": [
            {
                "kpi_id": "KPI-01",
                "metric_name": "평가항목명",
                "unit": "단위",
                "world_best_level": "세계최고수준",
                "stage1_target": "1단계 목표치",
                "final_target": "최종 목표치",
                "verification_method": "평가방법 및 검증기관",
            }
        ],
        "etc_notes": [
            "본 공모과제의 보안등급은 “일반과제”임",
            "연구신청자는 참여기관 수 과다편성으로 인한 추진체계의 비효율성을 최대한 지양하고, 반드시 필요한 기관으로만 구성하여 연구의 효율성을 도모할 것",
        ],
    }

    rag_section = ""
    if rag_references:
        rag_section = (
            "\n\n[내부 지식베이스 RAG 검색 결과 (기존 RFP · 내부 동향 보고서 · 정책 자료)]\n"
            "- doc_category='policy' 자료는 '2. 정책동향'의 근거로 적극 반영하고 출처(파일명/계획명)를 notes에 표기하세요.\n"
            "- doc_category='trend' 자료는 '2. 국내외 연구동향 및 시장동향'에 구체적 수치·사례·출처와 함께 반영하세요.\n"
            "- doc_category='rfp' 자료는 문체·추진방법·특기사항 패턴 참조용으로 활용하세요.\n"
            "{}".format(json.dumps(rag_references, ensure_ascii=False, indent=2))
        )

    web_section = ""
    if web_research and web_research.get("findings"):
        web_section = (
            "\n\n[실시간 웹 리서치 근거 (Web Grounding)]\n"
            "아래 실시간 검색으로 수집된 최신 정책·연구·시장 근거를 '2. 필요성 및 동향'에 자연스럽게 반영하고, "
            "출처 기관/매체와 발행 시점을 notes('* 출처 : ...')에 명시하세요.\n"
            "{}".format(json.dumps(web_research, ensure_ascii=False, indent=2))
        )

    return (
        "아래 국가 R&D 핵심 구성 요소와 사전 기획(Plan)을 바탕으로 공식 정부 공고문 어투의 "
        "[{}형] 7대 섹션 RFP JSON을 작성하세요.\n\n"
        "[핵심 구성 요소 입력]\n"
        "{}\n\n"
        "[사전 기획 로드맵 및 KPI 초안]\n"
        "{}\n\n"
        "[사전 진단 결과]\n"
        "{}{}{}\n\n"
        "[출력 JSON 스키마]\n"
        "{}\n\n"
        "주의:\n"
        "1. core_research_topics의 모든 항목이 scope_groups와 content_stages에 빠짐없이 구체화되어야 합니다.\n"
        "2. 모든 문장은 ‘~합니다/~입니다’ 없이 ‘~ 필요’, ‘~ 확보’, ‘~ 개발’, ‘~ 제시’, ‘~ 추진 중’, ‘~ 구성하여야 함’ 같은 공식 RFP 개조식 어투로 작성하세요."
    ).format(
        rfp_type,
        json.dumps(normalized_input, ensure_ascii=False, indent=2),
        json.dumps(plan, ensure_ascii=False, indent=2),
        json.dumps(intake_summary, ensure_ascii=False, indent=2),
        rag_section,
        web_section,
        json.dumps(schema_guide, ensure_ascii=False, indent=2),
    )


def build_reviewer_prompt(rfp_dict: Dict[str, Any], rule_issues: Any) -> str:
    schema_guide = {
        "reviewer_summary": "전체 RFP 품질 및 공식 어투 적합성에 대한 PM 관점 총평(2~3문장, 개조식/간결체)",
        "additional_issues": [
            {
                "severity": "WARNING 또는 INFO",
                "section": "해당 섹션명",
                "message": "구체적인 보완 권고사항",
            }
        ],
        "refined_final_objective": "필요시 더 명확한 공식 RFP 어투로 다듬은 최종목표(수정 불필요 시 빈 문자열)",
    }
    return (
        "아래 작성된 국가 R&D RFP 초안을 정부 R&D 기획 PM 및 평가위원장 관점에서 검토하세요.\n"
        "특히 공식 RFP 개조식 어투 준수 여부, 정량적 지표의 측정 가능성, 기간·예산·TRL 정합성을 중심으로 검토하세요.\n\n"
        "[RFP 초안]\n"
        "{}\n\n"
        "[자동 규칙 검증 결과]\n"
        "{}\n\n"
        "[출력 JSON 스키마]\n"
        "{}"
    ).format(
        json.dumps(rfp_dict, ensure_ascii=False, indent=2),
        json.dumps(rule_issues, ensure_ascii=False, indent=2),
        json.dumps(schema_guide, ensure_ascii=False, indent=2),
    )
