"""National R&D domain knowledge: TRL definitions, law guidelines, and default templates."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .schemas import EvaluationCriterion, KpiItem, YearlyPlan


TRL_DESCRIPTIONS: Dict[int, Tuple[str, str]] = {
    1: ("기초이론/실험", "기초 원리 및 물리적·이론적 타당성 탐색"),
    2: ("실용목적 아이디어/특허", "기술 개념 및 응용 분야 정립"),
    3: ("실험실 규모 기본성능 검증", "핵심 요소기술의 개념 증명(PoC) 및 실험실 검증"),
    4: ("실험실 규모 핵심성능 평가", "연구실 환경에서 컴포넌트/시제품 성능 검증"),
    5: ("유사환경 시작품 제작/평가", "유사 운영환경에서 통합 시작품 성능 평가"),
    6: ("파일럿 규모 시작품 성능평가", "파일럿 규모 시제품 제작 및 공인시험/현장 검증"),
    7: ("실제환경 시제품 신뢰성 평가", "실운영 환경 적용·실증 및 신뢰성 확보"),
    8: ("시제품 인증 및 표준화", "최종 시스템 완성, 규격 인증 및 양산 준비"),
    9: ("사업화/양산", "실제 현장 운용 및 상용화·시장 확산"),
}


# 국가연구개발혁신법 시행령 기준 기관유형별 정부지원연구개발비 상한 및 기관부담연구개발비 안내
MATCHING_FUND_GUIDELINE = (
    "「국가연구개발혁신법 시행령」 제19조 기준 적용: "
    "대기업(정부지원 50% 이하, 기관부담 50% 이상 / 현금 15% 이상), "
    "중견기업(정부지원 70% 이하, 기관부담 30% 이상 / 현금 13% 이상), "
    "중소기업(정부지원 75% 이하, 기관부담 25% 이상 / 현금 10% 이상), "
    "대학·출연연 등 비영리기관은 정부지원 100% 가능(세부 기준은 해당 사업 공고문 우선 적용)."
)


VAGUE_EXPRESSIONS: List[str] = [
    "빠르게",
    "적절히",
    "충분히",
    "매우 우수",
    "최대한",
    "효율적으로",
    "안정적으로",
    "원활하게",
]


POLITE_ENDING_PATTERNS: List[str] = [
    "합니다.",
    "입니다.",
    "됩니다.",
    "하겠습니다.",
    "하세요.",
    "드립니다.",
]


def describe_trl(trl: int) -> str:
    name, detail = TRL_DESCRIPTIONS.get(trl, ("미정", "정의 없음"))
    return "TRL {} ({}: {})".format(trl, name, detail)


def infer_ministry_by_field(tech_field: str) -> str:
    lower = tech_field.lower()
    if any(k in lower for k in ["국토", "교통", "건설", "플랜트", "물류", "항공", "자율주행", "도로", "철도", "모듈러", "건축", "시설물", "인프라"]):
        return "국토교통부 / 국토교통과학기술진흥원(KAIA)"
    if any(k in lower for k in ["바이오", "의료", "헬스", "신약", "유전자", "항체", "임상"]):
        return "과학기술정보통신부·보건복지부 / 한국연구재단(NRF)·한국보건산업진흥원(KHIDI)"
    if any(k in lower for k in ["배터리", "이차전지", "로봇", "소재", "부품", "장비", "제조", "자동차", "모빌리티", "에너지"]):
        return "산업통상자원부 / 한국산업기술기획평가원(KEIT)"
    if any(k in lower for k in ["중소", "벤처", "창업", "소상공인"]):
        return "중소벤처기업부 / 중소기업기술정보진흥원(TIPA)"
    if any(k in lower for k in ["반도체", "ai", "인공지능", "sw", "소프트웨어", "통신", "6g", "사이버", "보안", "양자", "데이터"]):
        return "과학기술정보통신부 / 정보통신기획평가원(IITP)"
    return "과학기술정보통신부 / 전문기관(공고 시 확정)"


def infer_rfp_type(project_title: str, duration_months: int, total_budget_krw_million: int) -> str:
    """Detect whether the task is a 기획연구 RFP or 본사업(기술개발) RFP."""
    if "기획" in project_title:
        return "기획연구"
    if duration_months <= 12 and total_budget_krw_million <= 200:
        return "기획연구"
    return "기술개발"


def infer_portal_reference(ministry_or_agency: str) -> str:
    if "국토교통" in ministry_or_agency or "KAIA" in ministry_or_agency:
        return "‘국토교통 R&D포털(www.kaia.re.kr)’, ‘한국특허정보원(www.kipris.or.kr)’"
    return "‘국가과학기술지식정보서비스(NTIS, www.ntis.go.kr)’, ‘한국특허정보원(www.kipris.or.kr)’"


def infer_consortium_by_trl(trl_end: int) -> str:
    if trl_end <= 4:
        return (
            "대학·정부출연연구기관·전문생산기술연구소·기업 등 단독 또는 산·학·연 컨소시엄 구성 가능 "
            "(원천기술 확보 및 IP 창출 역량 중심)"
        )
    if trl_end <= 6:
        return (
            "산·학·연 컨소시엄 구성 권장(주관연구개발기관은 기술개발 역량을 보유한 기업·출연연·대학 중 선택, "
            "수요기업 참여 시 가점 또는 우대)"
        )
    return (
        "기업 주관 산·학·연 컨소시엄 필수(실증 및 사업화 주체로서 중소·중견기업 또는 대기업 참여, "
        "수요처/실증기관 연계 필수)"
    )


def build_yearly_plans(
    duration_months: int,
    total_budget_krw_million: int,
    trl_start: int,
    trl_end: int,
    stage_structure: str = None,
) -> Tuple[str, List[YearlyPlan]]:
    """Distribute total duration, budget, and TRL milestones into yearly plans."""
    total_years = max(1, (duration_months + 11) // 12)

    # Month allocation per year
    months_per_year: List[int] = []
    remaining = duration_months
    for _ in range(total_years):
        m = min(12, remaining)
        months_per_year.append(m)
        remaining -= m

    # Stage assignment
    if total_years <= 2:
        stage1_years = total_years
        computed_stage = stage_structure or "단일단계({}개월)".format(duration_months)
    else:
        stage1_years = max(2, total_years - (total_years // 2))
        if stage1_years >= total_years:
            stage1_years = total_years - 1
        s1_months = sum(months_per_year[:stage1_years])
        s2_months = sum(months_per_year[stage1_years:])
        computed_stage = stage_structure or "1단계({}개월, {}년) + 2단계({}개월, {}년)".format(
            s1_months, stage1_years, s2_months, total_years - stage1_years
        )

    # Budget allocation proportional to months, ensuring exact sum
    raw_budgets = [
        int(round(total_budget_krw_million * (m / float(duration_months))))
        for m in months_per_year
    ]
    diff = total_budget_krw_million - sum(raw_budgets)
    if raw_budgets:
        raw_budgets[-1] += diff

    plans: List[YearlyPlan] = []
    trl_span = trl_end - trl_start
    for idx, m in enumerate(months_per_year):
        year_num = idx + 1
        stage_label = "1단계" if year_num <= stage1_years else "2단계"
        if total_years == 1:
            yr_trl = trl_end
        else:
            progress = year_num / float(total_years)
            yr_trl = min(trl_end, max(trl_start, int(round(trl_start + trl_span * progress))))

        if year_num == 1:
            milestone = "핵심 아키텍처·요소기술 설계 및 기초 검증 (TRL {} 달성)".format(yr_trl)
        elif year_num < total_years:
            milestone = "핵심 모듈 통합 개발, 중간 시작품 제작 및 단계평가 대응 (TRL {} 달성)".format(yr_trl)
        else:
            milestone = "최종 시스템 통합, 공인시험/실증 검증 및 성과 확산 준비 (TRL {} 달성)".format(yr_trl)

        plans.append(
            YearlyPlan(
                year=year_num,
                stage=stage_label,
                months=m,
                budget_krw_million=raw_budgets[idx],
                trl_target=yr_trl,
                milestone=milestone,
            )
        )

    return computed_stage, plans


def build_evaluation_criteria(trl_end: int, evaluation_focus: str = None) -> List[EvaluationCriterion]:
    """Generate National R&D selection evaluation criteria summing strictly to 100 points."""
    if trl_end <= 4:
        # 원천·기초 R&D 중심
        criteria = [
            EvaluationCriterion(
                category="연구개발 과제의 창의성 및 도전성",
                sub_items="목표의 혁신성·도전성, 세계최고수준 대비 차별성, 원천기술 확보 가능성",
                weight=35,
            ),
            EvaluationCriterion(
                category="연구개발 계획의 우수성",
                sub_items="추진전략·연구방법론의 타당성, 단계별 마일스톤 및 정량적 지표의 구체성, 예산 편성 적정성",
                weight=30,
            ),
            EvaluationCriterion(
                category="연구개발 수행역량",
                sub_items="연구책임자 및 참여연구진의 전문성, 선행연구 실적, 컨소시엄 역할 분담의 합리성",
                weight=20,
            ),
            EvaluationCriterion(
                category="기대성과 및 활용방안",
                sub_items="핵심 특허·표준화·논문 등 성과 창출 가능성, 후속 연구 및 산업적 파급효과",
                weight=15,
            ),
        ]
    else:
        # 응용·개발·실증 R&D 중심
        criteria = [
            EvaluationCriterion(
                category="연구개발 계획의 우수성 및 기술적 차별성",
                sub_items="목표의 명확성·도전성, 핵심기술 확보 전략, 일정·예산 및 정량적 성능지표의 타당성",
                weight=35,
            ),
            EvaluationCriterion(
                category="연구개발 수행역량 및 추진체계",
                sub_items="주관·공동기관의 기술개발 실적, 산·학·연 연계 체계, 시험·실증 인프라 확보 여부",
                weight=25,
            ),
            EvaluationCriterion(
                category="사업화 및 현장 적용 가능성",
                sub_items="수요처 연계성, 공인시험·인증 확보 계획, 사업화·기술이전 전략의 구체성",
                weight=25,
            ),
            EvaluationCriterion(
                category="경제·사회적 파급효과",
                sub_items="수입대체·신시장 창출 효과, 고용 창출, 국가전략기술 경쟁력 기여도",
                weight=15,
            ),
        ]

    if evaluation_focus:
        criteria[0].sub_items = "{} [중점평가: {}]".format(criteria[0].sub_items, evaluation_focus)

    return criteria


def build_default_kpis(
    target_kpis: List[str],
    core_topics: List[str],
    trl_end: int,
) -> List[KpiItem]:
    """Create structured KPI items from user-provided draft KPIs or R&D defaults."""
    verification = (
        "공인시험인증기관 성적서 및 수요처 현장 실증 평가"
        if trl_end >= 6
        else "자체 시험평가서 및 전문가 입회 평가(외부 공인시험 권장)"
    )

    items: List[KpiItem] = []
    if target_kpis:
        for idx, raw in enumerate(target_kpis, start=1):
            items.append(
                KpiItem(
                    kpi_id="KPI-{:02d}".format(idx),
                    metric_name=raw,
                    unit="정량단위(세부기준 명시)",
                    world_best_level="선도기관/글로벌 최고수준 벤치마크 기준 제시",
                    stage1_target="최종 목표 대비 70% 이상 달성(중간 검증)",
                    final_target=raw,
                    verification_method=verification,
                )
            )
    else:
        for idx, topic in enumerate(core_topics[:4], start=1):
            short_topic = topic if len(topic) <= 32 else topic[:32] + "..."
            items.append(
                KpiItem(
                    kpi_id="KPI-{:02d}".format(idx),
                    metric_name="{} 핵심 성능 달성률".format(short_topic),
                    unit="% / 정량지표",
                    world_best_level="글로벌 선도 수준(100% 기준)",
                    stage1_target="핵심 모듈 프로토타입 80% 이상 달성",
                    final_target="목표 사양 100% 이상 달성(정량 수치 공고 시 확정)",
                    verification_method=verification,
                )
            )

    # Always add a system reliability / integration KPI if fewer than 3
    if len(items) < 3:
        items.append(
            KpiItem(
                kpi_id="KPI-{:02d}".format(len(items) + 1),
                metric_name="통합 시제품 안정성 및 재현성 검증",
                unit="시간 / 성공률(%)",
                world_best_level="연속 운용 안정성 99.5% 이상",
                stage1_target="실험실 환경 연속 시험 95% 이상",
                final_target="목표 TRL {} 환경 연속 운용 99.0% 이상".format(trl_end),
                verification_method=verification,
            )
        )

    return items
