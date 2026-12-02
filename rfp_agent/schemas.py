"""Data schemas for National R&D RFP core components and official 7-section RFP outputs."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


VALID_SUPPORT_TYPES = ("지정공모", "품목지정", "자유공모")
VALID_SECURITY_GRADES = ("일반과제", "보안과제")
VALID_RFP_TYPES = ("기획연구", "기술개발")


@dataclass
class RfpCoreInput:
    """Core input components for generating a National R&D RFP."""

    # === 필수 항목 (Required) ===
    project_title: str
    program_name: str
    tech_field: str
    background_and_purpose: str
    core_research_topics: List[str]
    total_budget_krw_million: int
    duration_months: int
    trl_start: int
    trl_end: int

    # === 선택 항목 (Optional) ===
    rfp_type: Optional[str] = None  # "기획연구" | "기술개발" (미지정 시 과제명/기간/예산 기반 자동 판별)
    rfp_number: Optional[str] = None  # 공고 연번 (예: "1")
    support_type: Optional[str] = None
    ministry_or_agency: Optional[str] = None
    target_kpis: List[str] = field(default_factory=list)
    stage_structure: Optional[str] = None
    consortium_requirement: Optional[str] = None
    security_grade: Optional[str] = None
    tech_stack_or_constraints: Optional[str] = None
    special_conditions: List[str] = field(default_factory=list)
    evaluation_focus: Optional[str] = None

    def validate(self) -> List[str]:
        """Validate required fields and logical constraints. Returns list of errors."""
        errors: List[str] = []

        if not self.project_title or not self.project_title.strip():
            errors.append("필수 항목 '과제명(project_title)'이 비어 있습니다.")
        if not self.program_name or not self.program_name.strip():
            errors.append("필수 항목 '사업명(program_name)'이 비어 있습니다.")
        if not self.tech_field or not self.tech_field.strip():
            errors.append("필수 항목 '기술분야(tech_field)'가 비어 있습니다.")
        if not self.background_and_purpose or not self.background_and_purpose.strip():
            errors.append("필수 항목 '연구개발 배경 및 목적(background_and_purpose)'이 비어 있습니다.")

        cleaned_topics = [t.strip() for t in self.core_research_topics if t and t.strip()]
        if not cleaned_topics:
            errors.append("필수 항목 '핵심 연구개발 내용(core_research_topics)'은 최소 1개 이상 입력해야 합니다.")

        if not isinstance(self.total_budget_krw_million, int) or self.total_budget_krw_million <= 0:
            errors.append("필수 항목 '총 정부지원연구개발비(total_budget_krw_million)'는 1 이상의 정수(백만원)여야 합니다.")

        if not isinstance(self.duration_months, int) or self.duration_months < 3 or self.duration_months > 120:
            errors.append("필수 항목 '총 연구개발기간(duration_months)'은 3~120개월 사이여야 합니다.")

        if not (1 <= self.trl_start <= 9):
            errors.append("필수 항목 '시작 TRL(trl_start)'은 1~9 사이 정수여야 합니다.")
        if not (1 <= self.trl_end <= 9):
            errors.append("필수 항목 '목표 TRL(trl_end)'은 1~9 사이 정수여야 합니다.")
        if 1 <= self.trl_start <= 9 and 1 <= self.trl_end <= 9 and self.trl_start > self.trl_end:
            errors.append("시작 TRL(trl_start)은 목표 TRL(trl_end)보다 클 수 없습니다.")

        if self.rfp_type and self.rfp_type not in VALID_RFP_TYPES:
            errors.append(
                "선택 항목 'RFP 유형(rfp_type)'은 {} 중 하나여야 합니다.".format(
                    ", ".join(VALID_RFP_TYPES)
                )
            )
        if self.support_type and self.support_type not in VALID_SUPPORT_TYPES:
            errors.append(
                "선택 항목 '지원유형(support_type)'은 {} 중 하나여야 합니다.".format(
                    ", ".join(VALID_SUPPORT_TYPES)
                )
            )
        if self.security_grade and self.security_grade not in VALID_SECURITY_GRADES:
            errors.append(
                "선택 항목 '보안등급(security_grade)'은 {} 중 하나여야 합니다.".format(
                    ", ".join(VALID_SECURITY_GRADES)
                )
            )

        return errors

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RfpCoreInput":
        """Create an RfpCoreInput from a dictionary with type normalization."""
        def _as_list(val: Any) -> List[str]:
            if val is None:
                return []
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str):
                return [line.strip(" -•\t") for line in val.splitlines() if line.strip(" -•\t")]
            return [str(val).strip()]

        def _as_opt_str(val: Any) -> Optional[str]:
            if val is None:
                return None
            s = str(val).strip()
            return s if s else None

        return cls(
            project_title=str(data.get("project_title", "")).strip(),
            program_name=str(data.get("program_name", "")).strip(),
            tech_field=str(data.get("tech_field", "")).strip(),
            background_and_purpose=str(data.get("background_and_purpose", "")).strip(),
            core_research_topics=_as_list(data.get("core_research_topics")),
            total_budget_krw_million=int(data.get("total_budget_krw_million", 0)),
            duration_months=int(data.get("duration_months", 0)),
            trl_start=int(data.get("trl_start", 0)),
            trl_end=int(data.get("trl_end", 0)),
            rfp_type=_as_opt_str(data.get("rfp_type")),
            rfp_number=_as_opt_str(data.get("rfp_number")),
            support_type=_as_opt_str(data.get("support_type")),
            ministry_or_agency=_as_opt_str(data.get("ministry_or_agency")),
            target_kpis=_as_list(data.get("target_kpis")),
            stage_structure=_as_opt_str(data.get("stage_structure")),
            consortium_requirement=_as_opt_str(data.get("consortium_requirement")),
            security_grade=_as_opt_str(data.get("security_grade")),
            tech_stack_or_constraints=_as_opt_str(data.get("tech_stack_or_constraints")),
            special_conditions=_as_list(data.get("special_conditions")),
            evaluation_focus=_as_opt_str(data.get("evaluation_focus")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClarifierQuestion:
    field_name: str
    priority: str  # "높음" | "중간" | "낮음"
    question: str
    default_applied: str


@dataclass
class IntakeAnalysis:
    applied_defaults: Dict[str, str]
    clarifying_questions: List[ClarifierQuestion]
    risk_flags: List[str]


@dataclass
class YearlyPlan:
    year: int
    stage: str
    months: int
    budget_krw_million: int
    trl_target: int
    milestone: str


@dataclass
class RequirementItem:
    req_id: str
    title: str
    description: str
    deliverables: List[str]


@dataclass
class KpiItem:
    kpi_id: str
    metric_name: str
    unit: str
    world_best_level: str
    stage1_target: str
    final_target: str
    verification_method: str


@dataclass
class EvaluationCriterion:
    category: str
    sub_items: str
    weight: int


@dataclass
class RfpPlan:
    stage_structure: str
    yearly_plans: List[YearlyPlan]
    evaluation_criteria: List[EvaluationCriterion]
    kpi_skeleton: List[KpiItem]


@dataclass
class BulletNode:
    """Official Korean R&D hierarchical bullet block: ○ -> - -> · / * / ☞."""
    lead: str  # ○ 수준 본문 (예: "(실증기반 고도화) ...")
    sub_items: List[str] = field(default_factory=list)  # - 수준 항목
    notes: List[str] = field(default_factory=list)  # * 또는 ※ 주석
    conclusion: str = ""  # ☞ 핵심 시사점 (선택)


@dataclass
class ScopeGroup:
    """□ 대분류 under 3. 연구기획/연구개발 범위."""
    group_title: str
    items: List[BulletNode] = field(default_factory=list)


@dataclass
class StageContentGroup:
    """□ 1단계/2단계/3단계 under 4. 연구기획/연구개발 내용."""
    stage_title: str
    items: List[BulletNode] = field(default_factory=list)


@dataclass
class GeneratedRfp:
    """Structured National R&D RFP adhering to official Korean government 7-section format."""

    rfp_code: str
    generated_at: str
    rfp_type: str  # "기획연구" | "기술개발"
    rfp_number: str
    overview: Dict[str, str]

    # Section 1: 연구기획(개발) 목표
    final_objective: str
    goal_sub_items: List[str] = field(default_factory=list)
    goal_notes: List[str] = field(default_factory=list)

    # Section 2: 연구기획(개발) 필요성 및 동향
    background_and_necessity: Dict[str, str] = field(default_factory=dict)
    necessity_blocks: List[BulletNode] = field(default_factory=list)
    policy_trends: List[BulletNode] = field(default_factory=list)
    research_trends: List[BulletNode] = field(default_factory=list)
    market_trends: List[BulletNode] = field(default_factory=list)

    # Section 3: 연구기획(개발) 범위
    scope_notice: str = ""
    scope_groups: List[ScopeGroup] = field(default_factory=list)
    strategy_blocks: List[BulletNode] = field(default_factory=list)

    # Section 4: 연구기획(개발) 내용 (+ 주요 산출물 / 보고서 제출)
    stage_objectives: List[str] = field(default_factory=list)
    content_stages: List[StageContentGroup] = field(default_factory=list)
    detailed_requirements: List[RequirementItem] = field(default_factory=list)
    technical_constraints: List[str] = field(default_factory=list)
    deliverables_list: List[str] = field(default_factory=list)
    report_submission: List[str] = field(default_factory=list)

    # Section 5: 연구기획(개발) 추진방법
    promotion_methods: List[BulletNode] = field(default_factory=list)

    # Section 6: 연구개발기간 및 연구개발비 (+ 연차별/평가/KPI 구조 데이터)
    period_text: str = ""
    budget_text: str = ""
    period_budget_notes: List[str] = field(default_factory=list)
    kpi_table: List[KpiItem] = field(default_factory=list)
    output_targets: List[str] = field(default_factory=list)
    governance_and_eligibility: Dict[str, str] = field(default_factory=dict)
    yearly_budget_plan: List[YearlyPlan] = field(default_factory=list)
    evaluation_criteria: List[EvaluationCriterion] = field(default_factory=list)

    # Section 7: 기 타
    utilization_and_impact: Dict[str, str] = field(default_factory=dict)
    special_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RagReferenceItem:
    chunk_id: str
    source_file: str
    file_type: str
    section_title: str
    score: float
    excerpt: str
    matched_terms: List[str] = field(default_factory=list)
    doc_category: str = "rfp"  # "rfp" | "trend" | "policy"


@dataclass
class ResearchFinding:
    category: str  # "정책동향" | "연구동향" | "시장동향"
    region: str    # "국내" | "국외"
    title: str
    summary: str
    source_name: str
    source_url: str
    published_date: str = ""


@dataclass
class WebResearchReport:
    enabled: bool = False
    backend_used: str = "off"  # "gemini_grounding" | "tavily" | "open_web" | "off"
    queries_executed: List[str] = field(default_factory=list)
    findings: List[ResearchFinding] = field(default_factory=list)
    synthesized_summary: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class ReviewIssue:
    severity: str  # "ERROR" | "WARNING" | "INFO"
    section: str
    message: str
    auto_fixed: bool = False


@dataclass
class ReviewReport:
    quality_score: int
    passed_checks: List[str]
    issues: List[ReviewIssue]
    reviewer_summary: str


@dataclass
class AgentExecutionResult:
    mode_used: str  # "gemini" | "openai" | "local"
    model_name: str
    normalized_input: RfpCoreInput
    intake_analysis: IntakeAnalysis
    plan: RfpPlan
    rfp: GeneratedRfp
    review: ReviewReport
    rag_references: List[RagReferenceItem] = field(default_factory=list)
    web_research: WebResearchReport = field(default_factory=WebResearchReport)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
