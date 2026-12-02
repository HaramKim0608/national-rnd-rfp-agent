"""Multi-step AI Agent workflow generating National R&D RFPs in official government format & tone."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .domain_knowledge import (
    MATCHING_FUND_GUIDELINE,
    POLITE_ENDING_PATTERNS,
    VAGUE_EXPRESSIONS,
    build_default_kpis,
    build_evaluation_criteria,
    build_yearly_plans,
    describe_trl,
    infer_consortium_by_trl,
    infer_ministry_by_field,
    infer_portal_reference,
    infer_rfp_type,
)
from .llm_client import LlmClient
from .prompts import (
    SYSTEM_PROMPT_NATIONAL_RND,
    build_reviewer_prompt,
    build_writer_prompt,
)
from .rag import CATEGORY_LABELS, NationalRndRagStore
from .researcher import WebResearchAgent
from .schemas import (
    AgentExecutionResult,
    BulletNode,
    ClarifierQuestion,
    GeneratedRfp,
    IntakeAnalysis,
    KpiItem,
    RagReferenceItem,
    RequirementItem,
    ReviewIssue,
    ReviewReport,
    RfpCoreInput,
    RfpPlan,
    ScopeGroup,
    StageContentGroup,
    WebResearchReport,
)


def _strip_polite_endings(text: str) -> str:
    """Normalize accidental polite Korean endings into concise official RFP endings."""
    replacements = [
        ("필요합니다.", "필요"),
        ("필요합니다", "필요"),
        ("시급합니다.", "시급"),
        ("시급합니다", "시급"),
        ("요구됩니다.", "요구됨"),
        ("요구됩니다", "요구됨"),
        ("추진 중입니다.", "추진 중"),
        ("추진 중입니다", "추진 중"),
        ("확대되고 있습니다.", "확대 추세임"),
        ("확대되고 있습니다", "확대 추세임"),
        ("어려운 실정입니다.", "어려운 실정임"),
        ("부족합니다.", "부족"),
        ("존재합니다.", "존재"),
        ("있습니다.", "있음"),
        ("됩니다.", "됨"),
        ("합니다.", "함"),
        ("입니다.", "임"),
    ]
    out = text.strip()
    for src, dst in replacements:
        if out.endswith(src):
            out = out[: -len(src)] + dst
    return out


def _clean_lead_text(text: str) -> str:
    return _strip_polite_endings(text).rstrip(".")


def _parse_bullet_nodes(raw_list: Any) -> List[BulletNode]:
    nodes: List[BulletNode] = []
    if not isinstance(raw_list, list):
        return nodes
    for item in raw_list:
        if isinstance(item, str) and item.strip():
            nodes.append(BulletNode(lead=_clean_lead_text(item)))
        elif isinstance(item, dict) and str(item.get("lead", "")).strip():
            subs = [
                _clean_lead_text(str(s))
                for s in (item.get("sub_items") or [])
                if str(s).strip()
            ]
            notes = [
                _clean_lead_text(str(n))
                for n in (item.get("notes") or [])
                if str(n).strip()
            ]
            concl = _clean_lead_text(str(item.get("conclusion") or ""))
            nodes.append(
                BulletNode(
                    lead=_clean_lead_text(str(item["lead"])),
                    sub_items=subs,
                    notes=notes,
                    conclusion=concl,
                )
            )
    return nodes


class NationalRndRfpAgent:
    """Multi-step Agentic Workflow for official Korean National R&D RFP generation with RAG."""

    def __init__(
        self,
        provider: str = "auto",
        model: Optional[str] = None,
        rag_store: Optional[NationalRndRagStore] = None,
        rag_dir: Optional[Path] = None,
        rag_top_k: int = 5,
        web_search_backend: str = "off",
        web_search_max_findings: int = 6,
    ) -> None:
        self.llm = LlmClient(provider=provider, model=model)
        self.rag_top_k = max(1, rag_top_k)
        self.rag_store: Optional[NationalRndRagStore] = rag_store
        self.web_search_backend = web_search_backend or "off"
        self.web_search_max_findings = max(1, web_search_max_findings)

        if self.rag_store is None and rag_dir is not None:
            rag_path = Path(rag_dir)
            if rag_path.is_dir():
                store = NationalRndRagStore()
                cache_path = (
                    rag_path / "index.json"
                    if any((rag_path / sub).is_dir() for sub in ("rfps", "trends", "policies"))
                    else rag_path.parent / "index.json"
                )
                store.index_directory(rag_path, index_cache_path=cache_path)
                self.rag_store = store

    def run(self, core_input: RfpCoreInput) -> AgentExecutionResult:
        errors = core_input.validate()
        if errors:
            raise ValueError("입력 검증 실패:\n- " + "\n- ".join(errors))

        # Stage 1: Intake & Clarifier
        normalized, intake = self._stage1_intake_and_clarify(core_input)

        # Stage 1.5a: Categorized RAG Retrieval (RFPs + Internal Trend Reports + Policy Docs)
        rag_references: List[RagReferenceItem] = []
        if self.rag_store is not None and self.rag_store.chunks:
            rag_references = self.rag_store.retrieve_for_input(
                normalized, top_k=self.rag_top_k
            )

        # Stage 1.5b: Live Web Research / Grounding (Optional)
        web_research = WebResearchAgent(backend=self.web_search_backend).research(
            normalized, max_findings=self.web_search_max_findings
        )

        # Stage 2: Planner
        plan = self._stage2_plan(normalized)

        # Stage 3: Section Writer (Official 7-Section Boxed RFP Style)
        rfp = self._stage3_write_sections(
            normalized, plan, intake, rag_references, web_research
        )

        # Stage 4: Reviewer / Critic (Consistency + Official RFP Tone Audit)
        rfp, review = self._stage4_review_and_refine(
            normalized, plan, rfp, rag_references, web_research
        )

        return AgentExecutionResult(
            mode_used=self.llm.provider,
            model_name=self.llm.model,
            normalized_input=normalized,
            intake_analysis=intake,
            plan=plan,
            rfp=rfp,
            review=review,
            rag_references=rag_references,
            web_research=web_research,
        )

    # ------------------------------------------------------------------
    # Stage 1: Intake & Clarifier
    # ------------------------------------------------------------------
    def _stage1_intake_and_clarify(
        self, raw: RfpCoreInput
    ) -> Tuple[RfpCoreInput, IntakeAnalysis]:
        applied_defaults: Dict[str, str] = {}
        questions: List[ClarifierQuestion] = []
        risk_flags: List[str] = []

        rfp_type = raw.rfp_type
        if not rfp_type:
            rfp_type = infer_rfp_type(
                raw.project_title, raw.duration_months, raw.total_budget_krw_million
            )
            applied_defaults["RFP 유형(rfp_type)"] = "{}형 (공식 7대 항목 공고 양식)".format(rfp_type)

        rfp_number = raw.rfp_number or "1"

        support_type = raw.support_type
        if not support_type:
            support_type = "지정공모" if rfp_type == "기획연구" or raw.trl_end <= 4 else "품목지정"
            applied_defaults["지원유형(support_type)"] = support_type
            questions.append(
                ClarifierQuestion(
                    field_name="support_type",
                    priority="중간",
                    question="과제 공모 방식이 '지정공모', '품목지정', '자유공모' 중 어느 유형에 해당하나요?",
                    default_applied=support_type,
                )
            )

        ministry = raw.ministry_or_agency
        if not ministry:
            ministry = infer_ministry_by_field(raw.tech_field + " " + raw.program_name)
            applied_defaults["소관부처/전문기관(ministry_or_agency)"] = ministry
            questions.append(
                ClarifierQuestion(
                    field_name="ministry_or_agency",
                    priority="낮음",
                    question="정확한 소관부처 및 과제관리 전문기관(KAIA, IITP, KEIT, NRF, TIPA 등)을 확정해 주세요.",
                    default_applied=ministry,
                )
            )

        consortium = raw.consortium_requirement
        if not consortium:
            if rfp_type == "기획연구":
                consortium = (
                    "산업계·학계·연구기관·공공기관 등 분야별 전문가 중심의 총괄기획위원회, "
                    "기술분과위원회 및 자문위원회 구성 필수(참여기관 수 과다편성 지양)"
                )
            else:
                consortium = infer_consortium_by_trl(raw.trl_end)
            applied_defaults["추진체계/신청자격(consortium_requirement)"] = consortium
            questions.append(
                ClarifierQuestion(
                    field_name="consortium_requirement",
                    priority="높음",
                    question="주관연구개발기관 자격(기업 필수 여부, 대·중견·중소 제한) 및 산·학·연 컨소시엄 필수 조건이 있나요?",
                    default_applied=consortium,
                )
            )

        security_grade = raw.security_grade
        if not security_grade:
            security_grade = "일반과제"
            applied_defaults["보안등급(security_grade)"] = security_grade
            if any(
                k in (raw.tech_field + " " + raw.project_title).lower()
                for k in ["국방", "방산", "암호", "양자", "핵심전략", "반도체", "사이버", "항공"]
            ):
                questions.append(
                    ClarifierQuestion(
                        field_name="security_grade",
                        priority="높음",
                        question="국가핵심기술 또는 보안관리 대상 기술에 해당하여 '보안과제'로 지정할 필요가 있나요?",
                        default_applied="일반과제(보안심의 필요 여부 확인 권장)",
                    )
                )

        if not raw.target_kpis:
            applied_defaults["핵심 정량적 성과목표(target_kpis)"] = "핵심 연구내용 및 목표 TRL 기반 정량지표 초안 자동 구성"
            questions.append(
                ClarifierQuestion(
                    field_name="target_kpis",
                    priority="높음",
                    question="세계최고수준 대비 반드시 달성해야 할 핵심 정량 수치(예: 성능 향상률, 처리속도, 공기 단축률 등)가 있나요?",
                    default_applied="핵심 연구내용별 KPI 초안 자동 구성",
                )
            )

        # Domain risk diagnostics
        trl_jump = raw.trl_end - raw.trl_start
        years = raw.duration_months / 12.0
        if rfp_type == "기술개발" and trl_jump >= 4 and years <= 2.0:
            risk_flags.append(
                "TRL 상승 폭({}→{}, +{}단계) 대비 연구기간({}개월)이 촉박할 수 있음 — 단계목표 현실화 검토 필요".format(
                    raw.trl_start, raw.trl_end, trl_jump, raw.duration_months
                )
            )

        annual_budget = raw.total_budget_krw_million / max(years, 0.5)
        if rfp_type == "기술개발" and annual_budget < 200:
            risk_flags.append(
                "연평균 정부지원연구개발비(약 {}백만원)가 소규모임 — 연구범위 및 컨소시엄 규모 적정화 필요".format(
                    int(round(annual_budget))
                )
            )
        elif raw.total_budget_krw_million >= 3000 and raw.duration_months >= 36 and not raw.stage_structure:
            risk_flags.append(
                "총 예산 {:,}백만원, 기간 {}개월의 중대형 과제이므로 단계평가(Go/No-Go) 기준 반영 필요".format(
                    raw.total_budget_krw_million, raw.duration_months
                )
            )

        if raw.trl_end >= 6 and rfp_type == "기술개발" and not any(
            k in " ".join(raw.special_conditions) for k in ["인증", "공인", "실증", "시험"]
        ):
            risk_flags.append(
                "목표 TRL {}단계(파일럿/실증 이상)에 맞춰 공인시험인증기관 성적서 또는 수요처 현장 실증 요건을 자동 보강함".format(
                    raw.trl_end
                )
            )

        normalized = RfpCoreInput(
            project_title=raw.project_title.strip(),
            program_name=raw.program_name.strip(),
            tech_field=raw.tech_field.strip(),
            background_and_purpose=raw.background_and_purpose.strip(),
            core_research_topics=[t.strip() for t in raw.core_research_topics if t.strip()],
            total_budget_krw_million=raw.total_budget_krw_million,
            duration_months=raw.duration_months,
            trl_start=raw.trl_start,
            trl_end=raw.trl_end,
            rfp_type=rfp_type,
            rfp_number=rfp_number,
            support_type=support_type,
            ministry_or_agency=ministry,
            target_kpis=[k.strip() for k in raw.target_kpis if k.strip()],
            stage_structure=raw.stage_structure,
            consortium_requirement=consortium,
            security_grade=security_grade,
            tech_stack_or_constraints=raw.tech_stack_or_constraints,
            special_conditions=[s.strip() for s in raw.special_conditions if s.strip()],
            evaluation_focus=raw.evaluation_focus,
        )

        return normalized, IntakeAnalysis(
            applied_defaults=applied_defaults,
            clarifying_questions=questions,
            risk_flags=risk_flags,
        )

    # ------------------------------------------------------------------
    # Stage 2: Planner
    # ------------------------------------------------------------------
    def _stage2_plan(self, inp: RfpCoreInput) -> RfpPlan:
        stage_structure, yearly_plans = build_yearly_plans(
            duration_months=inp.duration_months,
            total_budget_krw_million=inp.total_budget_krw_million,
            trl_start=inp.trl_start,
            trl_end=inp.trl_end,
            stage_structure=inp.stage_structure,
        )
        eval_criteria = build_evaluation_criteria(
            trl_end=inp.trl_end,
            evaluation_focus=inp.evaluation_focus,
        )
        kpi_skeleton = build_default_kpis(
            target_kpis=inp.target_kpis,
            core_topics=inp.core_research_topics,
            trl_end=inp.trl_end,
        )
        return RfpPlan(
            stage_structure=stage_structure,
            yearly_plans=yearly_plans,
            evaluation_criteria=eval_criteria,
            kpi_skeleton=kpi_skeleton,
        )

    # ------------------------------------------------------------------
    # Stage 3: Section Writer (Official 7-Section Format & Tone)
    # ------------------------------------------------------------------
    def _stage3_write_sections(
        self,
        inp: RfpCoreInput,
        plan: RfpPlan,
        intake: IntakeAnalysis,
        rag_references: Optional[List[RagReferenceItem]] = None,
        web_research: Optional[WebResearchReport] = None,
    ) -> GeneratedRfp:
        rag_refs = rag_references or []
        web_rep = web_research or WebResearchReport()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        rfp_code = "RND-RFP-{}".format(datetime.now().strftime("%Y%m%d-%H%M"))

        overview = {
            "과제명(품목명)": inp.project_title,
            "사업명(내역사업명)": inp.program_name,
            "과제유형": "{}형".format(inp.rfp_type or "기획연구"),
            "소관부처 / 전문기관": inp.ministry_or_agency or "",
            "지원유형": inp.support_type or "지정공모",
            "기술분류(대상 분야)": inp.tech_field,
            "기술성숙도(TRL)": "{} → {}".format(
                describe_trl(inp.trl_start), describe_trl(inp.trl_end)
            ),
            "총 연구개발기간 및 단계구성": "{}개월 ({})".format(
                inp.duration_months, plan.stage_structure
            ),
            "총 정부지원연구개발비": "{:,}백만원 이내".format(inp.total_budget_krw_million),
            "보안등급": inp.security_grade or "일반과제",
        }

        governance = {
            "추진체계 및 신청자격": inp.consortium_requirement or "",
            "기관부담연구개발비 매칭 기준": (
                "과제특성상(기획연구) 정부출연금을 총 연구개발비의 100%까지 지원 가능"
                if inp.rfp_type == "기획연구"
                else MATCHING_FUND_GUIDELINE
            ),
            "단계평가 및 진도관리": (
                "착수보고회(착수 후 1개월 이내), 중간보고회(전문기관 요청 시 단계별) 및 최종평가 실시"
                if inp.rfp_type == "기획연구"
                else "단계 종료 시 단계평가(목표 달성도 및 차기 단계 계획 타당성 검증) 및 연차별 마일스톤 점검 병행"
            ),
        }

        local_rfp = self._write_sections_locally(
            rfp_code=rfp_code,
            generated_at=now_str,
            overview=overview,
            governance=governance,
            inp=inp,
            plan=plan,
            rag_references=rag_refs,
            web_research=web_rep,
        )

        if self.llm.is_llm_enabled:
            llm_data = self.llm.generate_json(
                system_prompt=SYSTEM_PROMPT_NATIONAL_RND,
                user_prompt=build_writer_prompt(
                    normalized_input=inp.to_dict(),
                    plan=asdict(plan),
                    intake_summary=asdict(intake),
                    rag_references=[asdict(r) for r in rag_refs] if rag_refs else None,
                    web_research=asdict(web_rep) if web_rep.findings else None,
                ),
            )
            return self._merge_llm_output(local_rfp, llm_data)

        return local_rfp

    def _merge_llm_output(self, base: GeneratedRfp, llm_data: Dict[str, Any]) -> GeneratedRfp:
        """Overlay LLM-generated official sections onto the structured base RFP safely."""
        if str(llm_data.get("final_objective") or "").strip():
            base.final_objective = _clean_lead_text(str(llm_data["final_objective"]))
        if isinstance(llm_data.get("goal_sub_items"), list) and llm_data["goal_sub_items"]:
            base.goal_sub_items = [
                _clean_lead_text(str(x)) for x in llm_data["goal_sub_items"] if str(x).strip()
            ]
        if isinstance(llm_data.get("goal_notes"), list) and llm_data["goal_notes"]:
            base.goal_notes = [
                _clean_lead_text(str(x)) for x in llm_data["goal_notes"] if str(x).strip()
            ]

        nec = _parse_bullet_nodes(llm_data.get("necessity_blocks"))
        if nec:
            base.necessity_blocks = nec
        pol = _parse_bullet_nodes(llm_data.get("policy_trends"))
        if pol:
            base.policy_trends = pol
        res = _parse_bullet_nodes(llm_data.get("research_trends"))
        if res:
            base.research_trends = res
        mkt = _parse_bullet_nodes(llm_data.get("market_trends"))
        if mkt:
            base.market_trends = mkt

        raw_scopes = llm_data.get("scope_groups")
        if isinstance(raw_scopes, list) and raw_scopes:
            parsed_scopes: List[ScopeGroup] = []
            for sg in raw_scopes:
                if isinstance(sg, dict) and str(sg.get("group_title", "")).strip():
                    items = _parse_bullet_nodes(sg.get("items"))
                    if items:
                        parsed_scopes.append(
                            ScopeGroup(
                                group_title=_clean_lead_text(str(sg["group_title"])),
                                items=items,
                            )
                        )
            if parsed_scopes:
                base.scope_groups = parsed_scopes

        strats = _parse_bullet_nodes(llm_data.get("strategy_blocks"))
        if strats:
            base.strategy_blocks = strats

        raw_stages = llm_data.get("content_stages")
        if isinstance(raw_stages, list) and raw_stages:
            parsed_stages: List[StageContentGroup] = []
            for stg in raw_stages:
                if isinstance(stg, dict) and str(stg.get("stage_title", "")).strip():
                    items = _parse_bullet_nodes(stg.get("items"))
                    if items:
                        parsed_stages.append(
                            StageContentGroup(
                                stage_title=_clean_lead_text(str(stg["stage_title"])),
                                items=items,
                            )
                        )
            if parsed_stages:
                base.content_stages = parsed_stages

        if isinstance(llm_data.get("deliverables_list"), list) and llm_data["deliverables_list"]:
            base.deliverables_list = [
                _clean_lead_text(str(x)) for x in llm_data["deliverables_list"] if str(x).strip()
            ]
        if isinstance(llm_data.get("report_submission"), list) and llm_data["report_submission"]:
            base.report_submission = [
                _clean_lead_text(str(x)) for x in llm_data["report_submission"] if str(x).strip()
            ]

        promos = _parse_bullet_nodes(llm_data.get("promotion_methods"))
        if promos:
            base.promotion_methods = promos

        raw_kpis = llm_data.get("kpi_table")
        if isinstance(raw_kpis, list) and raw_kpis:
            kpis: List[KpiItem] = []
            for idx, k in enumerate(raw_kpis, start=1):
                if isinstance(k, dict) and str(k.get("metric_name", "")).strip():
                    kpis.append(
                        KpiItem(
                            kpi_id=str(k.get("kpi_id") or "KPI-{:02d}".format(idx)),
                            metric_name=_clean_lead_text(str(k.get("metric_name", ""))),
                            unit=str(k.get("unit") or "-"),
                            world_best_level=_clean_lead_text(str(k.get("world_best_level") or "-")),
                            stage1_target=_clean_lead_text(str(k.get("stage1_target") or "-")),
                            final_target=_clean_lead_text(str(k.get("final_target") or "-")),
                            verification_method=_clean_lead_text(str(k.get("verification_method") or "-")),
                        )
                    )
            if kpis:
                base.kpi_table = kpis

        if isinstance(llm_data.get("etc_notes"), list) and llm_data["etc_notes"]:
            base.special_notes = [
                _clean_lead_text(str(x)) for x in llm_data["etc_notes"] if str(x).strip()
            ]

        return base

    def _write_sections_locally(
        self,
        rfp_code: str,
        generated_at: str,
        overview: Dict[str, str],
        governance: Dict[str, str],
        inp: RfpCoreInput,
        plan: RfpPlan,
        rag_references: Optional[List[RagReferenceItem]] = None,
        web_research: Optional[WebResearchReport] = None,
    ) -> GeneratedRfp:
        rag_refs = rag_references or []
        web_rep = web_research or WebResearchReport()

        rag_source_files: List[str] = []
        for r in rag_refs:
            if r.source_file not in rag_source_files:
                rag_source_files.append(r.source_file)

        policy_refs = [r for r in rag_refs if r.doc_category == "policy"]
        trend_refs = [r for r in rag_refs if r.doc_category == "trend"]
        rfp_refs = [r for r in rag_refs if r.doc_category == "rfp"]

        web_policy = [f for f in web_rep.findings if "정책" in f.category]
        web_research_items = [f for f in web_rep.findings if "연구" in f.category or "기술" in f.category]
        web_market = [f for f in web_rep.findings if "시장" in f.category]

        is_planning = (inp.rfp_type == "기획연구")
        action_verb = "기술개발 기획" if is_planning else "핵심기술 개발 및 실증 구현"
        portal_ref = infer_portal_reference(inp.ministry_or_agency or "")
        bg_clean = _clean_lead_text(inp.background_and_purpose)

        # --------------------------------------------------------------
        # 1. 연구기획(개발) 목표
        # --------------------------------------------------------------
        topic_preview = ", ".join(inp.core_research_topics[:2])
        if is_planning:
            final_objective = (
                "{} 분야의 기술적 난제 해소 및 현장 적용성 제고를 위한 {} 기반 {} "
                "(목표 기술성숙도 TRL {} 수준 달성 방안 도출)"
            ).format(inp.tech_field, topic_preview, action_verb, inp.trl_end)
        else:
            final_objective = (
                "{} 분야 핵심 원천·응용기술 자립화를 위해 {} 등 {}개 구성기술을 통합 개발하고, "
                "TRL {} 수준의 시작품 제작·성능 검증 및 실증 적용 구현"
            ).format(inp.tech_field, topic_preview, len(inp.core_research_topics), inp.trl_end)

        goal_sub_items: List[str] = []
        for idx, topic in enumerate(inp.core_research_topics[:4], start=1):
            goal_sub_items.append("(구성기술 {}) {} 체계 마련 및 핵심 성능 확보".format(idx, _clean_lead_text(topic)))

        goal_notes: List[str] = []
        nominal_endings = ("확보", "달성", "단축", "절감", "향상", "수립", "구축", "개발", "마련", "제고", "검증", "충족", "구현")
        if inp.target_kpis:
            for kpi in inp.target_kpis:
                k_clean = _clean_lead_text(kpi)
                if k_clean.endswith(nominal_endings):
                    goal_notes.append(k_clean)
                else:
                    goal_notes.append("{} 확보".format(k_clean))
        else:
            goal_notes.append(
                "목표 기술성숙도(TRL) : 현재 {}단계 → 목표 {}단계 달성 기준 제시".format(
                    inp.trl_start, inp.trl_end
                )
            )

        # --------------------------------------------------------------
        # 2. 연구기획(개발) 필요성 및 동향
        # --------------------------------------------------------------
        necessity_blocks = [
            BulletNode(
                lead="(기술 패러다임 전환 및 핵심기술 확보 필요) {}".format(bg_clean),
                sub_items=[
                    "기존 기술·체계로는 급변하는 {} 분야의 성능·안전성·효율성 요구를 충족하는 데 한계가 발생".format(
                        inp.tech_field
                    ),
                    "현재 TRL {} 수준에 머물러 있는 요소기술의 통합 고도화를 통해 TRL {} 단계로의 도약이 시급".format(
                        inp.trl_start, inp.trl_end
                    ),
                ],
                notes=[
                    "「{}」 상위 추진방향과 연계한 중장기 전략기술 확보 및 중복투자 방지 필요".format(
                        inp.program_name
                    )
                ],
                conclusion="{} 분야의 고부가가치화 및 현장 문제 해결을 위한 체계적 {} 추진 필요".format(
                    inp.tech_field, "사전기획" if is_planning else "기술개발·실증"
                ),
            ),
            BulletNode(
                lead="(글로벌 경쟁력 강화 및 표준·검증 대응체계 구축 시급) 주요국 중심으로 {} 관련 국제기준 및 신뢰성 검증 요건 강화 추세".format(
                    inp.tech_field
                ),
                sub_items=[
                    "국내 기업·연구기관은 개별 요소기술 역량을 보유하고 있으나, 통합 검증·표준화 및 실증 레퍼런스 부족으로 시장 진입에 장기간과 고비용 소요",
                    "핵심기술 자립화와 객관적 성능 검증체계 구축을 통해 국내 기업의 글로벌 경쟁력 제고 및 신시장 선점 기반 마련 필요",
                ],
                notes=(
                    ["기존 유사 선행 RFP({}) 검토 결과, 차별화된 정량 검증 및 수요처 연계 체계 보강 필요".format(
                        ", ".join(rag_source_files[:2])
                    )]
                    if rag_source_files
                    else []
                ),
                conclusion="국내 독자기술 기반의 {} 확보 및 실용화·사업화 연계 체계 구축 필요".format(
                    inp.tech_field
                ),
            ),
        ]

        policy_trends = [
            BulletNode(
                lead="(국내) 「{}」 및 국가전략기술 육성 정책에 따라 {} 분야의 디지털 전환(DX)·지능화(AX) 및 핵심기술 자립화 정책 추진 중".format(
                    inp.program_name, inp.tech_field
                ),
                sub_items=[
                    "「제5차 국가연구개발 성과평가 기본계획(’26~’30)」 기조에 맞춰 임무중심·성과지향형 R&D 기획 및 정량적 검증 체계 강화",
                    "{} 소관 중장기 R&D 종합계획과 연계한 단계별 기술확보·제도개선 지원 확대".format(
                        (inp.ministry_or_agency or "관계부처").split("/")[0].strip()
                    ),
                ],
            ),
            BulletNode(
                lead="(국외) 미국·EU·일본 등 주요국은 {} 분야를 국가 전략 인프라·핵심기술로 지정하고 다년도 집중 투자 및 표준·규제 선점 추진 중".format(
                    inp.tech_field
                ),
                sub_items=[
                    "(미국·EU) 국가 차원의 대규모 실증 프로그램과 국제표준·인증체계 고도화를 연계하여 민간 기술혁신 및 시장 확산 견인",
                    "(일본·주요국) 산·학·연 컨소시엄 기반의 현장 실증과 제도 정비를 병행하여 기술 상용화 가속화 추진",
                ],
            ),
        ]

        # Enrich Policy Trends with uploaded internal policy documents (RAG category='policy')
        for pref in policy_refs[:2]:
            snippet_lines = [
                _clean_lead_text(ln.lstrip("-•*○ "))
                for ln in pref.excerpt.splitlines()
                if ln.strip()
            ][:3]
            if snippet_lines:
                policy_trends.append(
                    BulletNode(
                        lead="(내부 정책자료 반영) {}".format(pref.section_title),
                        sub_items=snippet_lines,
                        notes=["출처 : [정책자료] {}".format(pref.source_file)],
                    )
                )

        # Enrich Policy Trends with live web research findings
        if web_policy:
            policy_trends.append(
                BulletNode(
                    lead="(실시간 웹 리서치 근거) 최근 {} 관련 국내외 정책·제도 동향".format(inp.tech_field),
                    sub_items=[
                        "({}) {}".format(f.region, _clean_lead_text(f.summary or f.title))
                        for f in web_policy[:3]
                    ],
                    notes=[
                        "출처 : {} ({})".format(f.source_name, f.published_date or "최신")
                        for f in web_policy[:3]
                    ],
                )
            )

        research_trends = [
            BulletNode(
                lead="(국내) 대학·출연연·기업을 중심으로 {} 관련 개별 요소기술 연구가 추진 중이나, 시스템 단위 통합 검증 및 실운영 환경 적용 기술은 고도화 필요".format(
                    inp.tech_field
                ),
                sub_items=[
                    "핵심 구성기술({}) 간 상호 연계성과 데이터·인터페이스 표준화 수준이 미흡하여 실용화 전환에 구조적 한계 존재".format(
                        topic_preview
                    ),
                ],
                notes=(
                    ["선행 참조 RFP({})의 연구범위와 중복성을 배제하고 고도화 영역 중심 차별화 추진".format(
                        ", ".join([r.source_file for r in rfp_refs[:2]])
                    )]
                    if rfp_refs
                    else []
                ),
            ),
            BulletNode(
                lead="(국외) 글로벌 선도기관 및 빅테크 기업 중심으로 AI·디지털 전환과 연계한 {} 통합 플랫폼 및 자동화 검증 기술 개발 확대 중".format(
                    inp.tech_field
                ),
                sub_items=[
                    "단위 성능 개선을 넘어 설계-구현-검증-운영 전주기를 연계하는 패키지형 기술개발 및 실증 테스트베드 구축 가속화",
                ],
            ),
        ]

        # Enrich Research Trends with uploaded internal trend reports (RAG category='trend')
        for tref in trend_refs[:2]:
            if "시장" not in tref.section_title:
                snippet_lines = [
                    _clean_lead_text(ln.lstrip("-•*○ "))
                    for ln in tref.excerpt.splitlines()
                    if ln.strip()
                ][:3]
                if snippet_lines:
                    research_trends.append(
                        BulletNode(
                            lead="(내부 동향보고서 반영) {}".format(tref.section_title),
                            sub_items=snippet_lines,
                            notes=["출처 : [내부 동향 보고서] {}".format(tref.source_file)],
                        )
                    )

        # Enrich Research Trends with live web/academic findings
        if web_research_items:
            research_trends.append(
                BulletNode(
                    lead="(실시간 웹·학술 리서치 근거) {} 최신 국내외 기술·연구 동향".format(inp.tech_field),
                    sub_items=[
                        "({}) {}".format(f.region, _clean_lead_text(f.summary or f.title))
                        for f in web_research_items[:3]
                    ],
                    notes=[
                        "출처 : {} ({})".format(f.source_name, f.published_date or "최신")
                        for f in web_research_items[:3]
                    ],
                )
            )

        market_trends = [
            BulletNode(
                lead="(국외) 글로벌 {} 시장은 고신뢰·고효율 솔루션 및 규제·표준 대응 수요 증가에 따라 지속 성장 추세임".format(
                    inp.tech_field
                ),
                sub_items=[
                    "선도 기업들은 통합 패키지 및 표준화 생태계 선점을 통해 고부가가치 신시장 지배력 강화 추진",
                ],
            ),
            BulletNode(
                lead="(국내) 국내 시장 역시 현장 효율화, 안전성 강화 및 국산화 수요 확대에 따라 검증된 {} 솔루션 도입 수요가 확대 추세임".format(
                    inp.tech_field
                ),
                sub_items=[
                    "초기 도입 비용 부담 해소 및 수요기관 맞춤형 실증 레퍼런스 확보를 위한 정부 R&D 마중물 지원 필요",
                ],
            ),
        ]

        # Enrich Market Trends with internal trend reports (market sections) & live web market findings
        for tref in trend_refs[:2]:
            if "시장" in tref.section_title or "시장" in tref.excerpt:
                snippet_lines = [
                    _clean_lead_text(ln.lstrip("-•*○ "))
                    for ln in tref.excerpt.splitlines()
                    if ln.strip()
                ][:3]
                if snippet_lines:
                    market_trends.append(
                        BulletNode(
                            lead="(내부 시장동향 자료 반영) {}".format(tref.section_title),
                            sub_items=snippet_lines,
                            notes=["출처 : [내부 동향 보고서] {}".format(tref.source_file)],
                        )
                    )

        if web_market:
            market_trends.append(
                BulletNode(
                    lead="(실시간 웹 리서치 근거) 최근 {} 시장·산업 동향".format(inp.tech_field),
                    sub_items=[
                        "({}) {}".format(f.region, _clean_lead_text(f.summary or f.title))
                        for f in web_market[:3]
                    ],
                    notes=[
                        "출처 : {} ({})".format(f.source_name, f.published_date or "최신")
                        for f in web_market[:3]
                    ],
                )
            )

        # --------------------------------------------------------------
        # 3. 연구기획(개발) 범위
        # --------------------------------------------------------------
        scope_notice = (
            "기술적 범위의 기술 분야는 예시이며, 이슈 및 니즈분석 등을 통해 "
            "R&D 추진을 위한 분야, 기술, 목표(치)는 변경될 수 있음"
        )

        scope_items: List[BulletNode] = []
        for idx, topic in enumerate(inp.core_research_topics, start=1):
            t_clean = _clean_lead_text(topic)
            sub = [
                "(핵심 설계·구현) {} 관련 핵심 아키텍처 정의, 요소기술 설계 및 시제품·SW 모듈 구현".format(t_clean),
                "(성능 검증·표준화) 목표 TRL {} 환경 기반 정량적 성능 검증 절차 수립 및 타 구성기술과의 표준 인터페이스 연계".format(
                    inp.trl_end
                ),
            ]
            notes = []
            if idx == 1 and inp.tech_stack_or_constraints:
                notes.append("기술·표준 제약사항 : {}".format(_clean_lead_text(inp.tech_stack_or_constraints)))
            scope_items.append(
                BulletNode(
                    lead="(구성기술 {}) {}".format(idx, t_clean),
                    sub_items=sub,
                    notes=notes,
                )
            )

        scope_groups = [
            ScopeGroup(
                group_title="기술의 범위",
                items=scope_items,
            )
        ]

        strategy_blocks = [
            BulletNode(
                lead="기존 선행연구 성과 연계 및 차별화 전략 수립",
                sub_items=[
                    "기 수행·진행 중인 유사 국가 R&D 성과와의 중복성을 철저히 검토하고, 기존 기술의 한계를 극복하는 차별화·연계 방안 마련",
                    "산·학·연·수요기관 간 명확한 역할 분담을 통해 ‘기술개발→시제품 검증→인증·표준 대응→실용화’ 전주기 협력체계 구축",
                ],
            ),
            BulletNode(
                lead="정책·제도 연계 및 현장 확산 기반 마련",
                sub_items=[
                    "개발 기술의 현장 적용·보급 확산을 저해하는 법·제도적 제약사항 발굴 및 개선(안), 표준 가이드라인 마련",
                ],
            ),
        ]

        # --------------------------------------------------------------
        # 4. 연구기획(개발) 내용 (+ 주요 산출물 / 보고서 제출)
        # --------------------------------------------------------------
        if is_planning:
            content_stages = [
                StageContentGroup(
                    stage_title="1단계 : 기술개발 동향 분석, 기술 정의 및 사업추진방향 정립",
                    items=[
                        BulletNode(
                            lead="(이슈 및 니즈 분석) {} 관련 글로벌 트렌드 및 환경변화 분석을 통해 미래 이슈를 도출하고, 이슈 해결을 위한 기술적 니즈와 대안 제시".format(
                                inp.tech_field
                            ),
                            sub_items=[
                                "국내외 시장, 정책, 기술, 환경 및 특허·논문·표준 동향 분석",
                                "국내외 연구개발 현황 및 국내 인프라(기업, 연구소, 대학, 인력 등) 현황 분석",
                                "개발기술에 대한 국내 수요처 의견수렴 및 시장 요구사항 분석",
                            ],
                        ),
                        BulletNode(
                            lead="(기술의 정의 및 범위) 환경 및 동향 분석을 통해 도출된 미래이슈와 니즈를 기반으로 사업의 목적 및 개념, 기술 정의 및 연구개발 범위 제시",
                            sub_items=[
                                "핵심 구성기술({})에 대한 개념, 정의 및 범위를 최신 동향을 반영하여 검토·세분화 제시".format(
                                    topic_preview
                                ),
                                "기존 기술수준 및 현황 분석 결과를 기반으로 타 과제와의 중복성·연계성 및 기술개발 가능성 심층 검토",
                            ],
                        ),
                        BulletNode(
                            lead="(사업추진방향 정립) 과학기술부문 상위계획과 소관부처 정부 정책과의 관련성·연계성을 분석하고, 사업추진방향 및 기술대안의 타당성 제시",
                        ),
                    ],
                ),
                StageContentGroup(
                    stage_title="2단계 : 연구개발 전략 수립 및 연구개발내용 설정",
                    items=[
                        BulletNode(
                            lead="연구개발 전략 수립 및 연구개발내용 설정",
                            sub_items=[
                                "비전 및 목표 제시를 통한 기술개발 전략 수립(기술예측·수요·SWOT 분석 등을 통한 중점분야 도출 및 전략방향 정립)",
                            ],
                        ),
                        BulletNode(
                            lead="연구개발 후보과제 우선순위 도출",
                            sub_items=[
                                "중점 추진분야별 연구개발 후보과제 설정 및 시급성·진보성·파급효과·중복여부 종합 검토를 통한 우선순위 도출",
                                "후보과제별 기술유형(기초·원천, 응용, 실용화, 사업화 등) 및 성과유형(시제품, S/W, 기준·지침 등) 제시",
                            ],
                        ),
                        BulletNode(
                            lead="연구개발 후보과제별 과제카드 작성",
                            sub_items=[
                                "연구개발목표, 기술·산업·시장 동향, 기존 기술 활용방안, 연구개발 필요성, 주요 연구내용, 정부지원 타당성, 과제규모, 목표 TRL 단계, 제도개선 사항 등 제시",
                            ],
                        ),
                    ],
                ),
                StageContentGroup(
                    stage_title="3단계 : 연구개발과제 기획",
                    items=[
                        BulletNode(
                            lead="연구개발목표 및 범위 설정",
                            sub_items=[
                                "정량적·구체적인 연구개발목표 및 실현가능한 수준의 구체적 연구범위·핵심과제 설정",
                            ],
                        ),
                        BulletNode(
                            lead="세부과제(핵심 요소기술) 도출 및 연구개발내용 설정",
                            sub_items=[
                                "세부과제 연차별·단계별 기술개발 로드맵 및 성과 로드맵 제시(정량적 중요도 평가기준 반영)",
                                "핵심 요소기술별 유형, 기술성숙도(TRL {}→{}) 및 핵심기술요소(CTE), 성과목표·성과지표(필수지표 포함) 설정".format(
                                    inp.trl_start, inp.trl_end
                                ),
                                "과제구성에 따른 인력투입계획 및 연차별·단계별 소요예산 산출근거·적정성 검토(정부투자 대비 민간투자 규모 제시)",
                            ],
                        ),
                        BulletNode(
                            lead="연구개발목표 달성을 위한 추진방안 및 활용·실용화 방안 수립",
                            sub_items=[
                                "기존 기술·인프라 연계방안, 수요기관 의견수렴 및 컨소시엄 형태 등 최적 연구추진체계 제안",
                                "핵심성과별 질적 성과점검 기준·측정방법, 제도·정책 활용 및 현장적용·실증 등 실용화 방안 제시",
                            ],
                        ),
                        BulletNode(
                            lead="사전타당성 검토",
                            sub_items=[
                                "(정책적 타당성) 국가 전략적 중요성, 상위계획 부합성, 추진상 위험요인 및 대응방안 검토",
                                "(기술적 타당성) 기존 연구개발과의 중복성, 기술개발 계획의 우수성, 기술수준 및 개발 성공가능성 검토",
                                "(경제적 타당성) 경제성 분석, 경제·사회적 파급효과 및 과학기술적 파급효과 검토",
                            ],
                        ),
                        BulletNode(
                            lead="과제공모를 위한 본사업 RFP 작성, 평가기준 설정 및 전략계획서 작성",
                            sub_items=[
                                "연구개발목표·내용·추진전략 기반 본사업 공모용 RFP 작성 및 선정·단계·최종평가를 위한 평가지표·마일스톤 제시",
                                "「제5차 국가연구개발 성과평가 기본계획(’26~’30)」에 따른 사업평가를 위해 ‘전략계획서’ 작성(별도 서식)",
                            ],
                        ),
                    ],
                ),
            ]
            deliverables_list = [
                "기획연구보고서(본사업 과제제안요구서(RFP) 포함)",
                "전략계획서 및 사업설명자료",
                "기술수요조사서, 과제카드, 개념도, 구성기술 연계도, 기술개발 로드맵 및 기획관련 근거자료 등",
            ]
            report_submission = [
                "중간보고서 : 전문기관 요청 시 단계별 제출",
                "최종보고서 : 협약 종료 후 60일 이내(전자문서 및 인쇄본 제출)",
            ]
        else:
            # 기술개발(본사업)형도 동일한 공식 단계 구조·어투로 구성
            stage_groups_map: Dict[str, List[Any]] = {}
            for yp in plan.yearly_plans:
                stage_groups_map.setdefault(yp.stage, []).append(yp)

            content_stages = []
            for stg_name, yps in stage_groups_map.items():
                max_trl = max(y.trl_target for y in yps)
                yr_range = "{}~{}년차".format(yps[0].year, yps[-1].year) if len(yps) > 1 else "{}년차".format(yps[0].year)
                stg_items: List[BulletNode] = []
                if stg_name == "1단계":
                    for idx, topic in enumerate(inp.core_research_topics, start=1):
                        stg_items.append(
                            BulletNode(
                                lead="(세부기술 {}) {} 핵심 설계 및 프로토타입 개발".format(idx, _clean_lead_text(topic)),
                                sub_items=[
                                    "요소기술 아키텍처 확정, 핵심 알고리즘/시제품 모듈 구현 및 실험실·유사환경 기본성능 검증(TRL {} 달성)".format(
                                        max_trl
                                    ),
                                    "단계평가(Go/No-Go) 대응을 위한 1단계 정량적 성과목표(KPI) 달성 증적 확보",
                                ],
                            )
                        )
                else:
                    stg_items.append(
                        BulletNode(
                            lead="(시스템 통합 및 고도화) 세부 구성기술 간 통합 시스템 구축 및 목표 성능 고도화",
                            sub_items=[
                                "핵심 구성기술({}) 통합 연동, 신뢰성·안정성 최적화 및 TRL {} 수준 시작품 완성".format(
                                    topic_preview, max_trl
                                ),
                            ],
                        )
                    )
                    stg_items.append(
                        BulletNode(
                            lead="(공인시험·실증 및 사업화 연계) 객관적 성능 검증 및 현장 적용·확산 기반 마련",
                            sub_items=[
                                "공인시험인증기관 성적서 확보 또는 수요처 실운영 환경 실증을 통한 정량적 목표치 100% 달성 검증",
                                "기술이전, 표준 제안, 설계·운영 가이드라인 마련 등 성과 실용화 및 확산 추진",
                            ],
                        )
                    )
                content_stages.append(
                    StageContentGroup(
                        stage_title="{} ({}) : 핵심기술 {} 및 TRL {} 검증".format(
                            stg_name, yr_range, "개발·기초검증" if stg_name == "1단계" else "통합·실증", max_trl
                        ),
                        items=stg_items,
                    )
                )

            patent_cnt = max(2, inp.total_budget_krw_million // 500)
            paper_cnt = max(2, inp.total_budget_krw_million // 600)
            deliverables_list = [
                "핵심 구성기술별 상세설계서, 시작품/SW 모듈 및 공인시험·실증 성능검증 보고서",
                "국내·외 핵심 특허 출원 {}건 이상(등록 {}건 이상) 및 SCI(E)급 학술논문 {}편 이상 또는 표준 기고서".format(
                    patent_cnt, max(1, patent_cnt // 2), paper_cnt
                ),
                "기술 표준안/운영 가이드라인, 연구데이터관리계획(DMP) 이행 산출물 및 최종보고서",
            ]
            report_submission = [
                "연차·단계보고서 : 연차 및 단계 종료 시 전문기관 지정 기한 내 제출(단계평가 연계)",
                "최종보고서 : 협약 종료 후 60일 이내(공인시험성적서 및 성과증빙 포함)",
            ]

        # --------------------------------------------------------------
        # 5. 연구기획(개발) 추진방법
        # --------------------------------------------------------------
        if is_planning:
            promotion_methods = [
                BulletNode(
                    lead="국내외 동향조사, 사업 추진전략 및 추진체계, 중점지원분야 도출 등을 위하여 산업계, 학계, 연구기관, 공공기관 등 다양한 기술분야별 전문가 중심으로 구성된 총괄기획위원회, 기술분과위원회 및 자문위원회를 구성하여야 함",
                    notes=[
                        "기획연구과제 수행기관 선정 후 전문가 구성에 대해서는 전문기관의 검토 및 협의를 거쳐 조정할 수 있음"
                    ],
                ),
                BulletNode(
                    lead="본 사업 연구성과의 실용화 제고를 위해 기술수요처 전문가 포함",
                    sub_items=[
                        "수요처 의견수렴 체계 마련 및 필수 협조기관 운영·활용 계획 포함",
                    ],
                    notes=["해외 타분야 정책 및 기술동향 분석을 위한 전문기관 또는 전문가 참여 가능"],
                ),
                BulletNode(
                    lead="폭넓은 의견수렴 및 사업참여 의향 확인을 위해 유관기관 간담회, 토론회, 공청회 등 실시계획 반영",
                ),
                BulletNode(
                    lead="정책적·기술적·경제적 타당성 검토결과의 객관성 확보를 위해 외부전문가(경제, 기술가치평가, 정책 등)를 통한 검증 필요",
                    notes=["기획연구 시 연구비 산정의 적정성 검토를 위해 회계전문가 등이 참여한 연구비 적정성 검토 추진(필요 시)"],
                ),
                BulletNode(
                    lead="특허 및 논문 정보 등은 {}을 이용하여 객관적 분석 실시".format(portal_ref),
                ),
                BulletNode(
                    lead="기 수행되었거나(종료과제, 중단과제 등) 현재 수행 중인 관련 연구개발과제, 기획과제 등과 중복성 검토를 통해 중복투자 배제 및 연계방안 제시",
                ),
            ]
        else:
            promotion_methods = [
                BulletNode(
                    lead="핵심기술의 체계적 개발 및 실용화 제고를 위해 {} 기반의 최적 연구추진체계 구성".format(
                        _clean_lead_text(inp.consortium_requirement or "산·학·연 컨소시엄")
                    ),
                    sub_items=[
                        "주관·공동·위탁연구개발기관 간 명확한 역할 분담 및 핵심 구성기술 간 인터페이스 관리체계 구축",
                    ],
                ),
                BulletNode(
                    lead="연구성과의 현장 적용성 및 사업화 제고를 위해 기술수요처·시험인증기관 참여 및 의견수렴 체계 마련",
                    sub_items=[
                        "개발 단계별 수요처 요구사항 반영 및 실증 테스트베드 연계 검증 실시",
                    ],
                ),
                BulletNode(
                    lead="정량적 성능지표(KPI) 달성 여부의 객관성 확보를 위해 외부 공인시험인증기관 또는 전문가 입회 평가 실시",
                ),
                BulletNode(
                    lead="특허·논문·표준 동향 및 선행과제 중복성 검토는 {}을 활용하여 객관적으로 수행".format(portal_ref),
                ),
            ]

        # --------------------------------------------------------------
        # 6. 연구개발기간 및 연구개발비
        # --------------------------------------------------------------
        period_text = "총 연구개발기간 : 총 {}개월 ({})".format(
            inp.duration_months, plan.stage_structure
        )
        budget_text = "총 정부지원연구개발비 : {:,}백만원 이내".format(
            inp.total_budget_krw_million
        )
        if is_planning:
            period_budget_notes = [
                "과제특성상(기획연구) 정부출연금을 총 연구개발비의 100%까지 지원 가능"
            ]
        else:
            period_budget_notes = [
                MATCHING_FUND_GUIDELINE,
                "연차별 정부지원연구개발비 및 연구기간은 정부 예산 사정 및 단계평가 결과에 따라 조정될 수 있음",
            ]

        # --------------------------------------------------------------
        # 7. 기 타
        # --------------------------------------------------------------
        etc_notes: List[str] = [
            "본 공모과제의 보안등급은 “{}”임".format(inp.security_grade or "일반과제"),
        ]
        if is_planning:
            etc_notes.extend(
                [
                    "본 공모과제는 실용화 및 기술료 납부 대상과제가 아님",
                    "기획과정 중 착수보고회, 검토회의, 기획현황보고 수시 실시",
                    "연구신청자는 참여기관 수 과다편성으로 인한 추진체계의 비효율성을 최대한 지양하고, 반드시 필요한 기관으로만 구성하여 연구의 효율성을 도모할 것",
                    "기획연구 착수 후 1개월 이내에 사업의 정의, 정부지원 필요성 등 추진방향, 기획전략 등을 구체화하여 착수보고회 개최",
                    "기획연구과제 수행기관 선정 후 전문가 구성에 대해서는 전문기관의 검토 및 협의를 거쳐 조정할 수 있음",
                    "연구개발비 중 연구장비·재료비, 지식재산권 출원·등록비, 과학문화활동비는 원칙적으로 계상하지 않음(다만, 일부 필요하다고 인정되는 경우에는 제한적으로 계상)",
                    "연구 수행 중 전문기관과 협의를 거쳐, 대·내외 환경 변화 등을 고려한 기획내용 변경 가능",
                ]
            )
        else:
            etc_notes.extend(
                [
                    "기술료 징수 및 연구개발성과 소유권 귀속은 「국가연구개발혁신법」 및 소관부처 관련 규정에 따름",
                    "「국가연구개발혁신법」에 따라 연구데이터관리계획(DMP)을 수립·이행하고, 연구노트 작성·관리를 준수하여야 함",
                    "연구신청자는 참여기관 수 과다편성으로 인한 추진체계의 비효율성을 최대한 지양하고, 반드시 필요한 기관으로만 구성하여 연구의 효율성을 도모할 것",
                    "연구 수행 중 전문기관과 협의를 거쳐, 대·내외 환경 변화 및 단계평가 결과를 고려한 연구내용·예산 조정 가능",
                ]
            )
            if inp.trl_end >= 6:
                etc_notes.append(
                    "최종평가 시 국가공인시험인증기관(KOLAS 등) 시험성적서 또는 수요처 현장 실증 확인서 제출 필수"
                )

        if inp.security_grade == "보안과제":
            etc_notes.append(
                "보안과제 지정에 따라 연구기관 보안관리 규정 준수, 참여연구원 보안서약서 징구 및 성과물 대외공개 사전 승인 필수"
            )

        for cond in inp.special_conditions:
            c_clean = _clean_lead_text(cond)
            if c_clean and c_clean not in etc_notes:
                etc_notes.append(c_clean)

        if rag_refs:
            rag_blob = " ".join(r.excerpt for r in rag_refs)
            if "오픈소스" in rag_blob and not any("오픈소스" in s or "공개" in s for s in etc_notes):
                etc_notes.append(
                    "[기존 RFP 참조 보강] 유사 선행 과제 기준을 반영하여 공개 SW 라이선스 검증 및 오픈소스 활용·공개 계획을 제안서에 명시할 것"
                )
            if any(k in rag_blob for k in ["IRB", "생명윤리", "임상"]) and not any(
                k in " ".join(etc_notes) for k in ["IRB", "생명윤리"]
            ):
                etc_notes.append(
                    "[기존 RFP 참조 보강] 바이오·임상 관련 선행 RFP 기준에 따라 생명윤리심의(IRB)·동물실험윤리(IACUC) 및 생물안전 규정 준수 필수"
                )

        # Keep backwards-compatible flat structures populated too
        detailed_reqs: List[RequirementItem] = []
        for idx, topic in enumerate(inp.core_research_topics, start=1):
            detailed_reqs.append(
                RequirementItem(
                    req_id="RND-{:02d}".format(idx),
                    title=_clean_lead_text(topic),
                    description="{} 설계·개발 및 목표 TRL {} 성능 검증 수행".format(
                        _clean_lead_text(topic), inp.trl_end
                    ),
                    deliverables=["{} 설계서 및 검증 보고서".format(_clean_lead_text(topic))],
                )
            )

        constraints = []
        if inp.tech_stack_or_constraints:
            constraints.append(_clean_lead_text(inp.tech_stack_or_constraints))

        return GeneratedRfp(
            rfp_code=rfp_code,
            generated_at=generated_at,
            rfp_type=inp.rfp_type or "기획연구",
            rfp_number=inp.rfp_number or "1",
            overview=overview,
            final_objective=final_objective,
            goal_sub_items=goal_sub_items,
            goal_notes=goal_notes,
            background_and_necessity={
                "필요성": necessity_blocks[0].lead,
                "정책동향": policy_trends[0].lead,
                "국내외 연구동향": research_trends[0].lead,
                "시장동향": market_trends[0].lead,
            },
            necessity_blocks=necessity_blocks,
            policy_trends=policy_trends,
            research_trends=research_trends,
            market_trends=market_trends,
            scope_notice=scope_notice,
            scope_groups=scope_groups,
            strategy_blocks=strategy_blocks,
            stage_objectives=[s.stage_title for s in content_stages],
            content_stages=content_stages,
            detailed_requirements=detailed_reqs,
            technical_constraints=constraints,
            deliverables_list=deliverables_list,
            report_submission=report_submission,
            promotion_methods=promotion_methods,
            period_text=period_text,
            budget_text=budget_text,
            period_budget_notes=period_budget_notes,
            kpi_table=plan.kpi_skeleton,
            output_targets=deliverables_list,
            governance_and_eligibility=governance,
            yearly_budget_plan=plan.yearly_plans,
            evaluation_criteria=plan.evaluation_criteria,
            utilization_and_impact={
                "기대효과 및 활용방안": "{} 분야 핵심기술 자립화 및 실용화·제도화 연계를 통한 산업 경쟁력 제고".format(
                    inp.tech_field
                )
            },
            special_notes=etc_notes,
        )

    # ------------------------------------------------------------------
    # Stage 4: Reviewer / Critic (Consistency + Official RFP Tone Audit)
    # ------------------------------------------------------------------
    def _stage4_review_and_refine(
        self,
        inp: RfpCoreInput,
        plan: RfpPlan,
        rfp: GeneratedRfp,
        rag_references: Optional[List[RagReferenceItem]] = None,
        web_research: Optional[WebResearchReport] = None,
    ) -> Tuple[GeneratedRfp, ReviewReport]:
        rag_refs = rag_references or []
        web_rep = web_research or WebResearchReport()
        passed_checks: List[str] = []
        issues: List[ReviewIssue] = []

        if rag_refs:
            src_names: List[str] = []
            cats_used: List[str] = []
            for r in rag_refs:
                if r.source_file not in src_names:
                    src_names.append(r.source_file)
                lbl = CATEGORY_LABELS.get(r.doc_category, r.doc_category)
                if lbl not in cats_used:
                    cats_used.append(lbl)
            passed_checks.append(
                "내부 지식베이스 RAG 참조 반영 확인 ({}개 청크 / 분류: {} / 출처: {})".format(
                    len(rag_refs), ", ".join(cats_used), ", ".join(src_names[:3])
                )
            )

        if web_rep.enabled:
            if web_rep.findings:
                passed_checks.append(
                    "실시간 웹 리서치 근거 반영 확인 ({} backend / {}건 수집·출처 표기)".format(
                        web_rep.backend_used, len(web_rep.findings)
                    )
                )
            elif web_rep.warnings:
                issues.append(
                    ReviewIssue(
                        severity="INFO",
                        section="실시간 웹 리서치",
                        message="실시간 웹 검색에서 일부 경고가 발생함: {}".format("; ".join(web_rep.warnings[:2])),
                        auto_fixed=False,
                    )
                )

        # Check 1: Official RFP Tone check (no polite endings like ~합니다/~입니다)
        full_text_chunks = [rfp.final_objective] + rfp.goal_sub_items + rfp.special_notes
        for b in rfp.necessity_blocks + rfp.policy_trends + rfp.research_trends + rfp.market_trends + rfp.promotion_methods:
            full_text_chunks.append(b.lead)
            full_text_chunks.extend(b.sub_items)
        joined_text = " ".join(full_text_chunks)
        polite_hits = [p for p in POLITE_ENDING_PATTERNS if p in joined_text]
        if not polite_hits:
            passed_checks.append("공식 정부 R&D RFP 개조식·공문서 어투 준수 확인 (경어체 미검출)")
        else:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    section="문체/어투 검증",
                    message="공고 RFP에 부적합한 경어체({})가 검출되었습니다. 명사형/개조식 종결로 수정을 권장합니다.".format(
                        ", ".join(polite_hits)
                    ),
                    auto_fixed=False,
                )
            )

        # Check 2: Evaluation criteria sum == 100
        weight_sum = sum(c.weight for c in rfp.evaluation_criteria)
        if weight_sum == 100:
            passed_checks.append("선정평가 배점 합계 검증 통과 (총 100점)")
        else:
            diff = 100 - weight_sum
            if rfp.evaluation_criteria:
                rfp.evaluation_criteria[0].weight += diff
            issues.append(
                ReviewIssue(
                    severity="ERROR",
                    section="선정평가 기준",
                    message="배점 합계가 {}점으로 100점이 아니어서 자동 보정함".format(weight_sum),
                    auto_fixed=True,
                )
            )

        # Check 3: Yearly budget sum == total_budget_krw_million
        budget_sum = sum(y.budget_krw_million for y in rfp.yearly_budget_plan)
        if budget_sum == inp.total_budget_krw_million:
            passed_checks.append(
                "연차별 정부지원연구개발비 합계 일치 검증 통과 ({:,}백만원)".format(budget_sum)
            )
        else:
            diff = inp.total_budget_krw_million - budget_sum
            if rfp.yearly_budget_plan:
                rfp.yearly_budget_plan[-1].budget_krw_million += diff
            issues.append(
                ReviewIssue(
                    severity="ERROR",
                    section="연차별 예산 배분",
                    message="연차별 예산 합계 불일치를 마지막 연차에 자동 보정함",
                    auto_fixed=True,
                )
            )

        # Check 4: Core research topics coverage in scope_groups
        scope_blob = " ".join(
            it.lead + " " + " ".join(it.sub_items)
            for grp in rfp.scope_groups
            for it in grp.items
        )
        missing_topics = [t for t in inp.core_research_topics if t[:8] not in scope_blob]
        if not missing_topics:
            passed_checks.append(
                "입력된 핵심 연구개발 내용 {}건 연구범위 전수 반영 확인".format(
                    len(inp.core_research_topics)
                )
            )
        else:
            if not rfp.scope_groups:
                rfp.scope_groups.append(ScopeGroup(group_title="기술의 범위", items=[]))
            for mt in missing_topics:
                rfp.scope_groups[0].items.append(
                    BulletNode(
                        lead=_clean_lead_text(mt),
                        sub_items=["핵심 기술 설계·개발 및 정량적 성능 검증 수행"],
                    )
                )
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    section="3. 연구범위",
                    message="누락된 핵심 연구주제 {}건을 연구범위에 자동 보강함".format(len(missing_topics)),
                    auto_fixed=True,
                )
            )

        # Check 5: Vague expressions scan in KPIs & Goal
        kpi_blob = rfp.final_objective + " " + " ".join(
            k.metric_name + " " + k.final_target for k in rfp.kpi_table
        )
        vague_hits = [expr for expr in VAGUE_EXPRESSIONS if expr in kpi_blob]
        if not vague_hits:
            passed_checks.append("목표 및 핵심 성능지표(KPI) 정량성 검사 통과")
        else:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    section="핵심 성능지표(KPI)",
                    message="모호한 표현({}) 포함 — 공고 확정 전 정량 수치로 치환 권장".format(
                        ", ".join(vague_hits)
                    ),
                    auto_fixed=False,
                )
            )

        # Check 6: Unspecified KPI reminder
        if not inp.target_kpis:
            issues.append(
                ReviewIssue(
                    severity="INFO",
                    section="핵심 성능지표(KPI)",
                    message="선택 항목 '핵심 정량적 성과목표(target_kpis)' 미입력으로 표준 초안 구성됨 — 구체 수치 보완 권장",
                    auto_fixed=False,
                )
            )

        reviewer_summary = (
            "공식 국가 R&D [{}형] 7대 섹션 양식 및 개조식 공문서 어투에 맞춰 목표·필요성·동향·범위({}건)·내용·추진방법·예산({:,}백만원)·기타 조항이 일관되게 작성됨."
        ).format(
            rfp.rfp_type,
            len(inp.core_research_topics),
            inp.total_budget_krw_million,
        )

        # Optional LLM critique enhancement in LLM mode
        if self.llm.is_llm_enabled:
            try:
                critique = self.llm.generate_json(
                    system_prompt=SYSTEM_PROMPT_NATIONAL_RND,
                    user_prompt=build_reviewer_prompt(
                        rfp_dict=rfp.to_dict(),
                        rule_issues=[asdict(i) for i in issues],
                    ),
                )
                if critique.get("reviewer_summary"):
                    reviewer_summary = _clean_lead_text(str(critique["reviewer_summary"]))
                refined_obj = str(critique.get("refined_final_objective") or "").strip()
                if refined_obj:
                    rfp.final_objective = _clean_lead_text(refined_obj)
                for extra in critique.get("additional_issues", []) or []:
                    if isinstance(extra, dict) and extra.get("message"):
                        issues.append(
                            ReviewIssue(
                                severity=str(extra.get("severity") or "INFO"),
                                section=str(extra.get("section") or "종합검토"),
                                message=_clean_lead_text(str(extra.get("message"))),
                                auto_fixed=False,
                            )
                        )
            except Exception:
                pass

        penalty = 0
        for iss in issues:
            if iss.severity == "ERROR" and not iss.auto_fixed:
                penalty += 15
            elif iss.severity == "WARNING" and not iss.auto_fixed:
                penalty += 6
            elif iss.severity == "INFO":
                penalty += 2
        quality_score = max(60, min(100, 100 - penalty))

        return rfp, ReviewReport(
            quality_score=quality_score,
            passed_checks=passed_checks,
            issues=issues,
            reviewer_summary=reviewer_summary,
        )
