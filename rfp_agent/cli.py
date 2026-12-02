"""Command-line interface for the National R&D RFP AI Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .agent import NationalRndRfpAgent
from .exporter import save_all_outputs
from .rag import CATEGORY_LABELS, NationalRndRagStore
from .schemas import RfpCoreInput

DEFAULT_RAG_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def _prompt_required(label: str) -> str:
    while True:
        val = input("  [필수] {}: ".format(label)).strip()
        if val:
            return val
        print("    -> 필수 항목입니다. 값을 입력해 주세요.")


def _prompt_int(label: str, min_v: int, max_v: int) -> int:
    while True:
        raw = input("  [필수] {} ({}~{}): ".format(label, min_v, max_v)).strip()
        try:
            num = int(raw)
            if min_v <= num <= max_v:
                return num
        except ValueError:
            pass
        print("    -> {}~{} 사이의 정수를 입력해 주세요.".format(min_v, max_v))


def _prompt_multiline(label: str, required: bool = False) -> List[str]:
    tag = "필수" if required else "선택"
    print("  [{}] {} (한 줄에 하나씩 입력, 빈 줄 입력 시 종료):".format(tag, label))
    while True:
        items: List[str] = []
        while True:
            line = input("    > ").strip()
            if not line:
                break
            items.append(line)
        if items or not required:
            return items
        print("    -> 최소 1개 이상 입력해 주세요.")


def collect_interactive_input() -> RfpCoreInput:
    """Interactively ask the user for Required & Optional National R&D core components."""
    print("\n============================================================")
    print("  국가 R&D RFP 작성 AI 에이전트 — 대화형 핵심 구성 요소 입력")
    print("============================================================\n")

    print("[1/2] 필수 항목 입력")
    project_title = _prompt_required("과제명(품목명)")
    program_name = _prompt_required("사업명(내역사업명)")
    tech_field = _prompt_required("기술분류(대상 분야, 예: AI 반도체, 첨단바이오)")
    background = _prompt_required("연구개발 배경 및 최종 목적")
    topics = _prompt_multiline("핵심 연구개발 내용 목록", required=True)
    budget = _prompt_int("총 정부지원연구개발비(백만원 단위, 예: 30억 -> 3000)", 10, 500000)
    duration = _prompt_int("총 연구개발기간(개월 단위, 예: 3년 -> 36)", 6, 120)
    trl_start = _prompt_int("시작 TRL", 1, 9)
    trl_end = _prompt_int("목표 TRL", trl_start, 9)

    print("\n[2/2] 선택 항목 입력 (건너뛰려면 Enter -> 에이전트가 국가 R&D 표준값으로 보완)")
    support_type = input("  [선택] 지원유형 (지정공모 / 품목지정 / 자유공모): ").strip() or None
    ministry = input("  [선택] 소관부처 / 전문기관 (예: 과기정통부 / IITP): ").strip() or None
    target_kpis = _prompt_multiline("핵심 정량적 성과목표(KPI) 초안", required=False)
    stage_structure = input("  [선택] 단계 구성 (예: 1단계(24개월) + 2단계(12개월)): ").strip() or None
    consortium = input("  [선택] 추진체계 및 신청자격 요건: ").strip() or None
    security_grade = input("  [선택] 보안등급 (일반과제 / 보안과제): ").strip() or None
    tech_constraints = input("  [선택] 기술적 제약조건 / 표준·인프라 요건: ").strip() or None
    special_conditions = _prompt_multiline("특기사항 (공인시험, 실증, DMP, 기술료 등)", required=False)
    eval_focus = input("  [선택] 선정평가 중점 고려사항: ").strip() or None

    return RfpCoreInput(
        project_title=project_title,
        program_name=program_name,
        tech_field=tech_field,
        background_and_purpose=background,
        core_research_topics=topics,
        total_budget_krw_million=budget,
        duration_months=duration,
        trl_start=trl_start,
        trl_end=trl_end,
        support_type=support_type,
        ministry_or_agency=ministry,
        target_kpis=target_kpis,
        stage_structure=stage_structure,
        consortium_requirement=consortium,
        security_grade=security_grade,
        tech_stack_or_constraints=tech_constraints,
        special_conditions=special_conditions,
        evaluation_focus=eval_focus,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="국가 R&D 핵심 구성 요소 기반 RFP 자동 작성 AI 에이전트"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        help="핵심 구성 요소가 담긴 JSON 파일 경로 (미지정 시 --interactive 실행)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="터미널에서 필수/선택 항목을 대화형으로 입력",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "local"],
        default="auto",
        help="LLM 공급자 선택 (기본값: auto — API 키 없으면 local 엔진 자동 실행)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="사용할 LLM 모델명 (예: gemini-2.5-flash, gpt-4o-mini)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="output",
        help="생성된 RFP 저장 폴더 (기본값: output)",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default="national_rnd_rfp",
        help="출력 파일 기본 이름 (기본값: national_rnd_rfp)",
    )
    parser.add_argument(
        "--rag-dir",
        type=str,
        default=None,
        help="참조할 지식베이스 폴더 경로 (rfps/trends/policies 자동 분류). 미지정 시 knowledge_base 자동 탐색",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="내부 지식베이스 RAG 참조 비활성화",
    )
    parser.add_argument(
        "--rag-top-k",
        type=int,
        default=6,
        help="RAG 검색 시 참조할 최대 청크 수 (기본값: 6)",
    )
    parser.add_argument(
        "--web-search",
        choices=["off", "auto", "gemini_grounding", "tavily", "open_web"],
        default="off",
        help="실시간 웹 리서치 모드 (기본값: off / auto=Gemini Grounding→Tavily→공개 뉴스·학술)",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="RFP 생성 없이 지정된 RAG 폴더만 인덱싱하고 통계 출력",
    )

    args = parser.parse_args(argv)

    # Resolve RAG directory
    rag_store: Optional[NationalRndRagStore] = None
    if not args.no_rag:
        target_rag_dir = Path(args.rag_dir) if args.rag_dir else DEFAULT_RAG_DIR
        if target_rag_dir.is_dir():
            rag_store = NationalRndRagStore()
            cache_path = (
                target_rag_dir / "index.json"
                if any((target_rag_dir / sub).is_dir() for sub in ("rfps", "trends", "policies"))
                else target_rag_dir.parent / "index.json"
            )
            stats = rag_store.index_directory(target_rag_dir, index_cache_path=cache_path)
            if args.index_only:
                summ = rag_store.summary()
                print("\n[RAG 지식베이스 인덱싱 완료]")
                print("- 폴더      : {}".format(stats["directory"]))
                print("- 문서 수   : {}개 (신규 인덱싱 {}개)".format(stats["total_files"], stats["newly_indexed"]))
                print("- 분류별    : 기존 RFP {} / 동향 보고서 {} / 정책 자료 {}".format(
                    summ["category_counts"].get("rfp", 0),
                    summ["category_counts"].get("trend", 0),
                    summ["category_counts"].get("policy", 0),
                ))
                print("- 청크 수   : {}개".format(stats["total_chunks"]))
                if stats["warnings"]:
                    print("- 파싱 경고 :")
                    for w in stats["warnings"]:
                        print("    * {}".format(w))
                return 0
        elif args.index_only:
            print("오류: RAG 폴더를 찾을 수 없습니다 -> {}".format(target_rag_dir), file=sys.stderr)
            return 1

    if args.input:
        input_path = Path(args.input)
        if not input_path.is_file():
            print("오류: 입력 파일을 찾을 수 없습니다 -> {}".format(input_path), file=sys.stderr)
            return 1
        raw_data = json.loads(input_path.read_text(encoding="utf-8"))
        core_input = RfpCoreInput.from_dict(raw_data)
    else:
        core_input = collect_interactive_input()

    try:
        agent = NationalRndRfpAgent(
            provider=args.provider,
            model=args.model,
            rag_store=rag_store,
            rag_top_k=args.rag_top_k,
            web_search_backend=args.web_search,
        )
        result = agent.run(core_input)
    except Exception as exc:
        print("오류: RFP 생성 중 문제가 발생했습니다:\n{}".format(exc), file=sys.stderr)
        return 1

    saved = save_all_outputs(result, Path(args.output_dir), stem=args.stem)

    print("\n============================================================")
    print("  국가 R&D RFP 생성 완료!")
    print("============================================================")
    print("- 실행 모드 : {} ({})".format(result.mode_used, result.model_name))
    print("- 과제명    : {}".format(result.normalized_input.project_title))
    print("- 품질 점수 : {} / 100점".format(result.review.quality_score))
    print("- 총평      : {}".format(result.review.reviewer_summary))
    if result.web_research.enabled:
        print("\n[실시간 웹 리서치 ({}) — {}건]".format(
            result.web_research.backend_used, len(result.web_research.findings)
        ))
        for idx, f in enumerate(result.web_research.findings, start=1):
            print("  {}. [{} / {}] {} ({})".format(idx, f.category, f.region, f.title, f.source_name))
    if result.rag_references:
        print("\n[내부 지식베이스 RAG 참조 {}건]".format(len(result.rag_references)))
        for idx, ref in enumerate(result.rag_references, start=1):
            print("  {}. [{} | {}] {} (유사도 {:.3f})".format(
                idx,
                CATEGORY_LABELS.get(ref.doc_category, ref.doc_category),
                ref.source_file,
                ref.section_title,
                ref.score,
            ))
    if result.intake_analysis.clarifying_questions:
        print("\n[기획 담당자 추가 확인 권장 질문 {}건]".format(len(result.intake_analysis.clarifying_questions)))
        for q in result.intake_analysis.clarifying_questions:
            print("  * [{}] {}".format(q.priority, q.question))
    print("\n[저장된 파일]")
    for fmt, path in saved.items():
        print("  - {:<8}: {}".format(fmt.upper(), path))
    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
