# 국가 R&D RFP 작성 AI 에이전트 (RAG + 실시간 웹 리서치)

핵심 구성 요소(필수 항목 + 선택 항목)를 입력하면 **공식 국가 R&D 7대 섹션 양식과 공문서 개조식 어투**에 맞춰 과제제안요구서(RFP) 초안, 실시간 웹 리서치 근거, 내부 지식베이스 RAG 참조 결과, 자가검증 리포트를 생성하는 Python AI 에이전트입니다.

## 주요 기능

1. **공식 국가 R&D 7대 섹션 박스 양식 및 공문서 어투**
   - `1. 연구기획(개발) 목표` → `2. 필요성 및 동향(□ 필요성 / □ 정책동향 / □ 국내외 연구동향 / □ 시장동향)` → `3. 범위` → `4. 내용(□ 1~3단계 / □ 주요 산출물 / □ 보고서 제출)` → `5. 추진방법` → `6. 연구개발기간 및 연구개발비` → `7. 기 타`
   - 계층 기호(`□` → `○` → `-` → `*`/`※` → `☞`) 및 개조식 어투(`~ 기획 / ~ 확보 / ~ 필요 / ~ 구성하여야 함 / ~ 도모할 것`) 자동 적용 및 경어체 혼입 자가검증
   - **기획연구형**과 **기술개발(본사업)형** 양식 자동 판별 및 수동 선택 지원
2. **3종 카테고리 내부 지식베이스 RAG (PDF · HWP · HWPX · DOCX · MD · TXT)**
   - `knowledge_base/rfps/`: 기존 보유 RFP (어투·추진방법·특기사항 참조)
   - `knowledge_base/trends/`: 내부 동향 보고서 (시장 통계·기술동향 근거 자동 반영)
   - `knowledge_base/policies/`: 정책·상위계획 자료 (정부 계획·법령 근거 자동 반영)
   - `.hwp`(HWP 5.0 OLE), `.hwpx`, `.docx` 추가 설치 없이 파싱 + 한국어 하이브리드 검색(BM25 + 문자 3-gram TF-IDF) + 증분 인덱스 캐시
3. **실시간 웹 리서치 (Research Agent / Grounding)**
   - `GEMINI_API_KEY` 설정 시 **Gemini Google Search Grounding** 우선 사용
   - `TAVILY_API_KEY` 설정 시 **Tavily Search API** 지원
   - API 키 미설정 시 무료 **공개 웹 리서치(Google News RSS + Crossref 학술 DB)** 자동 동작
4. **로컬 웹 UI & CLI & 다중 포맷 내보내기**
   - 추가 설치 없이 실행되는 로컬 웹 UI (`http://127.0.0.1:8000`)에서 파일 분류별 업로드, 공식 양식 미리보기, PDF 인쇄, Markdown(`.md`)·HTML(`.html`)·JSON(`.json`)·선택적 Word(`.docx`) 출력 지원

## 빠른 시작

### 1) API 키 설정 (선택)
`.env.example`을 `.env`로 복사한 뒤 원하는 키를 입력합니다. API 키가 없어도 로컬 엔진 + 공개 웹 리서치 모드로 바로 동작합니다.

```env
GEMINI_API_KEY=
# OPENAI_API_KEY=
# TAVILY_API_KEY=
```

### 2) 로컬 웹 UI 실행
```bash
python run_web.py --port 8000
```
브라우저에서 `http://127.0.0.1:8000`에 접속합니다.

### 3) CLI 실행
```bash
# 지식베이스(rfps / trends / policies) 인덱싱 확인
python run_cli.py --index-only

# 샘플 입력 + 실시간 웹 리서치 + 3분류 RAG로 RFP 생성
python run_cli.py --input examples/smart_road_planning.json --web-search auto --output-dir output --stem smart_road_rfp

# 대화형 CLI 입력
python run_cli.py --interactive
```

### 4) 테스트 실행
```bash
python -m pytest -v
```

## 프로젝트 구조
```text
national-rnd-rfp-agent/
├── rfp_agent/
│   ├── schemas.py           # 필수/선택 핵심 구성 요소, 공식 7대 섹션 RFP 및 리서치 스키마
│   ├── domain_knowledge.py  # TRL 정의, 국가연구개발혁신법 매칭 기준, 부처/유형 추론, 어투 규칙
│   ├── document_loader.py   # PDF / HWP(OLE) / HWPX / DOCX / MD / TXT 텍스트 추출기
│   ├── rag.py               # 3종 카테고리(RFP·동향·정책) 한국어 하이브리드 RAG 엔진
│   ├── researcher.py        # 실시간 웹 리서치 (Gemini Grounding / Tavily / 공개 뉴스·학술)
│   ├── llm_client.py        # Gemini / OpenAI (SDK·REST) + 로컬 엔진 통합 클라이언트
│   ├── prompts.py           # 공식 국가 R&D RFP 어투·구조 프롬프트
│   ├── agent.py             # 멀티스텝 AI 에이전트 파이프라인 (진단→리서치/RAG→기획→작성→검증)
│   ├── exporter.py          # 공식 박스형 HTML(PDF 인쇄용), Markdown, JSON, DOCX 출력기
│   ├── cli.py               # CLI 인터페이스
│   └── web.py               # 표준 라이브러리 기반 로컬 웹 UI
├── knowledge_base/
│   ├── rfps/                # 기존 보유 RFP 문서
│   ├── trends/              # 내부 동향 보고서
│   └── policies/            # 정책·상위계획 자료
├── examples/                # 샘플 입력 JSON (국토교통 기획연구, AI 반도체, 첨단바이오)
└── tests/                   # pytest 자동 검증 테스트 (12 tests)
```
