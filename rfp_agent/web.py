"""Zero-dependency local Web UI for the National R&D RFP AI Agent (Categorized RAG + Live Web Research)."""

from __future__ import annotations

import argparse
import base64
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

from .agent import NationalRndRfpAgent
from .document_loader import SUPPORTED_EXTENSIONS
from .exporter import render_html, render_markdown
from .rag import CATEGORY_FOLDERS, CATEGORY_LABELS, NationalRndRagStore
from .schemas import RfpCoreInput


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"
KB_ROOT = PROJECT_ROOT / "knowledge_base"
KB_INDEX_PATH = KB_ROOT / "index.json"

_RAG_STORE = NationalRndRagStore()


def _ensure_kb_dirs() -> None:
    for folder in CATEGORY_FOLDERS.values():
        (KB_ROOT / folder).mkdir(parents=True, exist_ok=True)


def _refresh_rag_store() -> Dict[str, Any]:
    _ensure_kb_dirs()
    stats = _RAG_STORE.index_directory(KB_ROOT, index_cache_path=KB_INDEX_PATH)
    summary = _RAG_STORE.summary()
    summary["stats"] = stats
    summary["kb_root"] = str(KB_ROOT)
    return summary


def _load_examples() -> Dict[str, Any]:
    examples: Dict[str, Any] = {}
    if EXAMPLES_DIR.is_dir():
        for p in sorted(EXAMPLES_DIR.glob("*.json")):
            try:
                examples[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return examples


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip()
    return cleaned or "uploaded_doc.txt"


INDEX_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>국가 R&amp;D RFP 작성 AI 에이전트 (RAG + 웹 리서치)</title>
<style>
  :root {
    --primary: #1e3a8a;
    --accent: #2563eb;
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #64748b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; background: var(--bg); color: var(--text); }
  header { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 18px 26px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 20px; }
  header p { margin: 4px 0 0 0; font-size: 13px; opacity: 0.85; }
  .preset-bar { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn { border: none; border-radius: 6px; padding: 8px 13px; font-size: 13px; cursor: pointer; font-weight: 600; }
  .btn-sm { padding: 5px 9px; font-size: 12px; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover { background: #1d4ed8; }
  .btn-secondary { background: #e2e8f0; color: #0f172a; }
  .btn-secondary:hover { background: #cbd5e1; }
  .btn-danger { background: #fee2e2; color: #991b1b; }
  .btn-danger:hover { background: #fecaca; }
  .btn-outline { background: rgba(255,255,255,0.14); color: #fff; border: 1px solid rgba(255,255,255,0.35); }
  .btn-outline:hover { background: rgba(255,255,255,0.24); }
  .layout { display: grid; grid-template-columns: 500px 1fr; gap: 18px; padding: 18px; max-width: 1580px; margin: 0 auto; }
  @media (max-width: 1080px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  .section-title { font-size: 14.5px; font-weight: 700; color: var(--primary); margin: 0 0 10px 0; padding-bottom: 6px; border-bottom: 2px solid #e2e8f0; display: flex; align-items: center; gap: 6px; }
  .badge-req { background: #dc2626; color: #fff; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
  .badge-opt { background: #475569; color: #fff; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
  .badge-rag { background: #047857; color: #fff; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
  .badge-web { background: #0369a1; color: #fff; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
  .cat-tag { display: inline-block; font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 4px; margin-right: 4px; }
  .cat-rfp { background: #dbeafe; color: #1e40af; }
  .cat-trend { background: #fef3c7; color: #92400e; }
  .cat-policy { background: #ede9fe; color: #5b21b6; }
  label { display: block; font-size: 12px; font-weight: 600; margin: 9px 0 4px 0; color: #334155; }
  input, textarea, select { width: 100%; padding: 7px 9px; border: 1px solid var(--border); border-radius: 6px; font-family: inherit; font-size: 13px; }
  input[type="checkbox"] { width: auto; }
  textarea { resize: vertical; min-height: 60px; }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .rag-box { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 12px; margin-top: 14px; }
  .web-box { background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 8px; padding: 12px; margin-top: 12px; }
  .rag-files { margin: 8px 0 0 0; padding: 0; list-style: none; max-height: 155px; overflow-y: auto; font-size: 12px; }
  .rag-files li { display: flex; justify-content: space-between; align-items: center; padding: 4px 6px; border-bottom: 1px solid #dcfce7; gap: 8px; }
  .tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 14px; flex-wrap: wrap; }
  .tab { padding: 8px 14px; cursor: pointer; font-size: 13px; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; }
  .tab.active { color: var(--primary); border-bottom-color: var(--primary); }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .score-box { display: flex; align-items: center; gap: 16px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; }
  .score-num { font-size: 28px; font-weight: 800; color: var(--primary); }
  .ref-card { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #047857; border-radius: 6px; padding: 10px 12px; margin-bottom: 9px; font-size: 12.5px; }
  .web-card { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #0369a1; border-radius: 6px; padding: 10px 12px; margin-bottom: 9px; font-size: 12.5px; }
  iframe#previewFrame { width: 100%; height: 820px; border: 1px solid var(--border); border-radius: 6px; background: #fff; }
  pre#mdOutput { background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 6px; overflow: auto; max-height: 820px; font-size: 12px; white-space: pre-wrap; }
  .status { font-size: 13px; color: var(--muted); margin-top: 8px; }
  .error-box { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; padding: 10px 12px; border-radius: 6px; font-size: 13px; margin-top: 10px; display: none; white-space: pre-wrap; }
  .audit-list { margin: 6px 0 14px 18px; font-size: 13px; line-height: 1.6; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
</style>
</head>
<body>
  <header>
    <div>
      <h1>국가 R&amp;D RFP 작성 AI 에이전트 (RAG + 실시간 웹 리서치)</h1>
      <p>핵심 구성 요소 + 내부 지식베이스(기존 RFP·동향 보고서·정책 자료) + 실시간 웹 검색 근거를 결합해 공식 RFP를 작성합니다.</p>
    </div>
    <div class="preset-bar">
      <button type="button" class="btn btn-outline" onclick="loadPreset('smart_road_planning')">예시 1: 국토교통 기획연구(공식)</button>
      <button type="button" class="btn btn-outline" onclick="loadPreset('ai_semiconductor')">예시 2: AI 반도체(기술개발)</button>
      <button type="button" class="btn btn-outline" onclick="loadPreset('smart_bio_minimal')">예시 3: 첨단바이오(필수만)</button>
    </div>
  </header>

  <main class="layout">
    <form id="rfpForm" class="card" onsubmit="submitForm(event)">
      <div class="section-title"><span class="badge-req">필수</span> 핵심 구성 요소</div>

      <label>과제명 (품목명)</label>
      <input id="project_title" required placeholder="예: LLM과 모듈형 장비를 결합한 지능형 도로관리 시스템 기획">

      <div class="row-2">
        <div>
          <label>사업명 (내역사업명)</label>
          <input id="program_name" required placeholder="예: 국토교통과학기술 연구개발 기획사업">
        </div>
        <div>
          <label>기술분류 (대상 분야)</label>
          <input id="tech_field" required placeholder="예: 국토교통 / 스마트 도로관리·AI">
        </div>
      </div>

      <label>연구개발 배경 및 최종 목적</label>
      <textarea id="background_and_purpose" required placeholder="추진 필요성 및 해결하고자 하는 핵심 기술·산업 문제를 입력하세요."></textarea>

      <label>핵심 연구개발 내용 목록 (한 줄에 1개씩 입력)</label>
      <textarea id="core_research_topics" required></textarea>

      <div class="row-2">
        <div>
          <label>총 정부지원연구개발비 (백만원)</label>
          <input id="total_budget_krw_million" type="number" min="10" required value="80">
        </div>
        <div>
          <label>총 연구개발기간 (개월)</label>
          <input id="duration_months" type="number" min="3" max="120" required value="8">
        </div>
      </div>

      <div class="row-2">
        <div>
          <label>시작 TRL (1~9)</label>
          <input id="trl_start" type="number" min="1" max="9" required value="3">
        </div>
        <div>
          <label>목표 TRL (1~9)</label>
          <input id="trl_end" type="number" min="1" max="9" required value="7">
        </div>
      </div>

      <div class="section-title" style="margin-top:16px;"><span class="badge-opt">선택</span> 세부 요건 (비워두면 자동 보완)</div>

      <div class="row-2">
        <div>
          <label>RFP 양식 유형</label>
          <select id="rfp_type">
            <option value="">자동 판별 (제목·기간·예산 기준)</option>
            <option value="기획연구">기획연구형 (1. 연구기획 목표~7. 기 타)</option>
            <option value="기술개발">기술개발형 (1. 연구개발 목표~7. 기 타)</option>
          </select>
        </div>
        <div>
          <label>공고 연번</label>
          <input id="rfp_number" placeholder="예: 1" value="1">
        </div>
      </div>

      <div class="row-2">
        <div>
          <label>지원유형</label>
          <select id="support_type">
            <option value="">자동 추천</option>
            <option value="지정공모">지정공모</option>
            <option value="품목지정">품목지정</option>
            <option value="자유공모">자유공모</option>
          </select>
        </div>
        <div>
          <label>보안등급</label>
          <select id="security_grade">
            <option value="">자동 설정(일반과제)</option>
            <option value="일반과제">일반과제</option>
            <option value="보안과제">보안과제</option>
          </select>
        </div>
      </div>

      <div class="row-2">
        <div>
          <label>소관부처 / 전문기관</label>
          <input id="ministry_or_agency" placeholder="비워두면 기술분야 기반 추천">
        </div>
        <div>
          <label>단계 구성</label>
          <input id="stage_structure" placeholder="예: 1단계(24개월) + 2단계(12개월)">
        </div>
      </div>

      <label>핵심 정량적 성과목표(KPI) 초안 (한 줄에 1개씩)</label>
      <textarea id="target_kpis"></textarea>

      <label>추진체계 및 신청자격 요건</label>
      <input id="consortium_requirement">

      <label>기술적 제약조건 / 표준·인프라 요건</label>
      <input id="tech_stack_or_constraints">

      <label>특기사항 (한 줄에 1개씩)</label>
      <textarea id="special_conditions"></textarea>

      <label>선정평가 중점 고려사항</label>
      <input id="evaluation_focus">

      <!-- Categorized RAG Knowledge Base Panel -->
      <div class="rag-box">
        <div class="section-title" style="border-bottom-color:#bbf7d0; margin-bottom:8px;">
          <span class="badge-rag">RAG</span> 내부 지식베이스 (기존 RFP · 동향 보고서 · 정책 자료)
        </div>
        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; font-size:12px;">
          <label style="margin:0; display:flex; align-items:center; gap:6px; cursor:pointer;">
            <input type="checkbox" id="use_rag" checked> 내부 지식베이스 RAG 사용
          </label>
          <div style="display:flex; align-items:center; gap:6px;">
            <span>Top-K:</span>
            <input type="number" id="rag_top_k" value="6" min="1" max="15" style="width:56px; padding:4px 6px;">
          </div>
        </div>
        <div class="row-2" style="margin-top:8px;">
          <div>
            <label style="margin-top:0;">업로드 문서 분류</label>
            <select id="ragUploadCategory">
              <option value="rfp">기존 RFP (양식·특기사항 참조)</option>
              <option value="trend">내부 동향 보고서 (연구·시장동향 근거)</option>
              <option value="policy">정책·상위계획 자료 (정책동향 근거)</option>
            </select>
          </div>
          <div>
            <label style="margin-top:0;">파일 선택 (PDF·HWP·HWPX·DOCX·MD)</label>
            <input type="file" id="ragFileInput" accept=".pdf,.hwp,.hwpx,.docx,.md,.txt" multiple style="font-size:11.5px; padding:5px;">
          </div>
        </div>
        <div style="display:flex; gap:6px; margin-top:8px;">
          <button type="button" class="btn btn-secondary btn-sm" onclick="uploadRagFiles()">분류별 업로드 및 인덱싱</button>
          <button type="button" class="btn btn-secondary btn-sm" onclick="reindexRag()">전체 재인덱싱</button>
        </div>
        <div id="ragStatus" style="font-size:12px; color:#166534; margin-top:6px;">지식베이스 로딩 중...</div>
        <ul id="ragFileList" class="rag-files"></ul>
      </div>

      <!-- Live Web Research Panel -->
      <div class="web-box">
        <div class="section-title" style="border-bottom-color:#bae6fd; margin-bottom:8px;">
          <span class="badge-web">WEB</span> 실시간 웹 리서치 (Research Agent / Grounding)
        </div>
        <div class="row-2">
          <div>
            <label style="margin-top:0;">웹 리서치 엔진</label>
            <select id="web_search_backend">
              <option value="auto" selected>자동 (Gemini Grounding → Tavily → 공개 뉴스·학술)</option>
              <option value="open_web">공개 웹 리서치 (Google News RSS + Crossref 학술)</option>
              <option value="gemini_grounding">Gemini Google Search Grounding (API 키 필요)</option>
              <option value="tavily">Tavily 검색 API (TAVILY_API_KEY 필요)</option>
              <option value="off">사용 안 함 (오프라인 전용)</option>
            </select>
          </div>
          <div>
            <label style="margin-top:0;">수집 근거 최대 건수</label>
            <input type="number" id="web_search_max_findings" value="6" min="2" max="12">
          </div>
        </div>
        <div style="font-size:11.5px; color:#0369a1; margin-top:6px;">
          활성화 시 최신 국내외 정책·연구·시장 근거와 출처(매체·저널·URL)를 실시간 조회하여 ‘2. 필요성 및 동향’에 반영합니다.
        </div>
      </div>

      <div class="row-2" style="margin-top:14px;">
        <div>
          <label>작성 에이전트 실행 모드</label>
          <select id="provider">
            <option value="auto">자동 (API 키 있으면 LLM, 없으면 로컬)</option>
            <option value="local">로컬 오프라인 엔진</option>
            <option value="gemini">Gemini API (GEMINI_API_KEY 필요)</option>
            <option value="openai">OpenAI API (OPENAI_API_KEY 필요)</option>
          </select>
        </div>
        <div style="display:flex; align-items:flex-end;">
          <button type="submit" class="btn btn-primary" style="width:100%; height:37px;" id="submitBtn">RFP 생성하기</button>
        </div>
      </div>

      <div id="statusText" class="status"></div>
      <div id="errorBox" class="error-box"></div>
    </form>

    <section class="card">
      <div class="actions">
        <button type="button" class="btn btn-secondary" onclick="downloadFile('md')" id="dlMd" disabled>Markdown (.md) 다운로드</button>
        <button type="button" class="btn btn-secondary" onclick="downloadFile('html')" id="dlHtml" disabled>HTML (PDF 인쇄용) 다운로드</button>
        <button type="button" class="btn btn-secondary" onclick="downloadFile('json')" id="dlJson" disabled>JSON 데이터 다운로드</button>
        <button type="button" class="btn btn-secondary" onclick="printPreview()" id="printBtn" disabled>인쇄 / PDF 저장</button>
      </div>

      <div class="tabs">
        <div class="tab active" onclick="switchTab('preview', this)">공식 양식 미리보기</div>
        <div class="tab" onclick="switchTab('audit', this)">사전 진단 &amp; 웹 리서치 &amp; RAG &amp; 자가검증</div>
        <div class="tab" onclick="switchTab('markdown', this)">Markdown 원문</div>
      </div>

      <div id="tab-preview" class="tab-panel active">
        <iframe id="previewFrame" title="RFP Preview"></iframe>
      </div>

      <div id="tab-audit" class="tab-panel">
        <div id="auditContent" style="font-size:13px; color:#64748b;">좌측에서 핵심 구성 요소를 입력하고 'RFP 생성하기'를 누르면 실시간 웹 리서치 근거, 카테고리별 RAG 참조 문헌, 자가검증 리포트가 표시됩니다.</div>
      </div>

      <div id="tab-markdown" class="tab-panel">
        <pre id="mdOutput">생성된 Markdown 문서가 여기에 표시됩니다.</pre>
      </div>
    </section>
  </main>

<script>
let lastResult = null;
let presets = {};

const esc = s => String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const CAT_LABEL = { rfp: '기존 RFP', trend: '동향 보고서', policy: '정책 자료' };
const CAT_CLASS = { rfp: 'cat-rfp', trend: 'cat-trend', policy: 'cat-policy' };

async function fetchPresets() {
  try {
    const res = await fetch('/api/examples');
    presets = await res.json();
    if (presets.smart_road_planning) {
      loadPreset('smart_road_planning');
    } else if (presets.ai_semiconductor) {
      loadPreset('ai_semiconductor');
    }
  } catch (e) {}
}

async function fetchRagStatus() {
  try {
    const res = await fetch('/api/rag/status');
    renderRagStatus(await res.json());
  } catch (e) {
    document.getElementById('ragStatus').textContent = 'RAG 상태 로드 실패';
  }
}

function renderRagStatus(data) {
  const statusEl = document.getElementById('ragStatus');
  const listEl = document.getElementById('ragFileList');
  const cc = data.category_counts || {};
  let msg = '총 ' + data.total_files + '개 문서 (' + data.total_chunks + '청크) — 기존 RFP ' + (cc.rfp || 0) + ' · 동향 보고서 ' + (cc.trend || 0) + ' · 정책 자료 ' + (cc.policy || 0);
  if (data.warnings && data.warnings.length) {
    msg += ' | 경고 ' + data.warnings.length + '건';
  }
  statusEl.textContent = msg;
  if (!data.files || !data.files.length) {
    listEl.innerHTML = '<li style="color:#64748b;">등록된 문서가 없습니다. PDF/HWP/HWPX/DOCX 파일을 업로드해 보세요.</li>';
    return;
  }
  listEl.innerHTML = data.files.map(f => {
    const cat = f.doc_category || 'rfp';
    const safeName = esc(f.file_name).replace(/'/g, "\\\\'");
    return '<li><span><span class="cat-tag ' + (CAT_CLASS[cat] || 'cat-rfp') + '">' + esc(CAT_LABEL[cat] || cat) + '</span><strong>' +
      esc(f.file_name) + '</strong> (' + esc(f.file_type) + ', ' + f.chunk_count + '청크)</span>' +
      '<button type="button" class="btn btn-danger btn-sm" onclick="deleteRagFile(\\'' + cat + '\\', \\'' + safeName + '\\')">삭제</button></li>';
  }).join('');
}

async function uploadRagFiles() {
  const input = document.getElementById('ragFileInput');
  const cat = document.getElementById('ragUploadCategory').value;
  if (!input.files || !input.files.length) {
    alert('업로드할 PDF/HWP/HWPX/DOCX/MD/TXT 파일을 선택해 주세요.');
    return;
  }
  document.getElementById('ragStatus').textContent = '[' + (CAT_LABEL[cat] || cat) + '] 파일 파싱 및 인덱싱 중...';
  for (const file of input.files) {
    const b64 = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || '');
        resolve(res.includes(',') ? res.split(',')[1] : res);
      };
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    const resp = await fetch('/api/rag/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file_name: file.name, doc_category: cat, content_base64: b64 })
    });
    const body = await resp.json();
    if (!resp.ok) {
      alert('[' + file.name + '] 업로드/파싱 오류: ' + (body.error || '실패'));
    } else {
      renderRagStatus(body);
    }
  }
  input.value = '';
}

async function deleteRagFile(category, fileName) {
  if (!confirm('[' + (CAT_LABEL[category] || category) + '] ' + fileName + ' 문서를 삭제할까요?')) return;
  const resp = await fetch('/api/rag/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ doc_category: category, file_name: fileName })
  });
  if (resp.ok) {
    renderRagStatus(await resp.json());
  }
}

async function reindexRag() {
  document.getElementById('ragStatus').textContent = '지식베이스 전체 재인덱싱 중...';
  const resp = await fetch('/api/rag/reindex', { method: 'POST' });
  if (resp.ok) {
    renderRagStatus(await resp.json());
  }
}

function loadPreset(key) {
  const data = presets[key];
  if (!data) return;
  const setVal = (id, v) => { document.getElementById(id).value = v == null ? '' : v; };
  setVal('project_title', data.project_title);
  setVal('program_name', data.program_name);
  setVal('tech_field', data.tech_field);
  setVal('background_and_purpose', data.background_and_purpose);
  setVal('core_research_topics', (data.core_research_topics || []).join('\\n'));
  setVal('total_budget_krw_million', data.total_budget_krw_million);
  setVal('duration_months', data.duration_months);
  setVal('trl_start', data.trl_start);
  setVal('trl_end', data.trl_end);
  setVal('rfp_type', data.rfp_type || '');
  setVal('rfp_number', data.rfp_number || '1');
  setVal('support_type', data.support_type || '');
  setVal('ministry_or_agency', data.ministry_or_agency || '');
  setVal('target_kpis', (data.target_kpis || []).join('\\n'));
  setVal('stage_structure', data.stage_structure || '');
  setVal('consortium_requirement', data.consortium_requirement || '');
  setVal('security_grade', data.security_grade || '');
  setVal('tech_stack_or_constraints', data.tech_stack_or_constraints || '');
  setVal('special_conditions', (data.special_conditions || []).join('\\n'));
  setVal('evaluation_focus', data.evaluation_focus || '');
}

function switchTab(name, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('tab-' + name).classList.add('active');
}

async function submitForm(e) {
  e.preventDefault();
  const btn = document.getElementById('submitBtn');
  const status = document.getElementById('statusText');
  const errBox = document.getElementById('errorBox');
  errBox.style.display = 'none';
  btn.disabled = true;
  status.textContent = 'AI 에이전트가 실시간 웹 리서치·카테고리별 RAG 검색 및 공식 RFP 작성을 실행 중입니다...';

  const splitLines = id => document.getElementById(id).value.split('\\n').map(s => s.trim()).filter(Boolean);
  const payload = {
    provider: document.getElementById('provider').value,
    use_rag: document.getElementById('use_rag').checked,
    rag_top_k: parseInt(document.getElementById('rag_top_k').value || '6', 10),
    web_search_backend: document.getElementById('web_search_backend').value,
    web_search_max_findings: parseInt(document.getElementById('web_search_max_findings').value || '6', 10),
    input: {
      project_title: document.getElementById('project_title').value,
      program_name: document.getElementById('program_name').value,
      tech_field: document.getElementById('tech_field').value,
      background_and_purpose: document.getElementById('background_and_purpose').value,
      core_research_topics: splitLines('core_research_topics'),
      total_budget_krw_million: parseInt(document.getElementById('total_budget_krw_million').value, 10),
      duration_months: parseInt(document.getElementById('duration_months').value, 10),
      trl_start: parseInt(document.getElementById('trl_start').value, 10),
      trl_end: parseInt(document.getElementById('trl_end').value, 10),
      rfp_type: document.getElementById('rfp_type').value || null,
      rfp_number: document.getElementById('rfp_number').value || '1',
      support_type: document.getElementById('support_type').value || null,
      ministry_or_agency: document.getElementById('ministry_or_agency').value || null,
      target_kpis: splitLines('target_kpis'),
      stage_structure: document.getElementById('stage_structure').value || null,
      consortium_requirement: document.getElementById('consortium_requirement').value || null,
      security_grade: document.getElementById('security_grade').value || null,
      tech_stack_or_constraints: document.getElementById('tech_stack_or_constraints').value || null,
      special_conditions: splitLines('special_conditions'),
      evaluation_focus: document.getElementById('evaluation_focus').value || null,
    }
  };

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || '알 수 없는 오류가 발생했습니다.');
    }
    lastResult = data;
    document.getElementById('previewFrame').srcdoc = data.html;
    document.getElementById('mdOutput').textContent = data.markdown;
    renderAudit(data.result);
    ['dlMd', 'dlHtml', 'dlJson', 'printBtn'].forEach(id => { document.getElementById(id).disabled = false; });
    const ragCnt = (data.result.rag_references || []).length;
    const webCnt = ((data.result.web_research && data.result.web_research.findings) || []).length;
    const webMode = (data.result.web_research && data.result.web_research.backend_used) || 'off';
    status.textContent = '완료! 모드: ' + data.result.mode_used + ' | 웹 리서치(' + webMode + '): ' + webCnt + '건 | RAG 참조: ' + ragCnt + '건 | 품질 점수: ' + data.result.review.quality_score + '점';
  } catch (err) {
    errBox.textContent = err.message;
    errBox.style.display = 'block';
    status.textContent = '';
  } finally {
    btn.disabled = false;
  }
}

function renderAudit(res) {
  let html = '<div class="score-box"><div class="score-num">' + res.review.quality_score + '점</div><div><strong>자가검증 총평</strong><br>' + esc(res.review.reviewer_summary) + '</div></div>';

  const web = res.web_research || {};
  if (web.enabled) {
    const findings = web.findings || [];
    html += '<h4>실시간 웹 리서치 근거 (엔진: ' + esc(web.backend_used || 'off') + ', ' + findings.length + '건)</h4>';
    if (findings.length) {
      html += findings.map((f, i) => {
        const linkHtml = f.source_url
          ? '<a href="' + esc(f.source_url) + '" target="_blank" rel="noopener">' + esc(f.source_name) + '</a>'
          : esc(f.source_name);
        return '<div class="web-card"><strong>[' + (i+1) + ' | ' + esc(f.category) + ' · ' + esc(f.region) + '] ' + esc(f.title) + '</strong>' +
          '<div style="color:#475569; margin:4px 0;">출처: ' + linkHtml + (f.published_date ? ' (' + esc(f.published_date) + ')' : '') + '</div>' +
          '<div>' + esc(f.summary) + '</div></div>';
      }).join('');
    } else if (web.warnings && web.warnings.length) {
      html += '<p style="color:#b45309; font-size:12.5px;">⚠️ ' + esc(web.warnings.join(' / ')) + '</p>';
    }
  }

  const refs = res.rag_references || [];
  if (refs.length) {
    html += '<h4>참조한 내부 지식베이스 문헌 (RAG 검색 결과 ' + refs.length + '건)</h4>';
    html += refs.map((r, i) => {
      const cat = r.doc_category || 'rfp';
      return '<div class="ref-card"><span class="cat-tag ' + (CAT_CLASS[cat] || 'cat-rfp') + '">' + esc(CAT_LABEL[cat] || cat) + '</span>' +
        '<strong>[' + (i+1) + '] ' + esc(r.source_file) + ' (' + esc(r.file_type) + ') — ' + esc(r.section_title) + '</strong>' +
        ' <span style="color:#047857; font-weight:700;">유사도 ' + r.score + '</span>' +
        '<div style="color:#475569; margin:4px 0;">매칭 키워드: ' + esc((r.matched_terms || []).join(', ')) + '</div>' +
        '<div>' + esc(r.excerpt) + '</div></div>';
    }).join('');
  }

  const defaults = Object.entries(res.intake_analysis.applied_defaults || {});
  if (defaults.length) {
    html += '<h4>자동 보완된 선택 항목</h4><ul class="audit-list">' + defaults.map(([k,v]) => '<li><strong>' + esc(k) + ':</strong> ' + esc(v) + '</li>').join('') + '</ul>';
  }
  const qs = res.intake_analysis.clarifying_questions || [];
  if (qs.length) {
    html += '<h4>기획 담당자 추가 확인 권장 질문</h4><ul class="audit-list">' + qs.map(q => '<li><strong>[' + esc(q.priority) + ']</strong> ' + esc(q.question) + ' <em>(기본값: ' + esc(q.default_applied) + ')</em></li>').join('') + '</ul>';
  }
  const risks = res.intake_analysis.risk_flags || [];
  if (risks.length) {
    html += '<h4>사전 리스크 진단</h4><ul class="audit-list">' + risks.map(r => '<li>⚠️ ' + esc(r) + '</li>').join('') + '</ul>';
  }
  html += '<h4>자가검증 통과 항목</h4><ul class="audit-list">' + (res.review.passed_checks || []).map(p => '<li>✅ ' + esc(p) + '</li>').join('') + '</ul>';
  const issues = res.review.issues || [];
  if (issues.length) {
    html += '<h4>검토 의견 및 보완 권고</h4><ul class="audit-list">' + issues.map(i => '<li><strong>[' + esc(i.severity) + ' / ' + esc(i.section) + ']</strong> ' + esc(i.message) + '</li>').join('') + '</ul>';
  }
  document.getElementById('auditContent').innerHTML = html;
}

function downloadFile(kind) {
  if (!lastResult) return;
  let content = '', mime = 'text/plain;charset=utf-8', ext = kind;
  if (kind === 'md') { content = lastResult.markdown; mime = 'text/markdown;charset=utf-8'; }
  if (kind === 'html') { content = lastResult.html; mime = 'text/html;charset=utf-8'; }
  if (kind === 'json') { content = JSON.stringify(lastResult.result, null, 2); mime = 'application/json;charset=utf-8'; }
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (lastResult.result.rfp.rfp_code || 'national_rnd_rfp') + '.' + ext;
  a.click();
}

function printPreview() {
  const frame = document.getElementById('previewFrame');
  if (frame && frame.contentWindow) {
    frame.contentWindow.focus();
    frame.contentWindow.print();
  }
}

fetchPresets();
fetchRagStatus();
</script>
</body>
</html>
"""


class RfpWebHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, body: str, status: int = 200) -> None:
        raw = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_html(INDEX_HTML)
        elif self.path == "/api/examples":
            self._send_json(_load_examples())
        elif self.path == "/api/rag/status":
            self._send_json(_refresh_rag_store())
        else:
            self._send_json({"error": "Not Found"}, status=404)

    def do_POST(self) -> None:
        if self.path == "/api/rag/reindex":
            self._send_json(_refresh_rag_store())
            return

        if self.path == "/api/rag/upload":
            try:
                body = self._read_json_body()
                fname = _sanitize_filename(str(body.get("file_name", "")))
                cat = str(body.get("doc_category", "rfp")).strip().lower()
                if cat not in CATEGORY_FOLDERS:
                    raise ValueError("지원하지 않는 문서 분류입니다: {}".format(cat))
                ext = Path(fname).suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    raise ValueError(
                        "지원하지 않는 파일 형식입니다: {} (지원: {})".format(
                            ext, ", ".join(SUPPORTED_EXTENSIONS)
                        )
                    )
                raw_bytes = base64.b64decode(body.get("content_base64", ""))
                target_dir = KB_ROOT / CATEGORY_FOLDERS[cat]
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / fname
                target.write_bytes(raw_bytes)
                summary = _refresh_rag_store()
                file_warns = [w for w in summary.get("warnings", []) if fname in w]
                if file_warns:
                    if target.is_file():
                        target.unlink()
                    _refresh_rag_store()
                    raise ValueError(file_warns[0])
                self._send_json(summary)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/rag/delete":
            try:
                body = self._read_json_body()
                fname = _sanitize_filename(str(body.get("file_name", "")))
                cat = str(body.get("doc_category", "rfp")).strip().lower()
                folder = CATEGORY_FOLDERS.get(cat, "rfps")
                target = KB_ROOT / folder / fname
                if target.is_file():
                    target.unlink()
                self._send_json(_refresh_rag_store())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/generate":
            try:
                body = self._read_json_body()
                provider = body.get("provider", "auto")
                use_rag = bool(body.get("use_rag", True))
                rag_top_k = int(body.get("rag_top_k", 6))
                web_backend = str(body.get("web_search_backend", "off"))
                web_max = int(body.get("web_search_max_findings", 6))
                core_input = RfpCoreInput.from_dict(body.get("input", {}))
                if use_rag:
                    _refresh_rag_store()
                agent = NationalRndRfpAgent(
                    provider=provider,
                    rag_store=_RAG_STORE if use_rag else None,
                    rag_top_k=rag_top_k,
                    web_search_backend=web_backend,
                    web_search_max_findings=web_max,
                )
                result = agent.run(core_input)
                self._send_json(
                    {
                        "result": result.to_dict(),
                        "markdown": render_markdown(result),
                        "html": render_html(result),
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        self._send_json({"error": "Not Found"}, status=404)

    def log_message(self, format: str, *args: Any) -> None:
        print("[WEB] {} - {}".format(self.address_string(), format % args))


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    stats = _refresh_rag_store()
    cc = stats.get("category_counts", {})
    print(
        "RAG 지식베이스 로드 완료: 총 {}개 파일 ({}청크) [기존 RFP {}, 동향 보고서 {}, 정책 자료 {}]".format(
            stats["total_files"],
            stats["total_chunks"],
            cc.get("rfp", 0),
            cc.get("trend", 0),
            cc.get("policy", 0),
        )
    )
    server = HTTPServer((host, port), RfpWebHandler)
    print("국가 R&D RFP AI 에이전트 웹 UI 실행 중: http://{}:{}".format(host, port))
    print("종료하려면 Ctrl+C 를 누르세요.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버를 종료합니다.")
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="국가 R&D RFP AI 에이전트 로컬 웹 UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
