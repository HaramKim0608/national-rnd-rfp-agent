"""LLM client abstraction supporting Gemini, OpenAI, and local offline fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional


def load_dotenv_if_present(search_dir: Optional[Path] = None) -> None:
    """Lightweight .env loader (no external dependency required)."""
    candidates = []
    if search_dir is not None:
        candidates.append(Path(search_dir) / ".env")
    candidates.append(Path.cwd() / ".env")
    candidates.append(Path(__file__).resolve().parent.parent / ".env")

    for env_path in candidates:
        if env_path.is_file():
            try:
                for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = val
            except OSError:
                pass
            break


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class LlmClient:
    """Unified JSON-generating LLM client with Gemini, OpenAI, and Local modes."""

    def __init__(
        self,
        provider: str = "auto",
        model: Optional[str] = None,
        timeout_seconds: int = 90,
    ) -> None:
        load_dotenv_if_present()
        self.timeout_seconds = timeout_seconds

        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY")

        req_provider = (provider or "auto").lower().strip()
        if req_provider == "auto":
            if gemini_key:
                self.provider = "gemini"
            elif openai_key:
                self.provider = "openai"
            else:
                self.provider = "local"
        else:
            self.provider = req_provider

        if self.provider == "gemini":
            self.api_key = gemini_key
            self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY 환경 변수가 설정되지 않았습니다. "
                    ".env 파일에 키를 설정하거나 --provider local 모드를 사용하세요."
                )
        elif self.provider == "openai":
            self.api_key = openai_key
            self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            if not self.api_key:
                raise ValueError(
                    "OPENAI_API_KEY 환경 변수가 설정되지 않았습니다. "
                    ".env 파일에 키를 설정하거나 --provider local 모드를 사용하세요."
                )
        elif self.provider == "local":
            self.api_key = None
            self.model = "national-rnd-local-rule-engine-v1"
        else:
            raise ValueError("지원하지 않는 provider입니다: {} (auto|gemini|openai|local)".format(provider))

    @property
    def is_llm_enabled(self) -> bool:
        return self.provider in ("gemini", "openai")

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Call the configured LLM and return a parsed JSON dictionary."""
        if self.provider == "gemini":
            raw = self._call_gemini(system_prompt, user_prompt)
            return _extract_json_block(raw)
        if self.provider == "openai":
            raw = self._call_openai(system_prompt, user_prompt)
            return _extract_json_block(raw)
        raise RuntimeError("local 모드에서는 generate_json 대신 로컬 엔진이 실행됩니다.")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        # 1) Try google-genai SDK if installed
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            return response.text or "{}"
        except ImportError:
            pass

        # 2) Direct Gemini REST API fallback (stdlib only)
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "{}:generateContent?key={}".format(self.model, self.api_key)
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError("Gemini API 호출 실패 ({}): {}".format(exc.code, err_body)) from exc

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini API 응답에 candidates가 없습니다: {}".format(body))
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts)

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        # 1) Try openai SDK if installed
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=self.api_key)
            resp = client.chat.completions.create(
                model=self.model,
                temperature=0.3,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return resp.choices[0].message.content or "{}"
        except ImportError:
            pass

        # 2) Direct OpenAI REST API fallback (stdlib only)
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer {}".format(self.api_key),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError("OpenAI API 호출 실패 ({}): {}".format(exc.code, err_body)) from exc

        return body["choices"][0]["message"]["content"]
