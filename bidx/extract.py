"""공고 줄 목록을 LLM에 넣어 참가자격·제출서류를 뽑고, 근거를 원문 위치로 되돌린다.

LLM은 근거를 줄 ID(L012)와 원문 인용으로만 답한다. 문서명·쪽·조항은 코드가
줄 ID로 채우므로 모델이 위치를 지어낼 수 없고, 인용이 실제 그 줄에 있는지도
검사한다(quote_found).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import requests

from .convert import Line, render, segment

SYSTEM = """당신은 나라장터 입찰·견적 공고문에서 '참가자격'과 '제출서류'를 빠짐없이 정확하게 추출하는 도구입니다.

입력은 공고문을 조항 단위로 나눈 줄 목록이며, 각 줄은 [줄ID 쪽 §조항] 본문 형식입니다.

## 공통 규칙
- 입력에 적힌 내용만 추출합니다. 일반적으로 필요할 것 같다는 이유로 입력에 없는 자격이나 서류를 추가하지 않습니다.
- 법령이나 다른 문서를 참조하라고만 적혀 있으면, 그 참조 대상의 내용을 추측해서 채우지 않습니다.
- 해당하는 내용이 없으면 빈 목록을 반환합니다.

## 참가자격 (qualifications)
- 업체가 입찰(견적)에 참가하려면 갖추어야 하는 자격 요건입니다.
- 공고문의 '자격' 장(예: '견적제출자격', '입찰참가자격')에 열거된 항목을 항목(가, 나, 다 …)마다 하나씩 뽑습니다. 장 안의 항목은 하나도 빠뜨리지 마세요.
- 항목에 딸린 ※ 주석은 그 항목에 합칩니다(별도 항목 아님).
- 입찰참가신청 절차, 서류 숙지 의무, 입찰 무효 사유, 기타 참고사항은 참가자격이 아닙니다.

## 제출서류 (documents)
- 업체가 준비해서 기관에 내야 하는 서류입니다.
- 제출 서류를 모아 둔 장에 있는 것뿐 아니라, 공고문 어디에 적혀 있든 업체가 내야 하는 서류는 모두 포함합니다.
- 모든 업체가 내는 서류가 아니어도, 원문이 특정한 경우에 내라고 적은 서류는 포함합니다.
  자기 업체가 그 경우에 해당하는지는 업체가 직접 확인해야 하므로, 목록에 있어야 확인할 수 있기 때문입니다.
  이런 서류는 required를 false로 적습니다.
- 한 문장에 서류가 여러 개 나열되면(예: 'A, B, C 각 1부') 서류마다 따로 뽑습니다.
- 다음은 제외합니다.
  - 기관이 요청하면 낸다고 원문에 적힌 서류 (요청이 오기 전에는 업체가 준비할 것이 없음)
    누가 판단하는지 원문에 적혀 있지 않으면 제외하지 말고 포함합니다.
  - 업체가 읽고 숙지하거나 승낙해야 하는 규정·문서 (내는 것이 아님)
  - 계약을 이행한 뒤 업체가 발급하는 서류
- 원문에 적힌 서류만 뽑습니다. 일반적으로 필요할 것 같다는 이유로 원문에 없는 서류를 추가하지 않습니다.

## required
- 모든 업체가 내야 하는 서류는 true.
- 업체가 자기 상황에 해당할 때만 내는 서류는 false.

## evidence
- 각 항목의 근거가 되는 줄 ID와, 그 줄에서 그대로 복사한 짧은 인용문(quote)을 적습니다. 인용문은 원문 글자 그대로여야 합니다.
- 인용문을 쓸 때는 원본 내용을 그대로 씁니다. 띄어쓰기, 조사, 맞춤법, 오탈자를 고치지 않고, 문장 중간에서 끊었으면 끊긴 그대로 둡니다.

목록은 공고문에 나오는 순서대로 적습니다."""

USER_TMPL = """다음 공고문에서 참가자격과 제출서류를 추출하세요.

문서명: {doc}

{body}"""

_EVIDENCE = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "properties": {"line": {"type": "string"}, "quote": {"type": "string"}},
        "required": ["line", "quote"],
        "additionalProperties": False,
    },
}

SCHEMA = {
    "type": "object",
    "properties": {
        "qualifications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "evidence": _EVIDENCE},
                "required": ["text", "evidence"],
                "additionalProperties": False,
            },
        },
        "documents": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "required": {"type": "boolean"},
                    "evidence": _EVIDENCE,
                },
                "required": ["name", "required", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["qualifications", "documents"],
    "additionalProperties": False,
}


# 실행 조건 기록용: 프롬프트·스키마가 바뀌면 값이 바뀐다.
PROMPT_HASH = hashlib.sha256((SYSTEM + USER_TMPL + json.dumps(SCHEMA, sort_keys=True)).encode()).hexdigest()[:8]

# ---------------------------------------------------------------- backends

class TruncatedOutput(RuntimeError):
    """출력이 토큰 한도에서 잘림. JSON 오류와 구분해서 기록한다."""


def call_llamacpp(system: str, user: str, *, url: str, model: str | None = None,
                  temperature: float = 0.0, seed: int | None = None, think: bool | None = None,
                  timeout: int = 3600) -> tuple[dict, dict]:
    # think=None이면 llama.cpp 서버 설정을 따르고, True/False면 요청에서 켜고 끈다(chat_template_kwargs).
    # 생각 과정도 출력 토큰을 쓰므로 한도를 넉넉히 둔다(서버 컨텍스트 32k).
    max_tokens = 24000
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "extraction", "schema": SCHEMA}},
    }
    if model:
        body["model"] = model
    if seed is not None:
        body["seed"] = seed
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": think}
    r = requests.post(f"{url.rstrip('/')}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    choice = d["choices"][0]
    msg = choice.get("message", {})
    if choice.get("finish_reason") == "length":
        raise TruncatedOutput(f"출력이 토큰 한도에서 잘림(finish_reason=length, max_tokens={max_tokens})")
    usage = d.get("usage", {})
    meta = {"model": d.get("model", model), "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"), "cost_usd": 0.0,
            "finish_reason": choice.get("finish_reason"), "temperature": temperature, "seed": seed,
            "think_requested": "server" if think is None else ("on" if think else "off")}
    reasoning = msg.get("reasoning_content")
    meta["thinking"] = bool(reasoning)  # 서버가 생각 과정을 돌려줬는지(서버 설정 기록)
    # 요청에 reasoning_effort를 넣지 않으므로 서버 설정(없으면 Qwen3.8 템플릿 기본 xhigh)을 따른다.
    # 서버 설정은 응답에 드러나지 않아, 단계는 실행 폴더 config.json의 reasoning_effort로 기록한다.
    meta["reasoning_effort"] = "서버 설정" if reasoning else None
    if reasoning:
        meta["reasoning_chars"] = len(reasoning)
    out = _parse_json(msg.get("content") or "")
    if reasoning:
        out["_reasoning"] = reasoning  # raw에 보존(채점에는 쓰지 않음)
    return out, meta


def call_claude_cli(system: str, user: str, *, model: str = "sonnet", timeout: int = 900) -> tuple[dict, dict]:
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
           "--no-session-persistence", "--setting-sources", "", "--system-prompt", system,
           "--json-schema", json.dumps(SCHEMA, ensure_ascii=False)]
    # 프로젝트 설정·CLAUDE.md를 읽지 않도록 빈 임시 디렉터리에서 실행
    import tempfile
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"claude CLI 실패({p.returncode}): {p.stderr[-2000:] or p.stdout[-2000:]}")
    d = json.loads(p.stdout)
    if d.get("is_error"):
        raise RuntimeError(f"claude CLI 오류: {d.get('result')}")
    out = d.get("structured_output") or _parse_json(d.get("result", ""))
    # modelUsage에 보조 모델이 섞일 수 있으니 출력이 가장 많은 항목을 본 모델로 본다.
    # inputTokens는 캐시에 안 들어간 부분뿐이라, 캐시 생성·읽기 토큰을 더해야 실제 입력 크기가 된다.
    name, u = max((d.get("modelUsage") or {model: {}}).items(), key=lambda kv: kv[1].get("outputTokens") or 0)
    cache_w, cache_r = u.get("cacheCreationInputTokens") or 0, u.get("cacheReadInputTokens") or 0
    meta = {"model": name, "input_tokens": (u.get("inputTokens") or 0) + cache_w + cache_r,
            "input_tokens_uncached": u.get("inputTokens"), "cache_write_tokens": cache_w, "cache_read_tokens": cache_r,
            "output_tokens": u.get("outputTokens"), "cost_usd": d.get("total_cost_usd"),
            "finish_reason": d.get("stop_reason") or d.get("subtype")}
    return out, meta


def _parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"JSON을 찾지 못함: {text[:300]}")
    return json.loads(m.group(0))


# ---------------------------------------------------------------- pipeline

def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def ground(raw: dict, lines: list[Line]) -> dict:
    """모델의 줄 ID 근거를 문서명·쪽·조항으로 바꾸고, 인용이 그 줄에 있는지 확인한다."""
    by_id = {l.id: l for l in lines}

    def fix(ev_list):
        out = []
        for ev in ev_list or []:
            lid = str(ev.get("line", "")).strip().strip("[]").split()[0] if ev.get("line") else ""
            line = by_id.get(lid)
            quote = ev.get("quote", "")
            repaired = False
            if line is None:  # 줄 ID가 틀렸으면 인용문으로 줄을 찾되, 보정했다고 표시한다(채점에서 위치 정답으로 치지 않음)
                line = next((l for l in lines if quote and _norm(quote) in _norm(l.text)), None)
                repaired = line is not None
            out.append({
                "doc": line.doc if line else None,
                "page": line.page if line else None,
                "section": line.section if line else None,
                "line": line.id if line else lid,
                "quote": quote,
                "quote_found": bool(line and quote and _norm(quote) in _norm(line.text)),
                "line_repaired": repaired,
                "line_given": lid,
            })
        return out

    return {
        "qualifications": [{"text": q.get("text", ""), "evidence": fix(q.get("evidence"))}
                           for q in raw.get("qualifications", [])],
        "documents": [{"name": d.get("name", ""), "required": d.get("required"),
                       "evidence": fix(d.get("evidence"))}
                      for d in raw.get("documents", [])],
    }


def parse_backend(backend: str) -> tuple[str, float | None]:
    """'llamacpp' → ('llamacpp', 0.0), 'llamacpp@0.7' → ('llamacpp', 0.7), 'claude:sonnet' → (그대로, None)."""
    if backend == "llamacpp" or backend.startswith("llamacpp@"):
        _, _, t = backend.partition("@")
        try:
            temp = float(t) if t else 0.0
        except ValueError:
            raise ValueError(f"temperature를 읽을 수 없음: {backend} (예: llamacpp@0.7)") from None
        return "llamacpp", temp
    return backend, None


def run(doc_path: Path, backend: str, seed: int | None = None, **kw) -> dict:
    """backend: 'llamacpp'(temperature 0), 'llamacpp@<temperature>', 'claude:<model>'"""
    lines = segment(doc_path)
    user = USER_TMPL.format(doc=doc_path.name, body=render(lines))
    t0 = time.time()
    kind, temp = parse_backend(backend)
    if kind == "llamacpp":
        raw, meta = call_llamacpp(SYSTEM, user, url=kw.get("url", "http://localhost:8080"),
                                  temperature=temp, seed=seed, think=kw.get("think"))
    elif backend.startswith("claude:"):
        raw, meta = call_claude_cli(SYSTEM, user, model=backend.split(":", 1)[1])
    else:
        raise ValueError(f"알 수 없는 backend: {backend}")
    meta.update(backend=backend, seconds=round(time.time() - t0, 1), source_doc=doc_path.name,
                prompt_hash=PROMPT_HASH)
    return {"meta": meta, **ground(raw, lines), "raw": raw}
