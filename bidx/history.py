"""실행 이력과 버전별 비교표: outputs/runs/의 모든 실행을 지금의 채점 규칙으로 다시 채점해 README에 쓴다.

README의 `<!-- history:start -->` ~ `<!-- history:end -->` 구간을 통째로 바꾼다. main.py가 채점할 때마다
부르므로, 새 실행이 끝나면 표가 따라 갱신된다. 직접: `python3 -m bidx.history`
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .prompts import load as load_versions, version_of
from .report import CRITERIA, QUOTE_CRITERIA
from .score import SCORING_HISTORY, SCORING_VERSION, failure, score

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "runs"
README = ROOT / "README.md"
START, END = "<!-- history:start -->", "<!-- history:end -->"


def _setting(meta: dict, cfg: dict) -> tuple[str, str]:
    """(모델 설정 이름, 정렬 키). 로컬은 temperature와 thinking까지 붙인다."""
    b = meta.get("backend") or "?"
    if b.startswith("llamacpp"):
        t = meta.get("temperature")
        if t is None:
            t = float(b.split("@")[1]) if "@" in b else 0.0
        think = meta.get("thinking")
        if think is None:
            ct = cfg.get("think")
            think = ct is True or ct == "on"
        # thinking을 켠 실행은 모두 reasoning_effort를 보내지 않아 템플릿 기본값 xhigh로 돌았다
        effort = (meta.get("reasoning_effort") or "xhigh").split("(")[0] if think else None
        return (f"로컬 Qwen3.8-27B · T{t:g} · think {effort if think else 'off'}", f"0-{t:05.2f}-{int(think)}")
    name = (meta.get("model") or b).replace("claude-", "Claude ").replace("-5-5", " 5.5")
    order = {"haiku": 1, "sonnet": 2, "opus": 3}
    return name, f"1-{next((v for k, v in order.items() if k in b), 9)}"


def collect(gold: dict) -> list[dict]:
    """실행 폴더 × 모델 설정마다 회차별 점수."""
    rows = []
    for d in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
        groups: dict[str, dict] = {}
        for f in sorted(d.glob("*_[0-9]*.json"), key=lambda p: (p.stem.rsplit("_", 1)[0], int(p.stem.rsplit("_", 1)[1]))):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            meta = r.get("meta") or {}
            setting, key = _setting(meta, cfg)
            g = groups.setdefault(setting, {"run_dir": d.name, "setting": setting, "key": key, "runs": [],
                                            "prompt": version_of(meta.get("prompt_hash") or cfg.get("prompt_hash"))
                                            or cfg.get("prompt_version") or "?"})
            why = failure(r)
            if why:
                g["runs"].append({"failed": why})
                continue
            s = score(r, gold)
            q, dd = s["qualifications"], s["documents"]
            g["runs"].append({"q": q["correct"], "d": dd["correct"], "fp": q["false_positives"] + dd["false_positives"],
                              "split": q["splits"] + dd["splits"], "quote_bad": q["quote_wrong"] + dd["quote_wrong"],
                              "traps": q["traps"] + dd["traps"], "sec": meta.get("seconds"),
                              "missed": [r_["id"] for c in (q, dd) for r_ in c["items"] if not r_["found"]]})
        rows += sorted(groups.values(), key=lambda g: g["key"])
    return rows


def _cell(runs: list[dict], k: str) -> str:
    return " · ".join("실패" if "failed" in r else str(r[k]) for r in runs)


def render(gold: dict) -> str:
    nq, nd = len(gold["qualifications"]), len(gold["documents"])
    versions = load_versions()
    rows = collect(gold)
    out = [START, "", "_이 구간은 `main.py`가 채점할 때마다(또는 `python3 -m bidx.history`) 다시 만든다. "
           f"모든 실행을 지금의 채점 방식({SCORING_VERSION})으로 다시 채점한 값이다._", "",
           f"### 이 표의 채점 방식 ({SCORING_VERSION})", "",
           CRITERIA, "", QUOTE_CRITERIA, "",
           "자세한 규칙은 위 '채점 규칙' 절, 구현은 `bidx/score.py`, 검증은 `tests/test_score.py`.", "",
           "### 채점 방식 변경 이력", "",
           "| 버전 | 변경 |", "|---|---|",
           *[f"| {v}{' (현재)' if v == SCORING_VERSION else ''} | {d} |" for v, d in SCORING_HISTORY], "",
           "### 프롬프트 버전별 변경 이력", "",
           "전문은 `prompts/<버전>_<해시>.md`, 목록은 `prompts/versions.json`.", "",
           "| 버전 | 해시 | 변경 |", "|---|---|---|"]
    for v in versions:
        out.append(f"| {v['version']} | {('`' + v['hash'] + '`') if v.get('hash') else '-'} | {v.get('summary', '')} |")

    out += ["", "### 실행 기록 (무엇을 사용했는지)", "",
            "| 실행 폴더 `outputs/runs/` | 프롬프트 | 모델 설정 | 회차 |", "|---|---|---|---|"]
    last = None
    for g in rows:
        out.append(f"| {g['run_dir'] if g['run_dir'] != last else ''} | {g['prompt']} | {g['setting']} | {len(g['runs'])} |")
        last = g["run_dir"]

    out += ["", "### 버전별 비교", "",
            f"회차마다 독립 시행한 값을 `1회 · 2회 · 3회` 순서로 적는다. 자격은 {nq}개, 서류는 {nd}개 중 정답 수. "
            "인용 불일치는 인용문이 원문과 달라 틀린 항목 수. 누락은 회차별로 빠뜨린 정답 항목.", "",
            "| 프롬프트 | 모델 설정 | 자격 정답 | 서류 정답 | 오탐 | 분리 | 인용 불일치 | 누락 | 실행 폴더 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for g in sorted(rows, key=lambda g: (g["prompt"], g["key"], g["run_dir"])):
        missed = " / ".join("실패" if "failed" in r else (",".join(r["missed"]) or "없음") for r in g["runs"])
        out.append(f"| {g['prompt']} | {g['setting']} | {_cell(g['runs'], 'q')} | {_cell(g['runs'], 'd')} | "
                   f"{_cell(g['runs'], 'fp')} | {_cell(g['runs'], 'split')} | {_cell(g['runs'], 'quote_bad')} | "
                   f"{missed} | {g['run_dir']} |")
    out += ["", END]
    return "\n".join(out)


def update_readme(gold: dict) -> None:
    text = README.read_text(encoding="utf-8")
    block = render(gold)
    if START in text and END in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n## 실행 이력과 비교\n\n" + block + "\n"
    README.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    update_readme(json.loads((ROOT / "answer_key" / "gold.json").read_text(encoding="utf-8")))
    print("README의 실행 이력과 비교 구간을 갱신했습니다.")
