"""프롬프트 버전 관리: prompts/versions.json(목록)과 prompts/<버전>_<해시>.md(전문), prompts/README.md(변경 기록).

해시는 SYSTEM + USER_TMPL + SCHEMA의 SHA-256 앞 8자리(bidx.extract.PROMPT_HASH).
실행할 때 지금 프롬프트가 목록에 없으면 다음 번호로 등록하고 전문을 저장한다. 변경 내용(summary)은
사람이 적어야 하므로 비워 두고 로그로 알린다. 각 버전에는 그 버전으로 돈 실행 폴더를 쌓는다.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .extract import PROMPT_HASH, SYSTEM

DIR = Path(__file__).resolve().parent.parent / "prompts"
INDEX = DIR / "versions.json"
TODO = "(변경 내용을 적어 주세요)"


def load() -> list[dict]:
    return json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else []


def _save(versions: list[dict]) -> None:
    DIR.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(versions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (DIR / "README.md").write_text(changelog(versions), encoding="utf-8")


def version_of(prompt_hash: str | None, versions: list[dict] | None = None) -> str | None:
    if not prompt_hash:
        return None
    return next((v["version"] for v in (versions if versions is not None else load()) if v.get("hash") == prompt_hash), None)


def label(prompt_hash: str | None) -> str:
    v = version_of(prompt_hash)
    return f"{v} ({prompt_hash})" if v else (prompt_hash or "기록 없음")


def register_run(run_name: str) -> str:
    """지금 프롬프트를 (없으면) 등록하고, 실행 폴더 이름을 그 버전에 기록한다. 버전 이름을 돌려준다."""
    versions = load()
    entry = next((v for v in versions if v.get("hash") == PROMPT_HASH), None)
    if entry is None:
        n = max((int(v["version"][1:]) for v in versions if v["version"][1:].isdigit()), default=0) + 1
        entry = {"version": f"v{n}", "hash": PROMPT_HASH, "date": time.strftime("%Y-%m-%d %H:%M"),
                 "summary": TODO, "runs": [], "note": "", "file": f"v{n}_{PROMPT_HASH}.md"}
        versions.append(entry)
        DIR.mkdir(exist_ok=True)
        (DIR / entry["file"]).write_text(
            f"# 프롬프트 {entry['version']} (`{PROMPT_HASH}`)\n\n- 날짜: {entry['date']}\n- 변경: {TODO}\n\n"
            f"## SYSTEM\n\n```text\n{SYSTEM}\n```\n", encoding="utf-8")
        print(f"새 프롬프트 버전 {entry['version']}({PROMPT_HASH})를 prompts/에 저장했습니다. "
              f"prompts/versions.json의 summary에 변경 내용을 적어 주세요.", file=sys.stderr, flush=True)
    if run_name not in entry["runs"]:
        entry["runs"].append(run_name)
    _save(versions)
    return entry["version"]


def changelog(versions: list[dict]) -> str:
    rows = ["# 프롬프트 버전", "",
            "실행할 때 프롬프트(SYSTEM + USER 템플릿 + JSON 스키마)가 바뀌어 있으면 `bidx/prompts.py`가 다음 번호로 등록하고 "
            "전문을 `prompts/<버전>_<해시>.md`에 저장한다. 회차 결과의 `meta.prompt_hash`와 실행 폴더 `config.json`의 "
            "`prompt_version`으로 어느 버전으로 돌았는지 찾는다.", "",
            "| 버전 | 해시 | 날짜 | 변경 | 실행 폴더 (outputs/runs/) |", "|---|---|---|---|---|"]
    for v in versions:
        name = f"[{v['version']}]({v['file']})" if v.get("file") else v["version"]
        rows.append(f"| {name} | {('`' + v['hash'] + '`') if v.get('hash') else '-'} | {v.get('date', '')} | "
                    f"{v.get('summary', '')}{(' — ' + v['note']) if v.get('note') else ''} | "
                    f"{', '.join(v.get('runs', [])) or '-'} |")
    return "\n".join(rows) + "\n"
