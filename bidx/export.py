"""도구의 산출물: 추출 결과를 result.json / result.md로 내보낸다(채점 파일과 별개).

- result.json: source_doc, model, qualifications, documents만 담는다(meta의 나머지와 raw는 넣지 않는다).
- result.md: 참가자격·제출서류 체크리스트. 항목마다 (문서명 쪽 §조항)과 인용문을 붙이고,
  required=false 서류는 [해당 시], 인용문이 원문과 다르면(quote_found=false) 그 항목에 표시한다.
- 파일은 모두 실행 폴더의 results/에 쓴다. 여러 백엔드·회차면 백엔드별 1회차를 result_<백엔드>.json/md로,
  result.json/md는 llamacpp(없으면 첫 백엔드) 1회차로 쓴다. outputs/에는 최종본 result.json/md만 복사한다.
  실패한 회차는 내보내지 않고 건너뛴 사실을 알린다.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from .score import failure


def _slug(backend: str) -> str:
    return backend.replace(":", "_").replace("/", "_").replace("@", "_t")


def to_result(res: dict) -> dict:
    meta = res.get("meta") or {}
    return {"source_doc": meta.get("source_doc"), "model": meta.get("model"),
            "qualifications": res.get("qualifications", []), "documents": res.get("documents", [])}


def _evidence_lines(evs: list[dict]) -> tuple[list[str], bool]:
    lines, mismatch = [], False
    for e in evs or []:
        bad = not e.get("quote_found")
        mismatch |= bad
        loc = f"{e.get('doc') or '?'} p{e.get('page') or '?'} §{e.get('section') or '?'}"
        lines.append(f"  - ({loc}) “{(e.get('quote') or '').strip()}”" + ("  ⚠ 인용문이 원문과 다름" if bad else ""))
    return lines or ["  - 근거 없음"], mismatch


def to_markdown(res: dict) -> str:
    r = to_result(res)
    out = [f"# 참가자격·제출서류", "", f"- 문서: {r['source_doc']}", f"- 모델: {r['model']}", "",
           f"## 참가자격 ({len(r['qualifications'])})", ""]
    for q in r["qualifications"]:
        ev, bad = _evidence_lines(q.get("evidence"))
        out.append(f"- [ ] {q.get('text', '')}" + ("  ⚠ 인용 불일치" if bad else ""))
        out += ev
    out += ["", f"## 제출서류 ({len(r['documents'])})", ""]
    for d in r["documents"]:
        req = d.get("required")
        tag = "" if req is True else " [해당 시]" if req is False else " [필수여부 미기재]"
        ev, bad = _evidence_lines(d.get("evidence"))
        out.append(f"- [ ] {d.get('name', '')}{tag}" + ("  ⚠ 인용 불일치" if bad else ""))
        out += ev
    return "\n".join(out) + "\n"


def _write(res: dict, out_dir: Path, stem: str) -> list[Path]:
    j, m = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    j.write_text(json.dumps(to_result(res), ensure_ascii=False, indent=2), encoding="utf-8")
    m.write_text(to_markdown(res), encoding="utf-8")
    return [j, m]


def _drop_stale(out_dir: Path, stem: str) -> None:
    for ext in (".json", ".md"):
        (out_dir / f"{stem}{ext}").unlink(missing_ok=True)


def export_results(results: dict[str, list[dict]], out_dir: Path, run_dir: Path | None = None) -> list[Path]:
    """results: {백엔드: [회차 결과, ...]} → 내보낸 파일 경로. 실패·없는 회차는 건너뛰고 알린다.

    run_dir가 있으면 모든 파일을 run_dir/results/에 쓰고 최종본(result.json/md)만 out_dir에 복사한다."""
    final_dir = out_dir
    if run_dir is not None:
        out_dir = run_dir / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    backends = [b for b, rs in results.items() if rs]
    if not backends:
        log("내보낼 결과 없음")
        return []
    many = len(results) > 1 or any(len(rs) > 1 for rs in results.values())
    main_b = next((b for b in backends if b.split("@")[0] == "llamacpp"), backends[0])
    written = []

    targets = [(main_b, "result")] + ([(b, f"result_{_slug(b)}") for b in backends] if many else [])
    for b, stem in targets:
        first = results[b][0]
        why = failure(first)
        if why:
            _drop_stale(out_dir, stem)  # 이전 실행의 파일이 남아 이번 결과로 오해되지 않도록
            log(f"{stem}: {b} 1회차가 실패({why})해서 내보내지 않았습니다")
            continue
        files = _write(first, out_dir, stem)
        written += files
        if stem == "result" and final_dir != out_dir:  # 최종본만 outputs/에
            for f in files:
                shutil.copy2(f, final_dir / f.name)
                written.append(final_dir / f.name)
    if final_dir != out_dir and failure(results[main_b][0]):
        _drop_stale(final_dir, "result")
    return written
