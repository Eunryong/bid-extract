"""실행 흐름: 백엔드 × 회차 추출 → outputs/runs/<실행 시각>/ 저장(회차마다 바로 채점) / 기존 결과 불러오기.

실행마다 폴더를 새로 만들어 이전 결과를 덮어쓰지 않는다. 폴더의 config.json에 실행 조건
(문서, 백엔드, 회차 수, think, 프롬프트 해시, 시각)을 남긴다. 회차 결과의 meta에는 요청한 think
(on/off/server)와 실제로 생각 과정이 돌아왔는지(thinking)를 함께 기록한다.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .extract import PROMPT_HASH, parse_backend, run
from .prompts import register_run
from .score import SCORING_VERSION
from .report import one_line

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "(10월) 견적요청 공고문(노트북, 모니터, 태블릿)_(최종).pdf"
GOLD = ROOT / "answer_key" / "gold.json"
OUT = ROOT / "outputs"
RUNS = OUT / "runs"  # 이 아래에 실행마다 <YYYYmmdd-HHMMSS>/ 폴더


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _slug(backend: str) -> str:
    return backend.replace(":", "_").replace("/", "_").replace("@", "_t")


def load_gold(path: Path, doc: Path) -> dict | None:
    """정답셋을 읽는다. 없거나 다른 문서용이면 None(채점 생략)."""
    if not path.exists():
        _log(f"정답셋 없음({path}) — 채점 생략")
        return None
    gold = json.loads(path.read_text(encoding="utf-8"))
    if gold.get("source_doc") and gold["source_doc"] != doc.name:
        _log(f"정답셋은 '{gold['source_doc']}'용 — 이 문서는 채점 생략")
        return None
    return gold


def _reason(e: Exception) -> str:
    """실패 사유를 표 한 칸에 들어갈 길이로. 전체 traceback은 <백엔드>_<회차>.error.log에 남긴다."""
    import requests
    if isinstance(e, requests.ConnectionError):
        return "서버에 연결하지 못함"
    if isinstance(e, requests.Timeout):
        return "응답 시간 초과"
    msg = " ".join(str(e).split())
    return f"{type(e).__name__}: {msg[:80]}{'…' if len(msg) > 80 else ''}" if msg else type(e).__name__


def failed_result(backend: str, doc: Path | None, error: str, seconds: float | None = None) -> dict:
    """실패한 회차의 기록. 표에서 빠지지 않도록 결과와 같은 자리에 저장한다."""
    return {"failed": True, "error": error,
            "meta": {"backend": backend, "model": None, "seconds": seconds,
                     "source_doc": doc.name if doc else None},
            "qualifications": [], "documents": []}


def _run_backend(run_dir: Path, doc: Path, backend: str, runs: int, gold: dict | None, **kw) -> list[dict]:
    """한 백엔드를 runs회 순차 실행. 실패한 회차도 사유와 함께 저장하고 결과에 넣는다.
    temperature 0인 llama.cpp는 같은 입력에 같은 답을 내므로(결정적) 1회만 돌린다."""
    kind, temp = parse_backend(backend)
    if kind == "llamacpp" and temp == 0 and runs > 1:
        _log(f"[{backend}] temperature 0은 결정적이라 {runs}회 대신 1회만 돌립니다")
        runs = 1
    results = []
    for i in range(1, runs + 1):
        t0 = time.time()
        try:
            res = run(doc, backend, seed=i, **kw)  # 회차 번호를 seed로: temperature>0일 때 회차마다 다른 표본, 다시 돌리면 재현
        except Exception as e:
            reason = _reason(e)
            (run_dir / f"{_slug(backend)}_{i}.error.log").write_text(traceback.format_exc(), encoding="utf-8")
            res = failed_result(backend, doc, reason, round(time.time() - t0, 1))
        out = run_dir / f"{_slug(backend)}_{i}.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        sc = f"  {one_line(res, gold)}" if gold else ""
        _log(f"[{backend} #{i}] {res['meta'].get('seconds')}s{sc}  → {out.relative_to(ROOT)}")
        results.append(res)
    return results


def new_run_dir(doc: Path, backends: list[str], runs: int, **kw) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "doc": doc.name, "backends": backends,
              "runs": runs, "llamacpp_url": kw.get("url"),
              "think": "server" if kw.get("think") is None else ("on" if kw["think"] else "off"),
              "prompt_hash": PROMPT_HASH, "prompt_version": register_run(stamp),
              "scoring_version": SCORING_VERSION}
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


def run_all(doc: Path, backends: list[str], runs: int, gold: dict | None, **kw) -> tuple[dict[str, list[dict]], Path]:
    """백엔드끼리는 병렬, 한 백엔드 안에서는 순차. 로컬 서버는 한 번에 하나만 처리하므로
    llamacpp@* 변형들은 한 작업으로 묶어 차례로 돌린다(대기 시간이 '시간'에 섞이지 않게). (결과, 실행 폴더)를 돌려준다."""
    run_dir = new_run_dir(doc, backends, runs, **kw)
    _log(f"실행 폴더: {run_dir.relative_to(ROOT)}")
    local = [b for b in backends if parse_backend(b)[0] == "llamacpp"]
    groups = ([local] if local else []) + [[b] for b in backends if b not in local]

    def work(group):
        return {b: _run_backend(run_dir, doc, b, runs, gold, **kw) for b in group}

    out: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=len(groups)) as ex:
        for f in [ex.submit(work, g) for g in groups]:
            out.update(f.result())
    return {b: out[b] for b in backends}, run_dir


def _load(path: Path, backend: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return failed_result(backend, None, f"결과 파일을 읽지 못함({path.name}): {type(e).__name__}")


def latest_run_dir() -> Path | None:
    dirs = sorted(p for p in RUNS.glob("*") if p.is_dir()) if RUNS.exists() else []
    return dirs[-1] if dirs else None


def load_runs(backends: list[str], run_dir: Path | None = None) -> tuple[dict[str, list[dict]], Path | None]:
    """저장된 결과를 불러온다(--rescore). 폴더를 안 주면 가장 최근 실행. 깨진 파일은 실패 회차로 남긴다."""
    run_dir = run_dir or latest_run_dir()
    if run_dir is None:
        return {b: [] for b in backends}, None
    _log(f"불러온 실행 폴더: {run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}")

    def n(p: Path) -> int:
        return int(p.stem.rsplit("_", 1)[1])
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    out = {b: [_load(p, b) for p in sorted(run_dir.glob(f"{_slug(b)}_[0-9]*.json"), key=n)] for b in backends}
    for rs in out.values():  # 해시 기록 전 실행: config.json의 (복원한) 해시로 채운다
        for r in rs:
            meta = r.setdefault("meta", {})
            if not meta.get("prompt_hash") and cfg.get("prompt_hash"):
                meta["prompt_hash"] = cfg["prompt_hash"]
    return out, run_dir
