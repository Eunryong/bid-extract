#!/usr/bin/env python3
"""공고 문서 → 참가자격·제출서류 목록(+원문 근거) → 정답셋 점수.

흐름: 문서 추출 → outputs/runs/<실행 시각>/<백엔드>_<회차>.json 저장(+config.json 실행 조건)
      → outputs/result.json·result.md(도구 산출물) → answer_key/gold.json으로 채점
      → outputs/compare/judgments.csv, (여러 회·여러 모델이면) outputs/compare/report.md.
      채점 파일은 실행 폴더에도 같이 남는다. 정답셋의 source_doc과 문서명이 다르면 채점은 건너뛴다.

예)
  python3 main.py                                         # 기본 공고문, llama.cpp 1회 + 채점
  python3 main.py 공고.pdf --backend claude:sonnet
  python3 main.py --backend llamacpp claude:haiku claude:sonnet claude:opus --runs 3   # 모델 비교
  python3 main.py --backend llamacpp@0 llamacpp@0.6 llamacpp@1.0 --runs 3              # 로컬 temperature 비교
  python3 main.py --think off                                                         # llama.cpp thinking 끄고(기본: 서버 설정)
  python3 main.py --backend llamacpp claude:sonnet --rescore                          # 최근 실행을 다시 채점
  python3 main.py --backend llamacpp --rescore --from outputs/runs/20261129-193100     # 특정 실행을 다시 채점
"""
import argparse
import shutil
import sys
from pathlib import Path

from bidx.export import export_results
from bidx.history import update_readme
from bidx.pipeline import DOC, GOLD, OUT, ROOT, load_gold, load_runs, run_all
from bidx.report import format_result, judgments, report, summarize, write_judgments


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("doc", type=Path, nargs="?", default=DOC, help="공고 문서(pdf, txt). 기본: docs의 공고문")
    ap.add_argument("--backend", nargs="+", default=["llamacpp"],
                    help="llamacpp(temperature 0) | llamacpp@<temperature> | claude:<haiku|sonnet|opus|모델ID> (여러 개면 비교)")
    ap.add_argument("--runs", type=int, default=1, help="백엔드별 반복 횟수")
    ap.add_argument("--url", default="http://localhost:8080", help="llama.cpp 서버 주소")
    ap.add_argument("--think", choices=["on", "off"],
                    help="llama.cpp thinking 켜기/끄기. 생략하면 서버 설정을 따른다")
    ap.add_argument("--gold", type=Path, default=GOLD, help="정답셋 경로")
    ap.add_argument("--no-score", action="store_true", help="채점 생략")
    ap.add_argument("--rescore", action="store_true", help="추출 없이 저장된 결과만 다시 채점")
    ap.add_argument("--from", dest="run_dir", type=Path, help="--rescore할 실행 폴더(기본: 가장 최근)")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    gold = None if a.no_score else load_gold(a.gold, a.doc)

    # 1) 추출 (또는 저장된 결과 불러오기)
    if a.rescore:
        results, run_dir = load_runs(a.backend, a.run_dir)
    else:
        results, run_dir = run_all(a.doc, a.backend, a.runs, gold, url=a.url,
                                   think=None if a.think is None else a.think == "on")

    flat = [(b, i, r) for b, rs in results.items() for i, r in enumerate(rs, 1)]
    if len(flat) == 1:
        print(format_result(flat[0][2]))

    # 2) 도구 산출물: result.json / result.md (채점과 별개)
    for p in export_results(results, OUT, run_dir):
        print(f"저장: {_rel(p)}", file=sys.stderr)

    if gold is None:
        return

    # 3) 채점 상세
    for b, i, r in flat:
        print(f"\n== 점수: {b} #{i}\n{summarize(r, gold)}")

    # 4) 판정 내보내기(정답 문장·예측 문장·짝지은 근거·인용) + 여러 회·여러 모델이면 비교 리포트
    compare = OUT / "compare"  # 비교 데이터(가장 최근 실행). 기본 산출물(result.*)과 경로를 나눈다
    compare.mkdir(exist_ok=True)
    saved = [compare / "judgments.csv"]
    write_judgments(judgments(results, gold), saved[0])
    if len(flat) > 1:
        md = report(results, gold, a.doc.name)
        (compare / "report.md").write_text(md, encoding="utf-8")
        saved.append(compare / "report.md")
        print("\n" + md)
    for p in saved:
        if run_dir is not None:
            shutil.copy2(p, run_dir / p.name)  # 실행 폴더에도 남겨 덮어쓰기로 사라지지 않게
        print(f"저장: {_rel(p)}" + (f" (사본: {_rel(run_dir / p.name)})" if run_dir else ""), file=sys.stderr)

    # 5) README의 실행 이력·버전별 비교표 갱신(모든 실행을 지금 규칙으로 다시 채점)
    update_readme(gold)
    print("갱신: README.md (실행 이력과 비교)", file=sys.stderr)


if __name__ == "__main__":
    main()
