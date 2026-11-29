"""사람이 읽는 출력: 추출 결과, 점수 요약, 모델 비교 리포트(Markdown).

실패한 회차(failure()가 사유를 돌려주는 결과)는 어디서든 '실패(사유)' 한 줄로 남긴다.
"""
from __future__ import annotations

import csv
import difflib
import re
from functools import lru_cache
from pathlib import Path

from .prompts import label as prompt_label
from .score import CATS, MATCH_RULE, SCORING_VERSION, SPLIT_RULE, failure, score

CRITERIA = ("판정 기준: 정답 = ①항목을 찾음 ②근거 줄이 정답 조항(§)에 있음 ③인용문이 근거 줄 원문에 그대로 있음 "
            "④(서류) 필수여부가 맞음. "
            "하나라도 어긋나면 틀림(누락 / 근거 위치 틀림 / 인용 원문 불일치 / 필수여부 틀림 / 필수여부 미기재). "
            "모델이 준 줄 ID가 틀려 인용문으로 고친 근거는 위치로 치지 않는다. "
            "정답에 없는 항목을 뽑으면 오탐, 그중 함정 조항을 근거로 든 것은 함정. "
            "인용문이 항목에 맞는지(핵심어 포함)는 정답 판정과 별도로 잰다. "
            + MATCH_RULE + " " + SPLIT_RULE)
QUOTE_CRITERIA = ("인용 측정(찾은 항목 기준): 위치 = 근거 줄의 조항·쪽이 정답과 같음, "
                  "원문 그대로 = 인용문이 그 줄 원문에 글자 그대로 있음, 항목에 맞음 = 인용문에 그 항목의 핵심어가 있음.")


def _required_label(v) -> str:
    if v is True:
        return ""
    if v is False:
        return "  (선택: 해당 시 제출)"
    return "  (필수여부 미기재)"


def _quote(e: dict) -> str:
    """근거 하나: 줄·쪽·조항과 인용문 전체(자르지 않는다)."""
    q = " ".join((e.get("quote") or "").split())
    return f"{e.get('line')} p{e.get('page')} §{e.get('section')} \"{q}\""


@lru_cache(maxsize=8)
def _doc_lines(doc_name: str) -> dict[str, str]:
    """docs/ 아래에서 문서를 찾아 줄 ID → 원문. 못 찾으면 빈 dict."""
    from .convert import segment
    root = Path(__file__).resolve().parent.parent / "docs"
    path = next(iter(root.rglob(doc_name)), None) if doc_name else None
    return {l.id: l.text for l in segment(path)} if path else {}


def line_text(e: dict) -> str | None:
    return _doc_lines(e.get("doc") or "").get(e.get("line") or "")


def _best_window(t: str, q: str) -> str:
    """원문 줄 t에서 인용문 q와 가장 비슷한 구간. 길이를 q 주변으로 바꿔 가며 일치율이 가장 높은 곳을 고른다."""
    if len(t) <= len(q):
        return t
    d = max(5, len(q) // 4)
    best, best_r = t, -1.0
    for n in range(max(1, len(q) - d), min(len(t), len(q) + d) + 1):
        for i in range(0, len(t) - n + 1):
            w = t[i:i + n]
            sm = difflib.SequenceMatcher(None, w, q, autojunk=False)
            if sm.quick_ratio() <= best_r:
                continue
            r = sm.ratio()
            if r > best_r:
                best, best_r = w, r
    return best


def quote_diff(quote: str, text: str) -> str:
    """인용문과 원문 줄을 비교해 다른 부분만 [원문 "…" → 인용 "…"]로 짚는다(공백 정리 후)."""
    q, t = " ".join(quote.split()), " ".join(text.split())
    if not q:
        return "인용문이 비어 있음"
    seg = _best_window(t, q)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, seg, q, autojunk=False).get_opcodes():
        if op == "equal":
            s = seg[i1:i2]
            out.append(s if len(s) <= 24 else s[:10] + "…" + s[-10:])
        else:
            out.append(f'[원문 "{seg[i1:i2]}" → 인용 "{q[j1:j2]}"]')
    return "".join(out)


def cite_lines(e: dict, indent: str = "      ") -> list[str]:
    """근거 하나를 여러 줄로. 인용이 원문과 다르면 원문 줄 전체와 차이를 붙인다."""
    out = [f"{indent}인용: {_quote(e)}"]
    if not e.get("quote_found"):
        src = line_text(e)
        if src is None:
            out.append(f"{indent}  ⚠ 원문 줄을 찾을 수 없음(줄 {e.get('line')})")
        else:
            out.append(f"{indent}  원문 {e.get('line')}: \"{src}\"")
            out.append(f"{indent}  차이: {quote_diff(e.get('quote') or '', src)}")
    if e.get("line_repaired"):
        out.append(f"{indent}  ⚠ 모델이 준 줄 ID {e.get('line_given')}가 틀려 인용문으로 {e.get('line')}를 찾음")
    return out


def _meta_line(res: dict) -> str:
    m = res.get("meta") if isinstance(res.get("meta"), dict) else {}
    sec = m.get("seconds")
    return (f"{m.get('backend', '?')} / {m.get('model') or '?'} / {sec if sec is not None else '?'}s"
            f" / in {m.get('input_tokens', '?')} out {m.get('output_tokens', '?')} tok")


def format_result(res: dict) -> str:
    """추출 결과를 목록 + 근거 위치로 보여준다."""
    why = failure(res)
    if why:
        return f"\n실패({why})\n{_meta_line(res) if isinstance(res, dict) else ''}"

    def loc(evs):
        return "; ".join(f"{e.get('doc')} p{e.get('page')} §{e.get('section')}"
                         + ("" if e.get("quote_found") else " (인용 불일치)") for e in evs or []) or "근거 없음"

    out = [f"\n[참가자격] {len(res['qualifications'])}개"]
    for i, q in enumerate(res["qualifications"], 1):
        out.append(f" {i:2d}. {q.get('text', '')}\n     └ {loc(q.get('evidence'))}")
    out.append(f"\n[제출서류] {len(res['documents'])}개")
    for i, d in enumerate(res["documents"], 1):
        out.append(f" {i:2d}. {d.get('name', '')}{_required_label(d.get('required'))}\n     └ {loc(d.get('evidence'))}")
    out.append("\n" + _meta_line(res))
    return "\n".join(out)


def one_line(res: dict, gold: dict) -> str:
    """회차별 진행 로그용 점수 한 줄."""
    why = failure(res)
    if why:
        return f"실패({why})"
    s = score(res, gold)
    q, d = s["qualifications"], s["documents"]
    ev_n = q["evidence"]["n"] + d["evidence"]["n"]
    ev = lambda f: q["evidence"][f] + d["evidence"][f]
    return (f"자격 {q['n_gold']}개 중 {q['correct']}개 정답 · 서류 {d['n_gold']}개 중 {d['correct']}개 정답 · "
            f"오탐 {q['false_positives'] + d['false_positives']} · 분리 {q['splits'] + d['splits']} · "
            f"인용 위치 {ev('loc_ok')}/{ev_n} 원문 {ev('verbatim_ok')}/{ev_n} 적합 {ev('relevant_ok')}/{ev_n}")


def summarize(res: dict, gold: dict) -> str:
    """한 회차 채점 상세."""
    why = failure(res)
    if why:
        return f"실패({why}) — 이 회차는 채점하지 않았습니다."
    s = score(res, gold)
    out = [CRITERIA]
    for cat, _, label in CATS:
        c = s[cat]
        out.append(f"\n{label}  {c['n_gold']}개 중 {c['correct']}개 정답, {c['wrong']}개 틀림"
                   f"  (누락 {c['missed']} · 근거 위치 틀림 {c['loc_wrong']} · 인용 원문 불일치 {c['quote_wrong']}"
                   + (f" · 필수여부 틀림/미기재 {c['required_wrong']}" if cat == "documents" else "")
                   + f")  | 예측 {c['n_pred']}개 중 오탐 {c['false_positives']} · 분리 {c['splits']}"
                   + (f" (함정 {', '.join(c['traps'])})" if c["traps"] else ""))
        for r in c["items"]:
            if r["correct"]:
                continue
            why = ", ".join(r["reasons"])
            if "근거 위치 틀림" in r["reasons"]:
                why += f" (정답 §{r['section']}, 인용 §{', §'.join(str(e['section']) for e in r['cited'])})"
            if any(x.startswith("필수여부") for x in r["reasons"]):
                why += f" (정답 {r['required_gold']}, 예측 {r['required_pred']})"
            out.append(f"  ✗ {r['id']} §{r['section']} [{why}]")
            out.append(f"      정답: {r['gold']}")
            if r.get("pred"):
                out.append(f"      예측: {r['pred']}")
                out += [x for e in r["cited"] for x in cite_lines(e)]
        for f in c["fp_items"]:
            tag = f"  ← 함정 {f['trap']}" if f["trap"] else ""
            req = _required_label(f["required"]).strip() if cat == "documents" else ""
            out.append(f"  + 오탐: {f['pred']} {req}{tag}".rstrip())
            out += [x for e in f["cited"] for x in cite_lines(e)] or ["      인용: 없음"]
        for f in c["split_items"]:
            out.append(f"  ~ 분리: {f['pred']} (§{', §'.join(map(str, f['sections']))}, 원래 항목 {f['orig_id']})")
            out += [x for e in f["cited"] for x in cite_lines(e)]

    out.append("\n" + QUOTE_CRITERIA)
    for cat, _, label in CATS:
        e = s[cat]["evidence"]
        out.append(f"{label} 인용  위치(조항) {e['loc_ok']}/{e['n']} · 위치(쪽) {e['page_ok']}/{e['n']} · "
                   f"원문 그대로 {e['verbatim_ok']}/{e['n']} · 항목에 맞음 {e['relevant_ok']}/{e['n']}"
                   + (f" · 줄 ID 보정 {e['line_repaired']}" if e["line_repaired"] else ""))
        for r in s[cat]["items"]:
            # 원문 불일치는 위 ✗에 이미 원문·차이와 함께 나오므로, 여기서는 '핵심어 없음'만 따로 알린다
            if r["found"] and r["verbatim_ok"] and not r["relevant_ok"]:
                out.append(f"  ! {r['id']} §{r['section']} [인용에 항목 핵심어 없음]  정답: {r['gold']}")
                out += [x for e in r["cited"] for x in cite_lines(e)]
    return "\n".join(out)


# ---------------------------------------------------------------- 비교 리포트

def _run_row(b: str, n: int, r: dict, s: dict | None, nq: int, nd: int) -> list[str]:
    m = r.get("meta") if isinstance(r, dict) and isinstance(r.get("meta"), dict) else {}
    sec = f"{m['seconds']:.0f}s" if isinstance(m.get("seconds"), (int, float)) else "-"
    cost = f"${m['cost_usd']:.3f}" if isinstance(m.get("cost_usd"), (int, float)) else "-"
    pv = prompt_label(m.get("prompt_hash"))
    if s is None:
        return [b, f"{n}회차", pv, f"실패({failure(r)})", "-", "-", "-", "-", "-", "-", sec, cost]
    q, d = s["qualifications"], s["documents"]
    ev = lambda f: q["evidence"][f] + d["evidence"][f]
    ev_n = q["evidence"]["n"] + d["evidence"]["n"]
    return [b, f"{n}회차", pv, f"{q['correct']}/{nq}", f"{d['correct']}/{nd}",
            str(q["false_positives"] + d["false_positives"]), str(q["splits"] + d["splits"]),
            f"{ev('loc_ok')}/{ev_n}", f"{ev('verbatim_ok')}/{ev_n}", f"{ev('relevant_ok')}/{ev_n}", sec, cost]


def _md_cites(evs: list[dict]) -> list[str]:
    return [f"    - {x.strip()}" for e in evs for x in cite_lines(e, "")] or ["    - 인용: 없음"]


def _wrong_lines(s: dict) -> list[str]:
    """회차 오답 상세(Markdown). 항목마다 정답·예측을 쓰고, 근거는 하위 목록으로 인용 전체와 (불일치 시) 원문·차이를 단다."""
    out = []
    for cat, _, _ in CATS:
        for r in s[cat]["items"]:
            if r["correct"]:
                continue
            head = f"  - **{r['id']}** §{r['section']} [{', '.join(r['reasons'])}]"
            if any(x.startswith("필수여부") for x in r["reasons"]):
                head += f" — required 정답 {r['required_gold']}, 예측 {r['required_pred']}"
            out += [head, f"    - 정답: {r['gold']}"]
            if r.get("pred"):
                out += [f"    - 예측: {r['pred']}"] + _md_cites(r["cited"])
        for f in s[cat]["fp_items"]:
            out.append(f"  - **오탐**: {f['pred']}" + (f" ← 함정 {f['trap']}" if f["trap"] else "")
                       + (f" — required {f['required']}" if cat == "documents" else ""))
            out += _md_cites(f["cited"])
        for f in s[cat]["split_items"]:
            out.append(f"  - 분리: {f['pred']} (§{', §'.join(map(str, f['sections']))}, 원래 항목 {f['orig_id']})")
            out += _md_cites(f["cited"])
        for r in s[cat]["items"]:
            if r["found"] and r["verbatim_ok"] and not r["relevant_ok"]:
                out.append(f"  - 인용에 항목 핵심어 없음: **{r['id']}**")
                out += _md_cites(r["cited"])
    return out


def report(results: dict[str, list[dict]], gold: dict, doc_name: str) -> str:
    """results: {백엔드: [추출 결과, ...]} → 회차별(독립시행) 비교 리포트(Markdown)"""
    nq, nd = len(gold["qualifications"]), len(gold["documents"])
    runs = [(b, n, r, None if failure(r) else score(r, gold))
            for b, res in results.items() for n, r in enumerate(res, 1)]

    models = {}
    for b, _, r, s in runs:
        if s is not None and b not in models:
            models[b] = (r.get("meta") or {}).get("model") or "?"
    head = ["백엔드", "회차", "프롬프트", "자격 정답", "서류 정답", "오탐", "분리", "인용 위치", "인용 원문", "인용 적합", "시간", "비용"]
    md = ["# 참가자격·제출서류 추출 비교", "",
          f"- 문서: `{doc_name}`",
          f"- 정답셋: `answer_key/gold.json` (자격 {nq}개, 서류 {nd}개)",
          "- 모델: " + (", ".join(f"{b} = `{m}`" for b, m in models.items()) or "-"),
          f"- 채점 방식: {SCORING_VERSION} (변경 이력은 README '채점 방식 변경 이력')",
          "- 회차마다 독립 시행한 점수. 인용 칸은 '맞은 수/찾은 항목 수'. 실패한 회차는 '실패(사유)'로 남긴다.",
          f"- {CRITERIA}", f"- {QUOTE_CRITERIA}", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(c.replace("|", "\\|") for c in _run_row(b, n, r, s, nq, nd)) + " |" for b, n, r, s in runs]

    cols = [f"{b} #{n}" for b, n, _, _ in runs]
    md += ["", "## 항목별 판정", "", "✓ 정답 / ✗ 틀림(사유) / 실패 = 채점하지 못한 회차.", "",
           "| ID | 조항 | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for g in gold["qualifications"] + gold["documents"]:
        cat = "qualifications" if g in gold["qualifications"] else "documents"
        cells = []
        for _, _, _, s in runs:
            if s is None:
                cells.append("실패")
                continue
            r = next(x for x in s[cat]["items"] if x["id"] == g["id"])
            cells.append("✓" if r["correct"] else "✗ " + "·".join(r["reasons"]))
        md.append(f"| {g['id']} | {g['section']} | " + " | ".join(cells) + " |")

    md += ["", "## 회차별 오답 상세", ""]
    for b, n, r, s in runs:
        md.append(f"### {b} {n}회차")
        md += [f"  - 실패({failure(r)})"] if s is None else (_wrong_lines(s) or ["  - 없음"])
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------- 판정 내보내기

JUDGMENT_COLUMNS = ["백엔드", "회차", "구분", "ID", "정답 조항", "정답 문장", "정답 핵심어", "판정", "사유",
                    "예측 문장", "짝지은 근거", "정답 required", "예측 required",
                    "인용 줄", "인용 조항", "인용 쪽", "인용문", "원문 그대로", "항목에 맞음",
                    "원문 줄(불일치 시)", "인용 차이"]


def judgments(results: dict[str, list[dict]], gold: dict) -> list[dict]:
    """정답셋 항목 × 회차마다, 모델이 뽑은 문장과 판정 근거를 나란히 놓은 행. 오탐·실패도 한 줄씩."""
    kws = {g["id"]: g["keywords"] for g in gold["qualifications"] + gold["documents"]}
    yes = lambda v: "" if v is None else ("O" if v else "X")
    rows = []
    for b, res in results.items():
        for n, r in enumerate(res, 1):
            base = {"백엔드": b, "회차": n}
            why = failure(r)
            if why:
                rows.append({**base, "구분": "실패", "판정": "실패", "사유": why})
                continue
            s = score(r, gold)
            for cat, _, label in CATS:
                for it in s[cat]["items"]:
                    cited = it.get("cited", [])
                    rows.append({**base, "구분": label, "ID": it["id"], "정답 조항": it["section"],
                                 "정답 문장": it["gold"], "정답 핵심어": ", ".join(kws[it["id"]]),
                                 "판정": "정답" if it["correct"] else "틀림", "사유": ", ".join(it["reasons"]),
                                 "예측 문장": it.get("pred") or "", "짝지은 근거": it.get("matched_by", ""),
                                 "정답 required": it.get("required_gold", ""), "예측 required": it.get("required_pred", ""),
                                 "인용 줄": " / ".join(str(e["line"]) for e in cited),
                                 "인용 조항": " / ".join(str(e["section"]) for e in cited),
                                 "인용 쪽": " / ".join(str(e["page"]) for e in cited),
                                 "인용문": " / ".join(e["quote"] or "" for e in cited),
                                 "원문 그대로": yes(it.get("verbatim_ok")), "항목에 맞음": yes(it.get("relevant_ok")),
                                 **_diff_cols(cited)})
                for f in s[cat]["split_items"]:
                    rows.append({**base, "구분": f"{label}(분리)", "ID": f["orig_id"], "판정": "분리",
                                 "사유": f"짝지어진 {f['orig_id']}와 같은 조항 — 한 항목을 나눠 뽑음",
                                 "예측 문장": f["pred"] or "", "예측 required": f.get("required", ""),
                                 "인용 줄": " / ".join(str(e["line"]) for e in f["cited"]),
                                 "인용 조항": " / ".join(str(e["section"]) for e in f["cited"]),
                                 "인용 쪽": " / ".join(str(e["page"]) for e in f["cited"]),
                                 "인용문": " / ".join(e["quote"] or "" for e in f["cited"])})
                for f in s[cat]["fp_items"]:
                    rows.append({**base, "구분": f"{label}(오탐)", "판정": "오탐",
                                 "사유": f"정답셋에 없음" + (f" · 함정 {f['trap']}" if f["trap"] else ""),
                                 "예측 문장": f["pred"] or "", "예측 required": f.get("required", ""),
                                 "인용 줄": " / ".join(str(e["line"]) for e in f["cited"]),
                                 "인용 조항": " / ".join(str(e["section"]) for e in f["cited"]),
                                 "인용 쪽": " / ".join(str(e["page"]) for e in f["cited"]),
                                 "인용문": " / ".join(e["quote"] or "" for e in f["cited"])})
    return rows


def _diff_cols(cited: list[dict]) -> dict:
    bad = [e for e in cited if not e.get("quote_found")]
    srcs = [(e, line_text(e)) for e in bad]
    return {"원문 줄(불일치 시)": " / ".join(f"{e.get('line')}: {t}" for e, t in srcs if t),
            "인용 차이": " / ".join(quote_diff(e.get("quote") or "", t) for e, t in srcs if t)}


def write_judgments(rows: list[dict], path: Path) -> None:
    """엑셀에서 바로 열리도록 UTF-8(BOM) CSV로 쓴다."""
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=JUDGMENT_COLUMNS)
        w.writeheader()
        w.writerows({k: row.get(k, "") for k in JUDGMENT_COLUMNS} for row in rows)
