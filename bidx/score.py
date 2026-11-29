"""추출 결과를 정답셋(answer_key/gold.json)과 비교해 채점한다.

1) 짝짓기(내용 기준)
   정답 keywords가 예측 본문(자격: text, 서류: name)에 나오면 후보.
   본문에 핵심어가 없어도, 근거 줄이 정답 조항이고 그 조항에 정답이 하나뿐이면 후보.
   핵심어가 많이 맞고 근거 조항까지 같은 쪽부터 1:1로 짝짓는다.

2) 항목 판정 — 정답 = 아래 조건을 모두 만족
   - 찾음      : 짝이 되는 예측이 있음                 (아니면 '누락')
   - 근거 위치 : 근거 줄 중 하나가 정답 조항(§)에 있음 (아니면 '근거 위치 틀림')
                 모델이 준 줄 ID가 틀려 인용문으로 줄을 찾아 고친 근거(line_repaired)는 위치로 치지 않는다.
   - 인용 원문 : 모든 인용문이 근거 줄 원문에 글자 그대로 있음(공백 무시) (아니면 '인용 원문 불일치')
   - 필수여부  : 서류의 required가 정답과 같음          (아니면 '필수여부 틀림',
                                                        모델이 칸을 비웠으면 '필수여부 미기재')
   짝이 없는 예측은 '오탐'. 그 근거 줄이 traps 조항이면 '함정'으로 표시.
   단, 짝이 없는 예측의 근거 줄이 같은 범주에서 이미 짝지어진 정답 항목의 조항에 있고
   그 항목의 핵심어가 예측 본문에 있으면
   '분리'(한 항목을 나눠 뽑은 것)로 따로 센다. 분리는 정답 수에도 오탐 수에도 넣지 않는다.

3) 인용 측정 — 찾은 항목마다
   - 위치(조항) : 근거 줄의 조항이 정답 조항과 같음
   - 위치(쪽)   : 근거 줄의 쪽이 정답 쪽과 같음
   - 원문 그대로 : 인용문이 근거 줄 원문에 글자 그대로 있음(공백 무시)
   - 항목에 맞음 : 인용문에 그 정답 항목의 keywords가 하나 이상 있음
   '원문 그대로'는 2)의 정답 조건이기도 하다. '항목에 맞음'은 정답 판정과 별도로 잰다.

실패한 회차(모델 호출 실패, JSON 깨짐 등)는 채점하지 않는다. failure()로 사유를 얻는다.
"""
from __future__ import annotations

import re
from collections import Counter

CATS = (("qualifications", "text", "참가자격"), ("documents", "name", "제출서류"))

# 채점 방식 버전. 채점 규칙을 바꾸면 항목을 추가하고 SCORING_VERSION을 올린다.
# 비교표(bidx/history.py)는 모든 실행을 현재 버전으로 다시 채점한다.
SCORING_HISTORY = [
    ("s1", "핵심어가 예측 본문에 있으면 짝(조항 일치는 가산점). 서류 condition을 핵심어로 채점."),
    ("s2", "condition 대신 required(true/false) 일치를 채점."),
    ("s3", "정답셋 기준에 맞춰 짝짓기를 근거 조항(§) 기준으로 변경, 함정(traps) 조항을 근거로 든 오탐을 따로 집계."),
    ("s4", "짝짓기를 내용(핵심어) 기준으로 되돌리고 근거 위치는 별도 판정. '근거 위치 틀림' 사유, "
           "'N개 중 M개 정답' 표시, 인용 위치·원문 그대로·항목에 맞음 측정 추가."),
    ("s5", "실패한 회차를 '실패(사유)'로 남김. required를 비우면 '필수여부 미기재'로 따로 셈."),
    ("s6", "분리: 짝 없는 예측이 이미 짝지어진 정답과 같은 조항이면 오탐 대신 분리로 셈."),
    ("s7", "분리 조건에 '그 항목의 핵심어가 예측 본문에 있을 것' 추가(조항만 맞는 지어낸 서류는 오탐)."),
    ("s8", "인용문이 근거 줄 원문에 그대로 있어야 정답('인용 원문 불일치'). 줄 ID를 인용문으로 고친 근거는 위치로 치지 않음."),
]
SCORING_VERSION = SCORING_HISTORY[-1][0]

# 채점 규칙 문구. README, report.CRITERIA, gold.json criteria에 같은 말로 적는다.
MATCH_RULE = "짝짓기: 정답 항목의 핵심어(keywords)는 대체 표기 목록이며, 그중 하나만 예측 본문에 나와도 짝 후보가 된다."
SPLIT_RULE = ("분리: 짝을 찾지 못한 예측의 근거 줄이, 같은 범주에서 이미 정답으로 짝지어진 항목의 조항(§)에 있고 "
              "그 항목의 핵심어가 예측 본문에 있으면 오탐이 아니라 분리로 센다. "
              "분리는 정답 수에도 오탐 수에도 넣지 않는다. 함정은 분리가 아닌 미매칭 예측에만 적용한다.")


def failure(res) -> str | None:
    """채점할 수 없는 회차면 사유, 아니면 None."""
    if not isinstance(res, dict):
        return "결과 형식 오류"
    if res.get("failed"):
        return res.get("error") or "실패"
    for k in ("qualifications", "documents"):
        if not isinstance(res.get(k), list):
            return f"결과에 {k} 목록이 없음"
    return None


def _n(s: str | None) -> str:
    return re.sub(r"\s+", "", s or "")


def _kw_hits(gold_item: dict, text: str) -> int:
    t = _n(text)
    return sum(1 for k in gold_item["keywords"] if _n(k) in t)


def _section_hit(gold_item: dict, pred: dict) -> bool:
    return any(e.get("section") == gold_item["section"] for e in pred.get("evidence", []))


def match(golds: list[dict], preds: list[dict], text_key: str) -> dict[str, int]:
    sec_count = Counter(g["section"] for g in golds)
    pairs = []
    for gi, g in enumerate(golds):
        for pi, p in enumerate(preds):
            kw = _kw_hits(g, p.get(text_key, ""))
            sec = _section_hit(g, p)
            if kw or (sec and sec_count[g["section"]] == 1):
                pairs.append((kw, sec, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, out = set(), set(), {}
    for _, _, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi)
        out[golds[gi]["id"]] = pi
    return out


def _evidence(g: dict, p: dict) -> dict:
    evs = p.get("evidence", [])
    kws = [_n(k) for k in g["keywords"]]
    return {
        "loc_ok": any(e.get("section") == g["section"] and not e.get("line_repaired") for e in evs),
        "line_repaired": any(e.get("line_repaired") for e in evs),
        "page_ok": any(e.get("page") == g["page"] for e in evs),
        "verbatim_ok": bool(evs) and all(e.get("quote_found") for e in evs),
        "relevant_ok": any(k in _n(e.get("quote")) for e in evs for k in kws),
        "cited": _cited(p),
    }


def _cited(p: dict) -> list[dict]:
    keys = ("doc", "section", "page", "line", "quote", "quote_found", "line_repaired", "line_given")
    return [{k: e.get(k) for k in keys} for e in p.get("evidence", [])]


def score(pred: dict, gold: dict) -> dict:
    traps = {t["section"]: t["id"] for t in gold.get("traps", [])}
    res = {}
    for cat, key, _ in CATS:
        golds, preds = gold[cat], pred.get(cat, [])
        m = match(golds, preds, key)

        rows = []
        for g in golds:
            row = {"id": g["id"], "section": g["section"], "page": g["page"], "gold": g["text"],
                   "found": g["id"] in m, "reasons": []}
            if not row["found"]:
                row["reasons"].append("누락")
            else:
                p = preds[m[g["id"]]]
                hit_kw = [k for k in g["keywords"] if _n(k) in _n(p.get(key))]
                row.update(pred=p.get(key), matched_keywords=hit_kw,
                           matched_by="핵심어 " + ", ".join(hit_kw) if hit_kw else "조항 일치(그 조항의 유일한 정답)",
                           **_evidence(g, p))
                if not row["loc_ok"]:
                    row["reasons"].append("근거 위치 틀림")
                if not row["verbatim_ok"]:
                    row["reasons"].append("인용 원문 불일치")
                if cat == "documents":
                    rp = p.get("required")
                    row.update(required_gold=g["required"], required_pred=rp)
                    if not isinstance(rp, bool):
                        row["reasons"].append("필수여부 미기재")
                    elif rp is not g["required"]:
                        row["reasons"].append("필수여부 틀림")
            row["correct"] = not row["reasons"]
            rows.append(row)

        hit = set(m.values())
        matched_by_sec: dict[str, list[dict]] = {}  # 조항 → 그 조항에서 이미 짝지어진 정답 항목들
        for g in golds:
            if g["id"] in m:
                matched_by_sec.setdefault(g["section"], []).append(g)
        fps, splits = [], []
        for i, p in enumerate(preds):
            if i in hit:
                continue
            secs = [e.get("section") for e in p.get("evidence", [])]
            entry = {"pred": p.get(key), "sections": secs, "required": p.get("required"), "cited": _cited(p)}
            # 같은 조항 + 그 정답 항목의 핵심어가 예측 본문에 있을 때만 분리. 조항만 맞는 지어낸 항목은 오탐.
            orig = next((g["id"] for s in secs for g in matched_by_sec.get(s, [])
                         if _kw_hits(g, p.get(key, ""))), None)
            if orig:
                splits.append({**entry, "orig_id": orig})
            else:
                fps.append({**entry, "trap": next((traps[s] for s in secs if s in traps), None)})

        found = [r for r in rows if r["found"]]
        n_gold, n_pred, n_found = len(golds), len(preds), len(found)
        judged = n_pred - len(splits)  # 분리는 정밀도 분모에서도 뺀다
        prec = n_found / judged if judged else 0.0
        rec = n_found / n_gold if n_gold else 0.0
        res[cat] = {
            "n_gold": n_gold, "n_pred": n_pred,
            "correct": sum(r["correct"] for r in rows),
            "wrong": sum(not r["correct"] for r in rows),
            "found": n_found, "missed": n_gold - n_found,
            "loc_wrong": sum("근거 위치 틀림" in r["reasons"] for r in rows),
            "quote_wrong": sum("인용 원문 불일치" in r["reasons"] for r in rows),
            "required_wrong": sum(any(x.startswith("필수여부") for x in r["reasons"]) for r in rows),
            "false_positives": len(fps), "splits": len(splits),
            "traps": sorted({f["trap"] for f in fps if f["trap"]}),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "evidence": {f: sum(r[f] for r in found)
                         for f in ("loc_ok", "page_ok", "verbatim_ok", "relevant_ok", "line_repaired")}
                        | {"n": n_found},
            "items": rows, "fp_items": fps, "split_items": splits,
        }
    return res
