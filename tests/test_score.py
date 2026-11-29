"""채점기(bidx/score.py) 시험.

정답셋(answer_key/gold.json)으로 '완벽한 예측'을 만든 뒤 한 군데씩 망가뜨려서,
채점기가 그 망가짐을 의도대로 세는지 본다. LLM은 부르지 않는다.

    python3 -m pytest tests -q
"""
import copy
import json
from pathlib import Path

import pytest

from bidx.score import failure, score

GOLD = json.loads((Path(__file__).resolve().parent.parent / "answer_key" / "gold.json").read_text(encoding="utf-8"))


def _ev(section, page, quote, found=True, line="L000"):
    return [{"doc": "공고문.pdf", "page": page, "section": section, "line": line, "quote": quote, "quote_found": found}]


@pytest.fixture
def perfect():
    """정답셋 그대로의 예측: 본문 = 정답 문장, 근거 = 정답 조항, 인용 = 첫 핵심어."""
    return {
        "qualifications": [{"text": g["text"], "evidence": _ev(g["section"], g["page"], g["keywords"][0])}
                           for g in GOLD["qualifications"]],
        "documents": [{"name": g["text"], "required": g["required"],
                       "evidence": _ev(g["section"], g["page"], g["keywords"][0])}
                      for g in GOLD["documents"]],
    }


def _doc(pred, gid):
    i = next(i for i, g in enumerate(GOLD["documents"]) if g["id"] == gid)
    return pred["documents"][i]


def _item(s, cat, gid):
    return next(r for r in s[cat]["items"] if r["id"] == gid)


def test_perfect_prediction_scores_full(perfect):
    s = score(perfect, GOLD)
    for cat in ("qualifications", "documents"):
        assert s[cat]["correct"] == s[cat]["n_gold"]
        assert s[cat]["false_positives"] == 0
        assert s[cat]["splits"] == 0


def test_fabricated_document_citing_gold_section_is_false_positive(perfect):
    """원문에 없는 서류가 정답 조항(5.나)을 근거로 들어도 분리로 숨지 않고 오탐이 된다."""
    perfect["documents"].append({"name": "입찰보증금 납부서", "required": True,
                                 "evidence": _ev("5.나", 3, "사업자등록증 사본")})
    d = score(perfect, GOLD)["documents"]
    assert d["false_positives"] == 1
    assert d["splits"] == 0
    assert d["fp_items"][0]["pred"] == "입찰보증금 납부서"


def test_split_of_matched_item_is_counted_as_split(perfect):
    """'A 또는 B' 서류(D8)를 둘로 나눠 뽑으면 한쪽은 D8 정답, 다른 쪽은 분리."""
    _doc(perfect, "D8")["name"] = "계약이행증권(계약보증금지급각서)"
    perfect["documents"].append({"name": "하자이행 보증보험증권", "required": False,
                                 "evidence": _ev("6.바", 4, "하자이행 보증보험증권")})
    d = score(perfect, GOLD)["documents"]
    assert d["correct"] == d["n_gold"]
    assert d["false_positives"] == 0
    assert d["splits"] == 1
    assert d["split_items"][0]["orig_id"] == "D8"


def test_trap_section_is_false_positive_with_trap_id(perfect):
    perfect["documents"].append({"name": "거래명세서", "required": True,
                                 "evidence": _ev("6.사", 4, "거래명세서")})
    d = score(perfect, GOLD)["documents"]
    assert d["false_positives"] == 1
    assert d["splits"] == 0
    assert d["traps"] == ["T5"]


def test_fake_quotes_make_items_wrong(perfect):
    """인용문이 원문에 없으면 항목을 찾고 조항이 맞아도 틀림('인용 원문 불일치')."""
    for p in perfect["documents"]:
        p["evidence"] = _ev(p["evidence"][0]["section"], p["evidence"][0]["page"], "가짜 인용문", found=False)
    s = score(perfect, GOLD)
    d = s["documents"]
    assert d["found"] == d["n_gold"]
    assert d["correct"] == 0
    assert d["quote_wrong"] == d["n_gold"]
    assert d["evidence"]["verbatim_ok"] == 0
    assert _item(s, "documents", "D1")["reasons"] == ["인용 원문 불일치"]


def test_one_fake_quote_among_several_makes_item_wrong(perfect):
    """근거가 여럿이면 모든 인용문이 원문에 있어야 한다."""
    p = _doc(perfect, "D2")
    p["evidence"] = p["evidence"] + _ev("5.나", 3, "지어낸 문장", found=False, line="L041")
    s = score(perfect, GOLD)
    assert _item(s, "documents", "D2")["reasons"] == ["인용 원문 불일치"]


def test_repaired_line_id_does_not_count_as_correct_location(perfect):
    """모델이 준 줄 ID가 틀려 인용문으로 줄을 찾아 고친 근거는 위치 정답으로 치지 않는다."""
    ev = _doc(perfect, "D6")["evidence"][0]
    ev.update(line_repaired=True, line_given="L999")
    s = score(perfect, GOLD)
    r = _item(s, "documents", "D6")
    assert "근거 위치 틀림" in r["reasons"]
    assert s["documents"]["evidence"]["line_repaired"] == 1


def test_other_items_keyword_in_name_does_not_steal_match(perfect):
    """D7 이름에 D1의 핵심어 '견적서'가 섞여도 D1·D7 모두 제 짝을 찾는다."""
    _doc(perfect, "D7")["name"] = "견적서 제출자가 동등 이상임을 입증하는 자료"
    s = score(perfect, GOLD)
    assert s["documents"]["correct"] == s["documents"]["n_gold"]
    assert _item(s, "documents", "D1")["pred"].startswith("견적서(")
    assert _item(s, "documents", "D7")["pred"].startswith("견적서 제출자가")


def test_name_without_keywords_matches_by_unique_section(perfect):
    """D7 이름에 핵심어가 없어도 근거가 6.나(그 조항의 유일한 정답)면 짝이 된다."""
    _doc(perfect, "D7")["name"] = "가격 및 성능 증빙서류"
    s = score(perfect, GOLD)
    assert s["documents"]["correct"] == s["documents"]["n_gold"]
    assert _item(s, "documents", "D7")["matched_by"].startswith("조항 일치")


def test_two_documents_merged_into_one_misses_one(perfect):
    """7.나의 두 서류를 한 항목으로 합치면 하나는 누락(의도한 엄격함)."""
    perfect["documents"] = [p for p in perfect["documents"] if p["name"] not in ("청렴계약이행서약서", "청렴계약서")]
    perfect["documents"].append({"name": "청렴계약이행서약서 및 청렴계약서", "required": True,
                                 "evidence": _ev("7.나", 4, "청렴계약이행서약서, 청렴계약서")})
    d = score(perfect, GOLD)["documents"]
    assert d["missed"] == 1
    assert d["false_positives"] == 0


def test_missing_required_is_distinguished_from_false(perfect):
    _doc(perfect, "D1")["required"] = None
    _doc(perfect, "D2")["required"] = False
    s = score(perfect, GOLD)
    assert _item(s, "documents", "D1")["reasons"] == ["필수여부 미기재"]
    assert _item(s, "documents", "D2")["reasons"] == ["필수여부 틀림"]


def test_failed_run_is_reported_not_scored():
    assert failure({"failed": True, "error": "서버에 연결하지 못함"}) == "서버에 연결하지 못함"
    assert failure({"meta": {}}) is not None
    assert failure({"qualifications": [], "documents": []}) is None


def test_scoring_does_not_mutate_prediction(perfect):
    before = copy.deepcopy(perfect)
    score(perfect, GOLD)
    assert perfect == before
