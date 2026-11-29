"""결과 내보내기(bidx/export.py)와 근거 보정 표시(bidx/extract.ground) 시험."""
import json

from bidx.convert import Line
from bidx.export import export_results, to_markdown, to_result
from bidx.extract import ground


def _res(backend="llamacpp", required=False, found=True):
    ev = [{"doc": "공고.pdf", "page": 4, "section": "6.바", "line": "L049", "quote": "필요한 경우", "quote_found": found}]
    return {"meta": {"backend": backend, "model": "m", "source_doc": "공고.pdf", "seconds": 1.0, "prompt_hash": "x"},
            "qualifications": [{"text": "자격", "evidence": ev}],
            "documents": [{"name": "계약이행증권", "required": required, "evidence": ev}],
            "raw": {"secret": 1}}


def test_result_json_has_only_tool_fields():
    assert set(to_result(_res())) == {"source_doc", "model", "qualifications", "documents"}


def test_markdown_marks_optional_and_quote_mismatch():
    md = to_markdown(_res(required=False, found=False))
    assert "- [ ] 계약이행증권 [해당 시]" in md
    assert "(공고.pdf p4 §6.바) “필요한 경우”" in md
    assert "인용문이 원문과 다름" in md


def test_multi_backend_writes_per_backend_and_main_is_llamacpp(tmp_path):
    results = {"claude:sonnet": [_res("claude:sonnet")], "llamacpp": [_res("llamacpp"), _res("llamacpp")]}
    export_results(results, tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["result.json", "result.md", "result_claude_sonnet.json", "result_claude_sonnet.md",
                     "result_llamacpp.json", "result_llamacpp.md"]
    assert json.loads((tmp_path / "result.json").read_text())["model"] == "m"


def test_run_dir_gets_all_files_and_outputs_only_final(tmp_path):
    out, run = tmp_path / "outputs", tmp_path / "outputs" / "runs" / "x"
    run.mkdir(parents=True)
    export_results({"claude:sonnet": [_res("claude:sonnet")], "llamacpp": [_res("llamacpp")]}, out, run)
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["result.json", "result.md"]
    assert sorted(p.name for p in (run / "results").iterdir()) == [
        "result.json", "result.md", "result_claude_sonnet.json", "result_claude_sonnet.md",
        "result_llamacpp.json", "result_llamacpp.md"]


def test_failed_first_run_is_skipped(tmp_path, capsys):
    (tmp_path / "result.json").write_text("{}")  # 이전 실행의 파일
    export_results({"llamacpp": [{"failed": True, "error": "서버에 연결하지 못함", "meta": {}}]}, tmp_path)
    assert not (tmp_path / "result.json").exists()
    assert "실패(서버에 연결하지 못함)" in capsys.readouterr().err


def test_ground_marks_repaired_line_id():
    lines = [Line("L001", "공고.pdf", 1, "1.가", "가. 요청내역: 제품사양서 참조"),
             Line("L002", "공고.pdf", 1, "1.나", "나. 납품기한: 2026.12.18.(금)")]
    raw = {"qualifications": [{"text": "x", "evidence": [{"line": "L999", "quote": "납품기한"}]}], "documents": []}
    ev = ground(raw, lines)["qualifications"][0]["evidence"][0]
    assert ev["line"] == "L002" and ev["line_repaired"] is True and ev["line_given"] == "L999"


def test_quote_diff_points_at_the_changed_part():
    from bidx.report import quote_diff
    src = "※ <소기업·소상공인확인서>는 중소기업 공공구매 종합정보망(http://smpp.go.kr)에서 확인하며, 확인이 되지 않을 경우 입찰참가 자격이 없습니다."
    assert '[원문 "이 " → 인용 ""]' in quote_diff("확인되지 않을 경우 입찰참가 자격이 없습니다.", src)


def test_summary_shows_full_source_line_and_diff_for_quote_mismatch():
    import json as _j
    from pathlib import Path as _P
    from bidx.report import summarize
    gold = _j.loads((_P(__file__).resolve().parent.parent / "answer_key" / "gold.json").read_text(encoding="utf-8"))
    doc = gold["source_doc"]
    ev = lambda sec, page, q, ok, line: [{"doc": doc, "page": page, "section": sec, "line": line, "quote": q, "quote_found": ok}]
    res = {"qualifications": [{"text": g["text"], "evidence": ev(g["section"], g["page"], g["keywords"][0], True, "L000")}
                              for g in gold["qualifications"]],
           "documents": []}
    res["qualifications"][1]["evidence"] = ev("3.나", 2, "확인되지 않을 경우 입찰참가 자격이 없습니다.", False, "L025")
    out = summarize(res, gold)
    assert "원문 L025: \"※ <소기업·소상공인확인서>는" in out
    assert '[원문 "이 " → 인용 ""]' in out
