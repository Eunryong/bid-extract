"""llama.cpp 응답 처리(bidx/extract.call_llamacpp) 시험. 서버 대신 가짜 응답을 쓴다."""
import pytest

import bidx.extract as ex


class _Resp:
    def __init__(self, body):
        self._b = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._b


def _fake(monkeypatch, finish, content, reasoning=None):
    msg = {"content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    body = {"model": "m", "choices": [{"finish_reason": finish, "message": msg}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
    monkeypatch.setattr(ex.requests, "post", lambda *a, **k: _Resp(body))


def test_truncated_output_is_reported_as_truncation(monkeypatch):
    _fake(monkeypatch, "length", '{"qualifications": [')
    with pytest.raises(ex.TruncatedOutput, match="finish_reason=length"):
        ex.call_llamacpp("s", "u", url="http://x")


def test_reasoning_is_kept_and_finish_reason_recorded(monkeypatch):
    _fake(monkeypatch, "stop", '{"qualifications": [], "documents": []}', reasoning="생각")
    out, meta = ex.call_llamacpp("s", "u", url="http://x")
    assert out["_reasoning"] == "생각"
    assert meta["thinking"] is True
    assert meta["finish_reason"] == "stop" and meta["reasoning_chars"] == 2


def test_parse_backend_temperature():
    assert ex.parse_backend("llamacpp") == ("llamacpp", 0.0)
    assert ex.parse_backend("llamacpp@0.7") == ("llamacpp", 0.7)
    assert ex.parse_backend("claude:sonnet") == ("claude:sonnet", None)
    with pytest.raises(ValueError):
        ex.parse_backend("llamacpp@abc")


def test_temperature_and_seed_are_sent_and_recorded(monkeypatch):
    sent = {}
    body = {"model": "m", "choices": [{"finish_reason": "stop", "message": {"content": '{"qualifications": [], "documents": []}'}}],
            "usage": {}}

    def post(url, json, timeout):
        sent.update(json)
        return _Resp(body)

    monkeypatch.setattr(ex.requests, "post", post)
    _, meta = ex.call_llamacpp("s", "u", url="http://x", temperature=0.6, seed=2)
    assert sent["temperature"] == 0.6 and sent["seed"] == 2
    assert "chat_template_kwargs" not in sent  # think 생략 → 서버 설정
    assert meta["temperature"] == 0.6 and meta["seed"] == 2 and meta["think_requested"] == "server"
    ex.call_llamacpp("s", "u", url="http://x", think=False)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
