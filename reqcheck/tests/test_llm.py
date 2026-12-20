"""DeepSeekClient：用 httpx.MockTransport 模拟接口，不发出真实请求。"""

import json

import httpx
import pytest

from reqcheck.llm import DeepSeekClient, LLMError


def _client(handler, **kw):
    return DeepSeekClient(api_key="test-key", transport=httpx.MockTransport(handler), **kw)


def _ok(content, finish="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]})


def test_request_shape_and_sampling_temperature():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.url.path, req.headers["authorization"], json.loads(req.content)))
        return _ok('{"a": 1}')

    c = _client(handler)
    assert c.complete(system="S", user="U", schema={"type": "object"}, sample=0) == '{"a": 1}'
    c.complete(system="S", user="U", schema=None, sample=2)
    (path, auth, body0), (_, _, body2) = seen
    assert path == "/chat/completions" and auth == "Bearer test-key"
    assert body0["model"] == "deepseek-flash"
    assert body0["messages"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert body0["response_format"] == {"type": "json_object"} and body0["temperature"] == 0.0
    assert body0["thinking"] == {"type": "disabled"}  # 接口默认开启思考模式，必须显式关闭
    assert "response_format" not in body2 and body2["temperature"] == 1.0  # 后续采样使用更高温度


@pytest.mark.parametrize("status,needle", [(401, "认证失败"), (402, "余额不足"), (429, "限流"), (500, "500")])
def test_http_errors(status, needle):
    c = _client(lambda req: httpx.Response(status, text="err"), retries=0)
    with pytest.raises(LLMError, match=needle):
        c.complete(system="S", user="U")


def test_truncation_and_bad_payload():
    with pytest.raises(LLMError, match="截断"):
        _client(lambda req: _ok("{", finish="length")).complete(system="S", user="U")
    with pytest.raises(LLMError, match="无法解析"):
        _client(lambda req: httpx.Response(200, json={"oops": 1})).complete(system="S", user="U")


def test_missing_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(LLMError, match="DEEPSEEK_API_KEY"):
        DeepSeekClient()


def test_pipeline_runs_on_deepseek_client():
    """流水线只依赖 complete()：用假的 DeepSeek 接口复用 car.md 的固定回复，跑通完整分析。"""
    from fake_llm import handler as fake
    from reqcheck.pipeline import analyze
    from conftest import EXAMPLES

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        tag = _tag_of(system, user)
        sample = 0 if body["temperature"] == 0.0 else 1
        return _ok(fake(tag, system, user, sample))

    a = analyze((EXAMPLES / "car.md").read_text(encoding="utf-8"), _client(handler), samples=2)
    assert [r.id for r in a.spec.formalized()] == ["R1", "R2"]


def _tag_of(system: str, user: str) -> str:
    first = user.splitlines()[0]
    item = first.split("：", 1)[1] if first.startswith("编号") else ""
    if "复核需求冲突检测工具 ReqCheck 的术语表" in system:
        return "glossary-review"
    if "修补需求冲突检测工具 ReqCheck 的术语表" in system:
        return "glossary-repair"
    if "建立术语模型" in system:
        return "terms"
    if "领域假设" in system and "翻译为逻辑表达式" in system:
        return f"assumption:{item}"
    if "独立编写测试用例" in system:
        return f"tests:{item}"
    return f"formalize:{item}"


def test_retry_and_usage(monkeypatch, tmp_path):
    """限流后重试成功；用量随记录保存；思考模式使用单独的缓存标识。"""
    from reqcheck.llm import CachedClient

    monkeypatch.setattr("time.sleep", lambda s: None)
    replies = [httpx.Response(429, text="busy"),
               httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                                         "usage": {"completion_tokens": 7}})]
    c = _client(lambda req: replies.pop(0), thinking=True)
    assert c.model_id == "deepseek-flash+thinking"
    assert CachedClient(c, tmp_path).complete(system="S", user="U") == "{}"
    record = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert record["usage"]["completion_tokens"] == 7
