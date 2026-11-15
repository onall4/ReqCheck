"""LLM 接入层。

流水线只依赖 LLMClient 协议，便于替换模型或在测试中使用 FakeClient。
默认实现 AnthropicClient 调用 Claude；CachedClient 把每次请求和响应按内容哈希
保存到磁盘，既节省费用，也让每条检测结论可以复查（选题报告 3.1 节）。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model_id: str

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        """返回模型的文本输出。sample 用于多次采样：不同的 sample 视为不同的请求。"""
        ...


class AnthropicClient:
    """调用 Claude Messages API。凭据从环境读取（ANTHROPIC_API_KEY 或 `ant auth login` 的配置）。"""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", max_tokens: int = 16000,
                 structured: bool = True):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model_id = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.structured = structured
        self._schema_rejected: set[str] = set()

    def _create(self, system: str, user: str, output_config: dict):
        return self.client.beta.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            # 模型因安全分类器拒绝时，由服务端自动换用合适的模型重试
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config=output_config,
            cache_control={"type": "ephemeral"},
            system=system,
            messages=[{"role": "user", "content": user}],
        )

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        a = self._anthropic
        output_config: dict = {"effort": self.effort}
        key = json.dumps(schema, sort_keys=True) if schema else ""
        if schema and self.structured and key not in self._schema_rejected:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        try:
            try:
                resp = self._create(system, user, output_config)
            except a.BadRequestError:
                if "format" not in output_config:
                    raise
                # 结构化输出不接受该 schema（如递归定义）时，退回为提示词约束 + 本地校验
                self._schema_rejected.add(key)
                output_config.pop("format")
                resp = self._create(system, user, output_config)
        except a.AuthenticationError as ex:
            raise LLMError("Claude API 认证失败：请设置 ANTHROPIC_API_KEY 或运行 `ant auth login`") from ex
        except TypeError as ex:
            if "authentication" not in str(ex):
                raise
            raise LLMError("未找到 Claude API 凭据：请设置 ANTHROPIC_API_KEY 或运行 `ant auth login`") from ex
        except a.RateLimitError as ex:
            raise LLMError(f"Claude API 限流，请稍后重试：{ex.message}") from ex
        except a.APIStatusError as ex:
            raise LLMError(f"Claude API 错误（{ex.status_code}）：{ex.message}") from ex
        except a.APIConnectionError as ex:
            raise LLMError(f"无法连接 Claude API：{ex}") from ex

        if resp.stop_reason == "refusal":
            raise LLMError(f"[{tag}] 模型拒绝了该请求")
        if resp.stop_reason == "max_tokens":
            raise LLMError(f"[{tag}] 输出超过 max_tokens 被截断")
        return "".join(b.text for b in resp.content if b.type == "text")


class DeepSeekClient:
    """调用 DeepSeek 的 Chat Completions 接口（与 OpenAI 格式兼容）。密钥从 DEEPSEEK_API_KEY 读取。

    多次采样时，第 1 次（sample=0）用 temperature 0，之后用 sample_temperature，使采样之间真正有差异。
    请求带 schema 时启用 JSON 模式（response_format=json_object），输出仍由 ask_json 统一校验。
    """

    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None,
                 base_url: str = "https://api.deepseek.com", timeout: float = 180.0, max_tokens: int = 8000,
                 sample_temperature: float = 1.0, transport=None):
        import os

        import httpx

        self._httpx = httpx
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise LLMError("未找到 DeepSeek API 密钥：请设置环境变量 DEEPSEEK_API_KEY")
        self.model_id = model
        self.max_tokens = max_tokens
        self.sample_temperature = sample_temperature
        self.client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport,
                                   headers={"Authorization": f"Bearer {self.api_key}"})

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        body: dict = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
            "temperature": 0.0 if sample == 0 else self.sample_temperature,
            "stream": False,
        }
        if schema is not None:
            body["response_format"] = {"type": "json_object"}  # 提示词中已含 “JSON” 字样，满足 JSON 模式的要求
        try:
            r = self.client.post("/chat/completions", json=body)
        except self._httpx.HTTPError as ex:
            raise LLMError(f"[{tag}] 无法连接 DeepSeek API：{ex}") from ex
        if r.status_code == 401:
            raise LLMError("DeepSeek API 认证失败：请检查 DEEPSEEK_API_KEY")
        if r.status_code == 402:
            raise LLMError("DeepSeek API 账户余额不足")
        if r.status_code == 429:
            raise LLMError("DeepSeek API 限流，请稍后重试")
        if r.status_code >= 400:
            raise LLMError(f"DeepSeek API 错误（{r.status_code}）：{r.text[:500]}")
        try:
            choice = r.json()["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError) as ex:
            raise LLMError(f"[{tag}] DeepSeek API 返回了无法解析的响应：{r.text[:500]}") from ex
        if choice.get("finish_reason") == "length":
            raise LLMError(f"[{tag}] 输出超过 max_tokens 被截断")
        return text


def cache_key(model_id: str, system: str, user: str, schema: Optional[dict], sample: int) -> str:
    payload = {"model": model_id, "system": system, "user": user, "schema": schema, "sample": sample}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


class CachedClient:
    """按 (模型, system, user, schema, sample) 的哈希缓存响应，并保存完整的输入输出。"""

    def __init__(self, inner: LLMClient, cache_dir: str | Path = ".cache/llm"):
        self.inner = inner
        self.model_id = inner.model_id
        self.dir = Path(cache_dir)

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        path = self.dir / f"{cache_key(self.model_id, system, user, schema, sample)}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        text = self.inner.complete(system=system, user=user, schema=schema, tag=tag, sample=sample)
        _write_record(path, {"tag": tag, "model": self.model_id, "sample": sample, "system": system, "user": user,
                             "text": text})
        return text


class PendingLLM(Exception):
    """有 LLM 请求进入了待回答队列，需要外部作答后重新运行。"""

    def __init__(self, keys: list[str]):
        super().__init__(f"{len(keys)} 个 LLM 请求等待回答")
        self.keys = keys


class QueueClient:
    """待回答队列：未缓存的请求写入 <cache>/pending/，由外部（如 Claude Code 子会话）作答后写回缓存。

    作答方只应依据请求中的 system 与 user 内容回答，回答文本即模型的原始输出。
    """

    def __init__(self, cache_dir: str | Path = ".cache/llm", model_id: str = "claude-code-session"):
        self.model_id = model_id
        self.dir = Path(cache_dir)
        self.pending_dir = self.dir / "pending"

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        key = cache_key(self.model_id, system, user, schema, sample)
        path = self.dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        pending = self.pending_dir / f"{key}.json"
        if not pending.exists():
            _write_record(pending, {"key": key, "tag": tag, "model": self.model_id, "sample": sample,
                                    "system": system, "user": user})
        raise PendingLLM([key])

    def pending(self) -> list[dict]:
        if not self.pending_dir.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.pending_dir.glob("*.json"))]

    def answer(self, key: str, text: str) -> None:
        pending = self.pending_dir / f"{key}.json"
        if not pending.exists():
            raise KeyError(f"待回答队列中没有 {key}")
        record = json.loads(pending.read_text(encoding="utf-8"))
        record["text"] = text
        _write_record(self.dir / f"{key}.json", record)
        pending.unlink()


class FakeClient:
    """测试用：handler(tag, system, user, sample) -> 文本。"""

    model_id = "fake"

    def __init__(self, handler: Callable[[str, str, str, int], str]):
        self.handler = handler
        self.calls: list[dict] = []

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        self.calls.append({"tag": tag, "system": system, "user": user, "sample": sample})
        return self.handler(tag, system, user, sample)


T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> str:
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("输出中没有 JSON 对象")
    return text[start:end + 1]


def ask_json(client: LLMClient, *, system: str, user: str, model: type[T], tag: str, sample: int = 0,
             validate: Optional[Callable[[T], list[str]]] = None, max_attempts: int = 3) -> T:
    """请求 JSON 输出并校验；不合法时带着错误信息重新生成（选题报告 3.2 节）。"""
    schema = model.model_json_schema()
    prompt = user
    errors: list[str] = []
    for _ in range(max_attempts):
        text = client.complete(system=system, user=prompt, schema=schema, tag=tag, sample=sample)
        try:
            obj = model.model_validate_json(extract_json(text))
        except (ValidationError, ValueError) as ex:
            errors = [str(ex)[:3000]]
        else:
            errors = validate(obj) if validate else []
            if not errors:
                return obj
        prompt = (f"{user}\n\n你上一次的输出存在以下问题，请修正后重新输出完整的 JSON：\n"
                  + "\n".join(f"- {e}" for e in errors) + f"\n\n上一次的输出：\n{text}")
    raise LLMError(f"[{tag}] {max_attempts} 次尝试后仍未得到合法输出：{'; '.join(errors)}")
