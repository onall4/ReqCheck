"""LLM 接入层。

流水线只依赖 LLMClient 协议，便于替换模型或在测试中使用 FakeClient。
默认实现 AnthropicClient 调用 Claude；CachedClient 把每次请求和响应按内容哈希
保存到磁盘，既节省费用，也让每条检测结论可以复查（选题报告 3.1 节）。
"""

# 本文件的结构：
#   LLMClient           协议（接口）：任何有 complete() 方法的类都能当 LLM 用
#   AnthropicClient     直接调用 Claude API
#   DeepSeekClient      直接调用 DeepSeek API
#   CachedClient        包在其他客户端外面：先查磁盘缓存，没有再真正调用
#   QueueClient         待回答队列：不调用任何 API，把请求写到磁盘，等外部作答（默认模式）
#   FakeClient          测试用，由测试代码决定返回什么
#   ask_json            所有模块请求 LLM 的统一入口：要求 JSON、校验、不合格就带着错误重试
#
# 调用关系：extract / verify / explain → ask_json → client.complete()

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    # LLM 调用失败（认证、限流、多次重试仍不合法等）。流水线捕获后记为待澄清或备注，不中断整体流程
    pass


class LLMClient(Protocol):
    # Protocol 是“结构化类型”：不需要继承，只要有同名属性和方法就算实现了这个接口（鸭子类型）
    model_id: str  # 模型标识，参与缓存键：换模型后不会误用旧模型的缓存

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        """返回模型的文本输出。sample 用于多次采样：不同的 sample 视为不同的请求。"""
        ...


class AnthropicClient:
    """调用 Claude Messages API。凭据从环境读取（ANTHROPIC_API_KEY 或 `ant auth login` 的配置）。"""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", max_tokens: int = 16000,
                 structured: bool = True):
        # 在函数内导入：只有真正使用 Claude 时才需要 anthropic 包，其他模式不受影响
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model_id = model
        self.effort = effort  # 思考力度：low / medium / high / max
        self.max_tokens = max_tokens
        self.structured = structured  # 是否使用 API 的结构化输出（按 JSON Schema 约束生成）
        # API 不接受的 schema（记为 JSON 字符串），之后遇到同一 schema 直接跳过结构化输出，免得每次都先失败一次
        self._schema_rejected: set[str] = set()

    def _create(self, system: str, user: str, output_config: dict):
        """发送一次 Messages API 请求。"""
        return self.client.beta.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            # 模型因安全分类器拒绝时，由服务端自动换用合适的模型重试
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},  # 由模型自行决定思考多少
            output_config=output_config,
            cache_control={"type": "ephemeral"},  # 服务端提示词缓存：相同的长 system 提示词重复发送时更便宜
            system=system,
            messages=[{"role": "user", "content": user}],
        )

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        a = self._anthropic
        output_config: dict = {"effort": self.effort}
        key = json.dumps(schema, sort_keys=True) if schema else ""  # schema 的规范化字符串，用作集合键
        # 有 schema 且未被拒绝过时，让 API 按 schema 约束输出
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
        # 把各种 SDK 异常统一转成带中文说明的 LLMError，上层只需处理一种异常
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
        # 响应由多个内容块组成（思考块、文本块等），只拼接文本块
        return "".join(b.text for b in resp.content if b.type == "text")


class DeepSeekClient:
    """调用 DeepSeek 的 Chat Completions 接口（与 OpenAI 格式兼容）。密钥从 DEEPSEEK_API_KEY 读取。

    多次采样时，第 1 次（sample=0）用 temperature 0，之后用 sample_temperature，使采样之间真正有差异。
    请求带 schema 时启用 JSON 模式（response_format=json_object），输出仍由 ask_json 统一校验。
    """

    def __init__(self, model: str = "deepseek-flash", api_key: Optional[str] = None,
                 base_url: str = "https://api.deepseek.com", timeout: float = 600.0, max_tokens: int = 32000,
                 sample_temperature: float = 1.0, transport=None, thinking: bool = False, retries: int = 4):
        import os

        import httpx

        self._httpx = httpx
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise LLMError("未找到 DeepSeek API 密钥：请设置环境变量 DEEPSEEK_API_KEY")
        self.model = model
        self.thinking = thinking
        # 思考模式会改变输出，所以写进 model_id，使两种模式的缓存互不混用
        self.model_id = f"{model}+thinking" if thinking else model
        self.max_tokens = max_tokens
        self.sample_temperature = sample_temperature
        self.retries = retries  # 限流、服务端错误、网络错误时的重试次数
        self.last_usage: Optional[dict] = None  # 最近一次调用的 token 用量与耗时，由 CachedClient 存入记录
        # transport 参数供测试注入模拟的网络层（tests/test_llm.py），正常使用时为 None
        self.client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport,
                                   headers={"Authorization": f"Bearer {self.api_key}"})

    def complete(self, *, system: str, user: str, schema: Optional[dict] = None, tag: str = "",
                 sample: int = 0) -> str:
        body: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
            # 接口默认开启思考模式，而思考模式下 temperature 不起作用，所以必须显式指定
            "thinking": {"type": "enabled" if self.thinking else "disabled"},
            # 第 1 次取最稳定的输出；之后提高随机性，多次采样等价性检查才有意义（全是 0 会得到相同结果）
            "temperature": 0.0 if sample == 0 else self.sample_temperature,
            "stream": False,
        }
        if schema is not None:
            body["response_format"] = {"type": "json_object"}  # 提示词中已含 “JSON” 字样，满足 JSON 模式的要求
        start = time.perf_counter()
        for attempt in range(self.retries + 1):
            last = attempt == self.retries
            try:
                r = self.client.post("/chat/completions", json=body)
            except self._httpx.HTTPError as ex:
                if last:
                    raise LLMError(f"[{tag}] 无法连接 DeepSeek API：{ex}") from ex
            else:
                if last or not (r.status_code == 429 or r.status_code >= 500):
                    break
            time.sleep(2 ** attempt)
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
        self.last_usage = {**(r.json().get("usage") or {}), "seconds": round(time.perf_counter() - start, 2)}
        if choice.get("finish_reason") == "length":  # 因长度上限停止：输出不完整，JSON 多半解析不了
            raise LLMError(f"[{tag}] 输出超过 max_tokens 被截断")
        return text


def cache_key(model_id: str, system: str, user: str, schema: Optional[dict], sample: int) -> str:
    # 缓存键 = 请求全部内容的 SHA-256 哈希前 20 位。
    # 任何一处不同（换模型、改提示词、改 schema、第几次采样）都会得到新键，不会误用旧答案。
    # 反过来，提示词或 schema 哪怕只改一个字，旧缓存也全部失效，需要重新作答。
    payload ={"model": model_id, "system": system, "user": user, "schema": schema, "sample": sample}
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
        if path.exists():  # 命中缓存：直接返回上次的输出
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        # 未命中：交给内层客户端真正调用，并把完整的输入输出存盘，便于复查
        text = self.inner.complete(system=system, user=user, schema=schema, tag=tag, sample=sample)
        record = {"tag": tag, "model": self.model_id, "sample": sample, "system": system, "user": user, "text": text}
        if usage := getattr(self.inner, "last_usage", None):
            record["usage"] = usage
        _write_record(path, record)
        return text


class PendingLLM(Exception):
    """有 LLM 请求进入了待回答队列，需要外部作答后重新运行。"""

    # 队列模式的工作方式（见 reqcheck/README.md“LLM 来源”）：
    #   1. 运行 analyze，遇到没有答案的请求就写入 pending/ 并抛出本异常，命令以退出码 3 结束；
    #   2. 外部作答者用 `reqcheck queue` 命令读取请求、写回答案（答案存入缓存目录）；
    #   3. 重新运行同一命令，这次请求能从缓存读到答案，流程推进到下一阶段。
    # pipeline.analyze 会先收集同一阶段的全部请求，再一起抛出，这样每轮可以批量作答。

    def __init__(self, keys: list[str]):
        super().__init__(f"{len(keys)} 个 LLM 请求等待回答")
        self.keys = keys  # 等待回答的请求的缓存键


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
        if path.exists():  # 已经作答过：直接返回答案
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        # 还没有答案：登记到待回答队列（已登记过就不重复写），然后通知调用方“需要等待”
        pending = self.pending_dir / f"{key}.json"
        if not pending.exists():
            _write_record(pending, {"key": key, "tag": tag, "model": self.model_id, "sample": sample,
                                    "system": system, "user": user})
        raise PendingLLM([key])

    def pending(self) -> list[dict]:
        # 列出全部待回答请求（供 `reqcheck queue list / dump` 使用）
        if not self.pending_dir.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.pending_dir.glob("*.json"))]

    def answer(self, key: str, text: str) -> None:
        # 写回一个答案：把请求记录加上 text 存入缓存目录，并从队列中删除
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
        self.calls.append({"tag": tag, "system": system, "user": user, "sample": sample})  # 记录调用，供测试断言
        return self.handler(tag, system, user, sample)


# 类型变量：ask_json 传入哪个 Pydantic 模型类，就返回该类的实例（便于编辑器推断类型）
T = TypeVar("T", bound=BaseModel)

# 匹配 Markdown 代码块 ```json ... ```；re.S 让 . 也能匹配换行
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> str:
    # 从模型输出中取出 JSON 对象：模型有时会在 JSON 前后加解释文字或套上代码块。
    # 先去掉代码块外壳，再取第一个 { 到最后一个 } 之间的内容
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
    # 参数说明：
    #   model     期望的输出格式（Pydantic 类），其 JSON Schema 一并发给模型
    #   validate  格式之外的业务校验（变量是否存在、类型是否匹配等），返回错误列表，空列表表示通过
    #   tag       请求标签，如 "formalize:R1"，用于缓存记录、日志和队列中筛选
    schema = model.model_json_schema()
    prompt = user
    errors: list[str] = []
    for _ in range(max_attempts):
        text = client.complete(system=system, user=prompt, schema=schema, tag=tag, sample=sample)
        try:
            # 第一关：能否解析成 JSON，且符合 Pydantic 模型（字段、类型、取值范围）
            obj = model.model_validate_json(extract_json(text))
        except (ValidationError, ValueError) as ex:
            errors = [str(ex)[:3000]]  # 截断过长的报错，避免重试提示词膨胀
        else:
            # 第二关：业务校验
            errors = validate(obj) if validate else []
            if not errors:
                return obj
        # 不合格：在原始 user 提示后附上错误清单和上一次的输出，让模型修正后重新输出。
        # 每次都基于原始 user 重新拼接，不会把历次错误越叠越长
        prompt = (f"{user}\n\n你上一次的输出存在以下问题，请修正后重新输出完整的 JSON：\n"
                  + "\n".join(f"- {e}" for e in errors) + f"\n\n上一次的输出：\n{text}")
    raise LLMError(f"[{tag}] {max_attempts} 次尝试后仍未得到合法输出：{'; '.join(errors)}")
