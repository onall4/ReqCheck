"""统计 .cache/llm-deepseek/ 中的调用次数、token、耗时和费用（RQ4）。

单价为 deepseek-flash 平时段，美元 / 百万 token（https://api-docs.deepseek.com/quick_start/pricing，2026-12-19）。
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

HIT, MISS, OUT = 0.003, 0.15, 0.6
sys.stdout.reconfigure(encoding="utf-8")
g = defaultdict(list)
for p in (Path(__file__).resolve().parents[1] / ".cache" / "llm-deepseek").glob("*.json"):
    r = json.loads(p.read_text(encoding="utf-8"))
    g[(r["model"], r["tag"].split(":")[0])].append(r["usage"])
print("| 模型 | 阶段 | 调用 | 输入（命中缓存） | 输出 | 平均秒 | 美元 |\n| --- | --- | --- | --- | --- | --- | --- |")
total = defaultdict(float)
for (m, t), us in sorted(g.items()):
    i, h, o = (sum(u.get(k, 0) for u in us) for k in ("prompt_tokens", "prompt_cache_hit_tokens", "completion_tokens"))
    cost = (h * HIT + (i - h) * MISS + o * OUT) / 1e6
    total[m] += cost
    print(f"| {m} | {t} | {len(us)} | {i}（{h}） | {o} | {sum(u['seconds'] for u in us) / len(us):.1f} | {cost:.4f} |")
print({k: round(v, 4) for k, v in total.items()})
