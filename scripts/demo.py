"""实跑演示：同分跨批 + 中途重跑。

用法：先启动服务（uvicorn app.main:app --port 8000 或 docker compose up），再执行
    python scripts/demo.py [base_url]
"""
from __future__ import annotations

import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
C = httpx.Client(base_url=BASE, timeout=10)


def show(title, payload):
    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def batch(rid, rank, attempt, entries, done=False):
    r = C.post(f"/rounds/{rid}/batches",
               json={"rank": rank, "attempt": attempt, "entries": entries, "done": done})
    return r


def e(score, pos, neg):
    return {"score": score, "pos": pos, "neg": neg}


def brief(s):
    """只保留关键字段，便于阅读。"""
    return {
        "complete": s["complete"],
        "watermark": s["watermark"],
        "arrived_segments": s["arrived"]["segments"],
        "pair_score_total": s["arrived"]["pair_score_total"],
        "mean_pair_score": s["arrived"]["mean_pair_score"],
        "auc": s["auc"],
        "auc_note": s["auc_note"],
    }


def brute_auc(pos, neg):
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


print("########## 场景 A：同分跨批 + 到齐水位 ##########")
rid = C.post("/rounds", json={"num_ranks": 2}).json()["round_id"]
print("round_id =", rid)

batch(rid, 0, 1, [e(0.9, 1, 0), e(0.8, 1, 1)])
show("rank0 报了 0.9/0.8，rank1 未报 → 无到齐分数", brief(C.get(f"/rounds/{rid}/summary").json()))

batch(rid, 1, 1, [e(0.95, 0, 1), e(0.85, 1, 0)])
show("rank1 报到 0.85 → 水位 0.85，仅 0.95/0.9 到齐", brief(C.get(f"/rounds/{rid}/summary").json()))

batch(rid, 0, 1, [e(0.8, 2, 0), e(0.7, 0, 2)])  # 0.8 同分跨批续报
show("rank0 同分 0.8 跨批续报并下探 0.7 → 水位仍 0.85", brief(C.get(f"/rounds/{rid}/summary").json()))

batch(rid, 1, 1, [e(0.85, 1, 1), e(0.6, 0, 1)])  # 0.85 同分跨批续报
show("rank1 同分 0.85 跨批续报并下探 0.6 → 水位 0.7，0.8/0.85 到齐",
     brief(C.get(f"/rounds/{rid}/summary").json()))

batch(rid, 0, 1, [e(0.7, 1, 0), e(0.5, 0, 1)], done=True)
batch(rid, 1, 1, [], done=True)
s = C.get(f"/rounds/{rid}/summary").json()
show("双方末批结束 → 收齐，输出 AUC", brief(s))
pos = [0.9, 0.8, 0.8, 0.8, 0.7, 0.85, 0.85]
neg = [0.8, 0.7, 0.7, 0.5, 0.95, 0.85, 0.6]
print("本地暴力对拍 AUC =", brute_auc(pos, neg), "| 服务返回 =", s["auc"])

print("\n########## 场景 B：中途重跑（换发 attempt） ##########")
rid = C.post("/rounds", json={"num_ranks": 2}).json()["round_id"]
print("round_id =", rid)
batch(rid, 0, 1, [e(0.9, 2, 1), e(0.6, 1, 1)], done=True)
batch(rid, 1, 1, [e(0.8, 0, 2)])  # rank1 发现数据有误，需要重跑

show("给 rank1 换发 attempt", C.post(f"/rounds/{rid}/ranks/1/reissue").json())

r = batch(rid, 1, 1, [e(0.7, 1, 0)])
print(f"旧 attempt 迟到批次 → HTTP {r.status_code}: {r.json()['detail']}")

s = C.get(f"/rounds/{rid}/summary").json()
show("rank0 数据保留无需重报；rank1 旧批已撤", s["ranks"])

batch(rid, 1, 2, [e(0.8, 1, 1), e(0.5, 0, 1)], done=True)  # 新 attempt 重报订正数据
s = C.get(f"/rounds/{rid}/summary").json()
show("rank1 用 attempt=2 重报并结束 → 收齐", brief(s))
print("本地暴力对拍 AUC =", brute_auc([0.9, 0.9, 0.6, 0.8], [0.9, 0.6, 0.8, 0.5]),
      "| 服务返回 =", s["auc"])

print("\n########## 场景 C：缺负例时说明无法计算 ##########")
rid = C.post("/rounds", json={"num_ranks": 1}).json()["round_id"]
batch(rid, 0, 1, [e(0.9, 3, 0), e(0.4, 2, 0)], done=True)
show("只有正例的一轮", brief(C.get(f"/rounds/{rid}/summary").json()))
