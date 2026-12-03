"""实跑演示：同分跨批 + 中途重跑 + 停跑判定（停跑 / 继续跑 / 核算时换发）。

用法：先启动服务（uvicorn app.main:app --port 8000 或 docker compose up --build），再执行
    python scripts/demo.py [base_url]

演示场景：
  A. 同分跨批 + 到齐水位（旧功能回归）
  B. 中途重跑（换发 attempt，旧批次拒收）
  C. 只有正例时 AUC 无法计算
  D. 停跑触发：到齐高分段证明上界严格低于下限 → POST /stop 停跑，
     查询显示 stopped 与冻结上界、auc=null，此后上报/换发 409
  E. 继续跑：上界不低于下限 → 申请停跑被拒，补齐清单收齐后照常输出最终 AUC
  F. 核算时换发：attempt=1 的绝望上界 0.1 只是核算视图；换发清空旧 attempt 后
     上界回到 1.0，旧 attempt 迟到批次 409；新 attempt 优质数据收齐
"""
from __future__ import annotations

import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
C = httpx.Client(base_url=BASE, timeout=10)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def show(title, payload):
    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def batch(rid, rank, attempt, entries, done=False):
    r = C.post(f"/rounds/{rid}/batches",
               json={"rank": rank, "attempt": attempt, "entries": entries, "done": done})
    return r


def create(payload):
    r = C.post("/rounds", json=payload)
    r.raise_for_status()
    return r.json()["round_id"]


def stop(rid):
    return C.post(f"/rounds/{rid}/stop")


def e(score, pos, neg):
    return {"score": score, "pos": pos, "neg": neg}


def brief(s):
    """只保留关键字段，便于阅读。"""
    out = {
        "complete": s["complete"],
        "watermark": s["watermark"],
        "arrived_segments": s["arrived"]["segments"],
        "pair_score_total": s["arrived"]["pair_score_total"],
        "mean_pair_score": s["arrived"]["mean_pair_score"],
        "auc": s["auc"],
        "auc_note": s["auc_note"],
        "stop_enabled": s["stop_enabled"],
        "stopped": s["stopped"],
        "stop_status": s["stop_status"],
        "stop": None,
    }
    if s.get("stop"):
        out["stop"] = {
            "status": s["stop"]["status"],
            "min_auc": s["stop"]["min_auc"],
            "upper_bound": s["stop"]["upper_bound"],
            "upper_bound_at_stop": s["stop"]["upper_bound_at_stop"],
            "strictly_below_floor": s["stop"]["strictly_below_floor"],
            "reason": s["stop"]["reason"],
        }
    return out


def brute_auc(pos, neg):
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


# 健康检查
r = C.get("/")
r.raise_for_status()
print(f"服务已连接：{BASE}（{r.json()['service']}）；交互式文档见 {BASE}/docs")

print("########## 场景 A：同分跨批 + 到齐水位 ##########")
rid = create({"num_ranks": 2})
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
check("场景A AUC 与暴力对拍一致", abs(s["auc"] - brute_auc(pos, neg)) < 1e-12)

print("\n########## 场景 B：中途重跑（换发 attempt） ##########")
rid = create({"num_ranks": 2})
print("round_id =", rid)
batch(rid, 0, 1, [e(0.9, 2, 1), e(0.6, 1, 1)], done=True)
batch(rid, 1, 1, [e(0.8, 0, 2)])  # rank1 发现数据有误，需要重跑

show("给 rank1 换发 attempt", C.post(f"/rounds/{rid}/ranks/1/reissue").json())

r = batch(rid, 1, 1, [e(0.7, 1, 0)])
print(f"旧 attempt 迟到批次 → HTTP {r.status_code}: {r.json()['detail']}")
check("场景B 旧 attempt 迟到批次 409", r.status_code == 409)

s = C.get(f"/rounds/{rid}/summary").json()
show("rank0 数据保留无需重报；rank1 旧批已撤", s["ranks"])

batch(rid, 1, 2, [e(0.8, 1, 1), e(0.5, 0, 1)], done=True)  # 新 attempt 重报订正数据
s = C.get(f"/rounds/{rid}/summary").json()
show("rank1 用 attempt=2 重报并结束 → 收齐", brief(s))
expected_b = brute_auc([0.9, 0.9, 0.6, 0.8], [0.9, 0.6, 0.8, 0.5])
print("本地暴力对拍 AUC =", expected_b, "| 服务返回 =", s["auc"])
check("场景B 重跑后 AUC 与暴力对拍一致", abs(s["auc"] - expected_b) < 1e-12)

print("\n########## 场景 C：缺负例时说明无法计算（未启用停跑） ##########")
rid = create({"num_ranks": 1})
batch(rid, 0, 1, [e(0.9, 3, 0), e(0.4, 2, 0)], done=True)
s = C.get(f"/rounds/{rid}/summary").json()
show("只有正例的一轮", brief(s))
check("场景C auc=null 且说明缺负例", s["auc"] is None and "缺少负例" in s["auc_note"])

print("\n########## 场景 D：停跑触发（上界严格低于下限） ##########")
# 开轮即填：rank0 应测 10 正 10 负；发版最低 AUC=0.8
rid = create({"num_ranks": 1, "min_auc": 0.8,
              "targets": [{"pos": 10, "neg": 10}]})
print("round_id =", rid, "（停跑判定已启用：清单 10正/10负，下限 0.8）")
# 当前 attempt 只报到 0.9：水位 0.9，到齐高分段只有 0.99 段 = 9 个负例
r = batch(rid, 0, 1, [e(0.99, 0, 9), e(0.9, 1, 0)])
check("场景D 前缀批次受理 202", r.status_code == 202, str(r.json()))
s = C.get(f"/rounds/{rid}/summary").json()
show("申请停跑前的实时核算（summary.stop）", brief(s)["stop"])
ub = s["stop"]["upper_bound"]
check("场景D 实时上界=0.1", abs(ub - 0.1) < 1e-12, f"upper_bound={ub}")

r = stop(rid)
show("POST /stop 申请停跑的判定结果", r.json())
body = r.json()
check("场景D 停跑被批准 stopped=true", body["stopped"] is True)
check("场景D 判定上界=0.1 且严格低于 0.8",
      abs(body["upper_bound"] - 0.1) < 1e-12 and body["strictly_below_floor"] is True)

s = C.get(f"/rounds/{rid}/summary").json()
show("停跑后的查询：状态/当时上界/最终 AUC 留空", brief(s))
check("场景D 查询显示 stopped 与冻结上界",
      s["stopped"] is True and s["stop_status"] == "stopped"
      and abs(s["stop"]["upper_bound_at_stop"] - 0.1) < 1e-12)
check("场景D 最终 AUC 留空且有说明", s["auc"] is None and "提前停跑" in (s["auc_note"] or ""))

r = batch(rid, 0, 1, [e(0.5, 1, 1)])
print(f"停跑后上报 → HTTP {r.status_code}: {r.json()['detail']}")
check("场景D 停跑后上报 409", r.status_code == 409)
r = C.post(f"/rounds/{rid}/ranks/0/reissue")
print(f"停跑后换发 → HTTP {r.status_code}: {r.json()['detail']}")
check("场景D 停跑后换发 409", r.status_code == 409)
r = stop(rid)
check("场景D 重复申请幂等", r.status_code == 200 and r.json()["already_stopped"] is True
      and abs(r.json()["upper_bound"] - 0.1) < 1e-12)

print("\n########## 场景 E：继续跑（上界不低于下限 → 收齐给最终 AUC） ##########")
rid = create({"num_ranks": 1, "min_auc": 0.8,
              "targets": [{"pos": 10, "neg": 10}]})
print("round_id =", rid)
# 到齐高分段 0.99 有 9 个正例、0 负例 → 最有利上界 1.0
batch(rid, 0, 1, [e(0.99, 9, 0), e(0.9, 0, 1)])
r = stop(rid)
show("上界=1.0 ≥ 下限 0.8 → 不予停跑", r.json())
check("场景E 申请停跑被拒 stopped=false", r.json()["stopped"] is False)
check("场景E 上界=1.0", abs(r.json()["upper_bound"] - 1.0) < 1e-12)

# 各卡仍能上报：按清单补齐剩余 1 正 9 负（0.5 分）并末批
r = batch(rid, 0, 1, [e(0.5, 1, 9)], done=True)
check("场景E 补齐清单末批受理", r.status_code == 202, str(r.json()))
s = C.get(f"/rounds/{rid}/summary").json()
show("收齐后照常输出最终 AUC", brief(s))
pos_e = [0.99] * 9 + [0.5]
neg_e = [0.9] + [0.5] * 9
expected_e = brute_auc(pos_e, neg_e)
print("本地暴力对拍 AUC =", expected_e, "| 服务返回 =", s["auc"])
check("场景E 最终 AUC=0.945 且与对拍一致",
      s["complete"] and abs(s["auc"] - expected_e) < 1e-12 and abs(s["auc"] - 0.945) < 1e-12)
r = stop(rid)
check("场景E 收齐后申请停跑 → 409（照常给 AUC）", r.status_code == 409)

print("\n########## 场景 F：核算期间换发（旧尝试不能作为停跑依据） ##########")
rid = create({"num_ranks": 1, "min_auc": 0.8,
              "targets": [{"pos": 10, "neg": 10}]})
print("round_id =", rid)
# attempt=1 是一轮"坏卡"数据：顶部全负，实时上界 0.1
batch(rid, 0, 1, [e(0.99, 0, 9), e(0.9, 1, 0)])
s = C.get(f"/rounds/{rid}/summary").json()
show("attempt=1 核算视图：上界 0.1（仅当前 attempt 的到齐段）", brief(s)["stop"])
check("场景F 换发前上界 0.1", abs(s["stop"]["upper_bound"] - 0.1) < 1e-12)

# 值班员在核算后决定换发（相当于"核算期间换发"）：旧批次撤下
r = C.post(f"/rounds/{rid}/ranks/0/reissue")
show("换发响应", r.json())
check("场景F 换发成功 attempt=2", r.status_code == 200 and r.json()["attempt"] == 2)

s = C.get(f"/rounds/{rid}/summary").json()
show("换发后核算视图：旧段已清空，上界回到 1.0", brief(s)["stop"])
check("场景F 换发后上界=1.0（旧尝试不作依据）",
      s["ranks"][0]["attempt"] == 2 and s["ranks"][0]["reported_pos"] == 0
      and abs(s["stop"]["upper_bound"] - 1.0) < 1e-12)

r = batch(rid, 0, 1, [e(0.8, 1, 0)])  # 旧 attempt 迟到
print(f"旧 attempt=1 迟到批次 → HTTP {r.status_code}: {r.json()['detail']}")
check("场景F 旧 attempt 迟到批次 409", r.status_code == 409)

# 新 attempt 重报优质数据
batch(rid, 0, 2, [e(0.99, 9, 0), e(0.9, 0, 1)])
r = stop(rid)
check("场景F 新 attempt 上界 1.0 → 不停", r.json()["stopped"] is False
      and abs(r.json()["upper_bound"] - 1.0) < 1e-12)
batch(rid, 0, 2, [e(0.5, 1, 9)], done=True)
s = C.get(f"/rounds/{rid}/summary").json()
show("attempt=2 收齐", brief(s))
check("场景F 换发重跑后 AUC=0.945", s["complete"] and abs(s["auc"] - 0.945) < 1e-12)

print("\n########## 演示自检汇总 ##########")
if FAILURES:
    print(f"存在 {len(FAILURES)} 个未通过检查：{FAILURES}")
    sys.exit(1)
print("全部演示检查通过 ✅（场景 A–F）")
