"""停跑判定端到端测试。

覆盖需求：
- 开轮填各卡正负例清单 targets 与发版最低 AUC min_auc，全轮两类样本都须有；
- 某卡累计超出清单 / 末批未报足 → 整批退回（状态零变更）；
- 停跑上界公式（当前 attempt 到齐高分段 + 其余样本按最有利顺序）与严格低于下限才停；
- 停跑后查询显示状态与当时上界、auc 留空、上报/换发拒绝、重复申请幂等；
- 上界不低于下限 → 继续跑，收齐后照常给最终 AUC（含恰等于下限不停）；
- 核算/换发：换发清空旧 attempt，旧尝试不能作为停跑依据；并发核算与上报安全。
"""
from __future__ import annotations

import random
import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.store import StopPolicy, analyze_arrived, compute_upper_bound


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


# ---------- 辅助 ----------

def e(score, pos, neg):
    return {"score": score, "pos": pos, "neg": neg}


def create_round(client, payload):
    r = client.post("/rounds", json=payload)
    assert r.status_code == 201, r.text
    return r.json()["round_id"]


def create_enabled(client, num_ranks, min_auc, targets):
    return create_round(client, {"num_ranks": num_ranks, "min_auc": min_auc, "targets": targets})


def post_batch(client, rid, rank, attempt, entries, done=False):
    return client.post(
        f"/rounds/{rid}/batches",
        json={"rank": rank, "attempt": attempt, "entries": entries, "done": done},
    )


def summary(client, rid):
    r = client.get(f"/rounds/{rid}/summary")
    assert r.status_code == 200, r.text
    return r.json()


def apply_stop(client, rid):
    return client.post(f"/rounds/{rid}/stop")


def brute_auc(pos_scores, neg_scores):
    if not pos_scores or not neg_scores:
        return None
    total = 0.0
    for p in pos_scores:
        for n in neg_scores:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
    return total / (len(pos_scores) * len(neg_scores))


def reference_bound(arrived, planned_pos, planned_neg):
    """独立参考实现：展开到齐段做暴力配对，剩余池按最有利顺序取满。"""
    a_pos = [s for s, p, _ in arrived for _ in range(p)]
    a_neg = [s for s, _, n in arrived for _ in range(n)]
    s_aa = sum(
        1.0 if p > n else 0.5 if p == n else 0.0 for p in a_pos for n in a_neg
    )
    pa, na = len(a_pos), len(a_neg)
    pr, nr = planned_pos - pa, planned_neg - na
    return (s_aa + pa * nr + pr * nr) / (planned_pos * planned_neg)


# ---------- 未启用轮次照旧 ----------

def test_disabled_round_has_no_stop_and_no_quota(client):
    rid = create_round(client, {"num_ranks": 1})
    s = summary(client, rid)
    assert s["stop_enabled"] is False
    assert s["stop"] is None
    assert s["stop_status"] == "disabled"
    assert s["stopped"] is False
    assert apply_stop(client, rid).status_code == 400
    assert client.get(f"/rounds/{rid}/stop").json()["stop_enabled"] is False

    # 无清单 → 任意计数都接受，收齐照常出 AUC
    r = post_batch(client, rid, 0, 1, [e(0.9, 999, 999)], done=True)
    assert r.status_code == 202, r.text
    s = summary(client, rid)
    assert s["complete"] is True
    assert s["auc"] == pytest.approx(0.5)  # 全部同分 → 半分


# ---------- 开轮配置校验与兼容写法 ----------

@pytest.mark.parametrize(
    "payload",
    [
        {"num_ranks": 2, "min_auc": 0.8, "targets": [{"pos": 1, "neg": 1}]},  # 长度不符
        {"num_ranks": 1, "targets": [{"pos": 1, "neg": 1}]},                # 缺 min_auc
        {"num_ranks": 1, "min_auc": 0.8},                                   # 缺 targets
        {"num_ranks": 1, "min_auc": 1.5, "targets": [{"pos": 1, "neg": 1}]},
        {"num_ranks": 1, "min_auc": 0.8, "targets": [{"pos": 5, "neg": 0}]},  # 全轮缺负例
        {"num_ranks": 1, "min_auc": 0.8, "targets": [{"pos": 0, "neg": 5}]},  # 全轮缺正例
        {"num_ranks": 1, "min_auc": 0.8, "targets": [{"pos": -1, "neg": 1}]},
    ],
)
def test_enabled_config_validation(client, payload):
    r = client.post("/rounds", json=payload)
    assert r.status_code == 422, (r.status_code, r.text)


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {"num_ranks": 2, "min_auc": 0.7,
             "targets": [{"pos": 1, "neg": 2}, {"pos": 3, "neg": 4}]},
            [(1, 2), (3, 4)],
        ),
        (  # 嵌套 stop_policy + 别名键
            {"num_ranks": 2, "stop_policy": {"min_auc": 0.7,
             "quotas": [{"positive": 1, "negative": 2}, {"positive": 3, "negative": 4}]}},
            [(1, 2), (3, 4)],
        ),
        (  # 二元组 + 按 rank 键控字典
            {"num_ranks": 2, "min_auc": 0.7,
             "targets": {"0": [1, 2], "1": {"pos": 3, "neg": 4}}},
            [(1, 2), (3, 4)],
        ),
    ],
)
def test_enabled_config_alias_shapes(client, payload, expected):
    r = client.post("/rounds", json=payload)
    assert r.status_code == 201, r.text
    rid = r.json()["round_id"]
    echo = r.json()["stop"]["targets"]
    assert [(t["pos"], t["neg"]) for t in echo] == expected
    s = summary(client, rid)
    assert s["stop"]["min_auc"] == 0.7
    assert [(t["pos"], t["neg"]) for t in s["stop"]["targets"]] == expected
    assert s["ranks"][0]["target_pos"] == expected[0][0]
    assert s["ranks"][0]["target_neg"] == expected[0][1]


# ---------- 清单配额：超量整批退回 ----------

def test_quota_positive_overage_rolls_back_whole_batch(client):
    rid = create_enabled(client, 1, 0.5, [{"pos": 3, "neg": 2}])
    assert post_batch(client, rid, 0, 1, [e(0.9, 2, 1)]).status_code == 202

    r = post_batch(client, rid, 0, 1, [e(0.8, 2, 0)])  # 累计正例 4 > 3
    assert r.status_code == 400
    assert "超出清单" in r.json()["detail"] and "整批退回" in r.json()["detail"]

    s = summary(client, rid)
    rs = s["ranks"][0]
    assert rs["reported_pos"] == 2 and rs["reported_neg"] == 1  # 批次零写入
    assert rs["min_score"] == 0.9  # 水位阈值也未被污染


def test_quota_negative_overage_rolls_back_whole_batch(client):
    rid = create_enabled(client, 1, 0.5, [{"pos": 2, "neg": 2}])
    assert post_batch(client, rid, 0, 1, [e(0.9, 1, 1)]).status_code == 202
    r = post_batch(client, rid, 0, 1, [e(0.8, 0, 2)])  # 累计负例 3 > 2
    assert r.status_code == 400
    assert "负例 3/2" in r.json()["detail"]
    s = summary(client, rid)
    assert s["ranks"][0]["reported_neg"] == 1


# ---------- 末批未报足：整批退回，可补齐 ----------

def test_final_batch_short_rejected_then_makeup_completes(client):
    rid = create_enabled(client, 1, 0.5, [{"pos": 3, "neg": 2}])
    post_batch(client, rid, 0, 1, [e(0.9, 2, 1)])

    # done 批只加 1 正 → 正 3/3 但负 1/2，未报足；整批（含 done）退回
    r = post_batch(client, rid, 0, 1, [e(0.8, 1, 0)], done=True)
    assert r.status_code == 400
    assert "未报足清单" in r.json()["detail"] and "整批退回" in r.json()["detail"]
    s = summary(client, rid)
    assert s["ranks"][0]["done"] is False
    assert (s["ranks"][0]["reported_pos"], s["ranks"][0]["reported_neg"]) == (2, 1)

    # 空 done 同样不算报足
    r = post_batch(client, rid, 0, 1, [], done=True)
    assert r.status_code == 400
    assert "未报足清单" in r.json()["detail"]

    # 补齐被退回的全部缺口（1 正 1 负）后末批被接受
    r = post_batch(client, rid, 0, 1, [e(0.7, 1, 1)], done=True)
    assert r.status_code == 202, r.text
    s = summary(client, rid)
    assert s["complete"] is True
    assert s["ranks"][0]["done"] is True
    pos = [0.9, 0.9, 0.7]
    neg = [0.9, 0.7]
    assert s["auc"] == pytest.approx(brute_auc(pos, neg))
    assert s["auc"] == pytest.approx(3.5 / 6)


def test_empty_done_accepted_when_quota_already_met(client):
    rid = create_enabled(client, 1, 0.5, [{"pos": 2, "neg": 2}])
    post_batch(client, rid, 0, 1, [e(0.9, 2, 2)])
    r = post_batch(client, rid, 0, 1, [], done=True)  # 基线演示常用的空末批
    assert r.status_code == 202, r.text
    assert summary(client, rid)["complete"] is True


# ---------- 上界公式本身 ----------

def test_upper_bound_formula_against_reference():
    policy = StopPolicy(min_auc=0.8, targets=((10, 10),))
    snap = [(0, 1, False, 0.9, {0.99: [0, 9], 0.9: [1, 0]})]
    analysis = analyze_arrived(snap, complete=False)
    # 水位 0.9 → 到齐仅 0.99 段 (0 正, 9 负)
    assert analysis.watermark == 0.9
    assert analysis.pos_total == 0 and analysis.neg_total == 9
    ub = compute_upper_bound(analysis, policy)
    assert ub == pytest.approx(0.1)
    assert ub == pytest.approx(reference_bound([(0.99, 0, 9)], 10, 10))


@pytest.mark.parametrize("seed", range(20))
def test_upper_bound_formula_matches_reference_random(seed):
    rng = random.Random(seed)
    p_total, n_total = rng.randint(1, 30), rng.randint(1, 30)
    # 随机造若干已到齐高分段（计数不超过清单）
    arrived = []
    pa = na = 0
    score = 1.0
    for _ in range(rng.randint(1, 6)):
        score = round(score - rng.uniform(0.02, 0.2), 3)
        p = rng.randint(0, 5)
        n = rng.randint(0, 5)
        if p == 0 and n == 0:
            continue
        if pa + p > p_total or na + n > n_total:
            continue
        arrived.append((score, p, n))
        pa += p
        na += n
    policy = StopPolicy(min_auc=0.5, targets=((p_total, n_total),))
    segs = {s: [p, n] for s, p, n in arrived}
    analysis = analyze_arrived([(0, 1, False, min(segs) if segs else None, segs)], complete=True)
    # complete=True 时全部段都视为到齐，直接对比公式与暴力参考
    ub = compute_upper_bound(analysis, policy)
    assert 0.0 <= ub <= 1.0 + 1e-12
    assert ub == pytest.approx(reference_bound(arrived, p_total, n_total), abs=1e-12)


# ---------- 停跑触发 / 继续 ----------

def test_stop_triggers_when_upper_bound_strictly_below_floor(client):
    rid = create_enabled(client, 1, 0.8, [{"pos": 10, "neg": 10}])
    # 顶部 0.99 全是负例（9 个），0.9 的 1 正恰在水位上不算到齐
    post_batch(client, rid, 0, 1, [e(0.99, 0, 9), e(0.9, 1, 0)])

    s = summary(client, rid)
    assert s["stop_status"] == "running"
    assert s["stop"]["upper_bound"] == pytest.approx(0.1)
    assert s["stop"]["strictly_below_floor"] is True
    assert s["stop"]["upper_bound_at_stop"] is None

    r = apply_stop(client, rid)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stopped"] is True
    assert body["upper_bound"] == pytest.approx(0.1)
    assert body["strictly_below_floor"] is True
    assert body["stop"]["status"] == "stopped"

    # 查询显示停跑状态与当时上界，最终 AUC 留空
    s = summary(client, rid)
    assert s["stopped"] is True
    assert s["stop_status"] == "stopped"
    assert s["stop"]["upper_bound"] == pytest.approx(0.1)
    assert s["stop"]["upper_bound_at_stop"] == pytest.approx(0.1)
    assert s["auc"] is None
    assert "提前停跑" in s["auc_note"] and "0.100000" in s["auc_note"]

    gs = client.get(f"/rounds/{rid}/stop").json()
    assert gs["stopped"] is True and gs["stop"]["upper_bound"] == pytest.approx(0.1)

    # 列表可见停跑
    listing = {x["round_id"]: x for x in client.get("/rounds").json()}
    assert listing[rid]["stopped"] is True and listing[rid]["stop_enabled"] is True

    # 此后拒绝上报与换发
    assert post_batch(client, rid, 0, 1, [e(0.5, 1, 1)]).status_code == 409
    assert client.post(f"/rounds/{rid}/ranks/0/reissue").status_code == 409
    # 旧 attempt 批次同样拒绝
    assert post_batch(client, rid, 0, 1, [e(0.4, 1, 0)]).status_code == 409

    # 重复申请幂等，结论与冻结上界不变
    r2 = apply_stop(client, rid)
    assert r2.status_code == 200 and r2.json()["stopped"] is True
    assert r2.json()["already_stopped"] is True
    assert r2.json()["upper_bound"] == pytest.approx(0.1)

    # 别名路径同语义
    assert client.post(f"/rounds/{rid}/stop-check").json()["stopped"] is True
    assert client.post(f"/rounds/{rid}/early-stop").json()["stopped"] is True


def test_stop_continues_when_bound_above_floor_then_completes(client):
    rid = create_enabled(client, 1, 0.8, [{"pos": 10, "neg": 10}])
    # 到齐高分段 0.99 有 9 个正例、无负例 → 上界 1.0
    post_batch(client, rid, 0, 1, [e(0.99, 9, 0), e(0.9, 0, 1)])
    r = apply_stop(client, rid)
    assert r.status_code == 200
    body = r.json()
    assert body["stopped"] is False
    assert body["upper_bound"] == pytest.approx(1.0)
    assert body["strictly_below_floor"] is False

    s = summary(client, rid)
    assert s["stopped"] is False and s["auc"] is None
    # 卡仍可上报，补齐清单后收齐给最终 AUC
    assert post_batch(client, rid, 0, 1, [e(0.5, 1, 9)], done=True).status_code == 202
    s = summary(client, rid)
    assert s["complete"] is True
    pos = [0.99] * 9 + [0.5]
    neg = [0.9] + [0.5] * 9
    assert s["auc"] == pytest.approx(brute_auc(pos, neg))
    assert s["auc"] == pytest.approx(0.945)
    # 收齐后上界收敛为最终 AUC；申请停跑 → 409，照常给 AUC
    assert s["stop"]["upper_bound"] == pytest.approx(s["auc"])
    assert apply_stop(client, rid).status_code == 409


def test_bound_equal_to_floor_does_not_stop_strict_rule(client):
    # 构造 U 恰好 = 0.5 = min_auc：到齐段 0.9 有 1 个负例，水位 0.5
    rid = create_enabled(client, 1, 0.5, [{"pos": 2, "neg": 2}])
    post_batch(client, rid, 0, 1, [e(0.9, 0, 1), e(0.5, 1, 0)])
    s = summary(client, rid)
    assert s["stop"]["upper_bound"] == pytest.approx(0.5)
    r = apply_stop(client, rid)
    assert r.status_code == 200
    assert r.json()["stopped"] is False  # 严格低于才停；相等 → 无法证实 → 继续

    # 继续跑完：最终 AUC 实际只有 0.375（低于下限），但收齐后照常输出
    post_batch(client, rid, 0, 1, [e(0.4, 1, 1)], done=True)
    s = summary(client, rid)
    assert s["complete"] is True
    assert s["auc"] == pytest.approx(0.375)
    assert apply_stop(client, rid).status_code == 409


def test_stop_before_any_report_bound_is_one_and_continues(client):
    rid = create_enabled(client, 2, 0.9, [{"pos": 5, "neg": 5}, {"pos": 5, "neg": 5}])
    # 有 rank 未上报 → 无到齐段 → 上界 1.0，不可能严格低于 0.9
    r = apply_stop(client, rid)
    assert r.json()["stopped"] is False
    assert r.json()["upper_bound"] == pytest.approx(1.0)


def test_stop_unknown_round_404(client):
    assert apply_stop(client, "nope").status_code == 404


# ---------- 核算期间换发：旧尝试不得作为停跑依据 ----------

def test_reissue_during_assessment_resets_bound_to_current_attempt(client):
    rid = create_enabled(client, 1, 0.8, [{"pos": 10, "neg": 10}])
    # attempt=1 上报"顶部全负"的绝望前缀：核算上界 0.1
    post_batch(client, rid, 0, 1, [e(0.99, 0, 9), e(0.9, 1, 0)])
    s = summary(client, rid)
    assert s["stop"]["upper_bound"] == pytest.approx(0.1)

    # 值班员换发（核算期间状态不变、查询照常）：旧段全部撤下
    r = client.post(f"/rounds/{rid}/ranks/0/reissue")
    assert r.status_code == 200 and r.json()["attempt"] == 2

    s = summary(client, rid)
    assert s["ranks"][0]["attempt"] == 2
    assert s["ranks"][0]["reported_pos"] == 0
    assert s["ranks"][0]["reported_neg"] == 0
    # 停跑依据只剩当前 attempt：无到齐段 → 上界回到 1.0，旧的 0.1 不复存在
    assert s["stop"]["upper_bound"] == pytest.approx(1.0)
    assert s["stop"]["strictly_below_floor"] is False

    # 旧 attempt 迟到批次 409
    assert post_batch(client, rid, 0, 1, [e(0.8, 1, 0)]).status_code == 409

    # 新 attempt 报出优质高分段 → 核算上界 1.0，申请停跑被拒（继续跑）
    post_batch(client, rid, 0, 2, [e(0.99, 9, 0), e(0.9, 0, 1)])
    r = apply_stop(client, rid)
    assert r.json()["stopped"] is False
    assert r.json()["upper_bound"] == pytest.approx(1.0)

    # 补齐并收齐，AUC 与暴力对拍一致
    post_batch(client, rid, 0, 2, [e(0.5, 1, 9)], done=True)
    s = summary(client, rid)
    assert s["complete"] is True
    assert s["auc"] == pytest.approx(0.945)


def test_race_stop_vs_reissue_is_linearizable(client):
    """停跑申请与换发并发：最终状态必须是两种一致结局之一，不得出现旧 attempt 依据。"""
    outcomes = []
    for _ in range(12):
        rid = create_enabled(client, 1, 0.8, [{"pos": 10, "neg": 10}])
        post_batch(client, rid, 0, 1, [e(0.99, 0, 9), e(0.9, 1, 0)])
        barrier = threading.Barrier(2)
        results = {}

        def do_stop():
            barrier.wait()
            resp = apply_stop(client, rid)
            results["stop"] = (resp.status_code, resp.json())

        def do_reissue():
            barrier.wait()
            resp = client.post(f"/rounds/{rid}/ranks/0/reissue")
            results["reissue"] = (resp.status_code, resp.json())

        t1 = threading.Thread(target=do_stop)
        t2 = threading.Thread(target=do_reissue)
        t1.start(); t2.start(); t1.join(); t2.join()

        stop_code, stop_body = results["stop"]
        re_code, re_body = results["reissue"]
        assert stop_code == 200
        s = summary(client, rid)
        if s["stopped"]:
            # 停跑先提交：换发必须 409，且冻结上界来自当时的当前 attempt（0.1）
            assert stop_body["stopped"] is True
            assert stop_body["upper_bound"] == pytest.approx(0.1)
            assert re_code == 409
            assert s["stop"]["upper_bound_at_stop"] == pytest.approx(0.1)
            assert post_batch(client, rid, 0, 1, [e(0.5, 1, 1)]).status_code == 409
            outcomes.append("stopped")
        else:
            # 换发先提交：stop 看到空的新 attempt（上界 1.0），换发返回 attempt=2
            assert stop_body["stopped"] is False
            assert stop_body["upper_bound"] == pytest.approx(1.0)
            assert re_code == 200 and re_body["attempt"] == 2
            assert s["ranks"][0]["attempt"] == 2 and s["ranks"][0]["reported_pos"] == 0
            # 新 attempt 可以继续上报并按清单报足收齐
            assert post_batch(client, rid, 0, 2, [e(0.9, 10, 10)], done=True).status_code == 202
            assert summary(client, rid)["complete"] is True
            outcomes.append("reissued")
    assert set(outcomes) <= {"stopped", "reissued"}


# ---------- 随机属性对拍：任意中间快照的上界都是最终 AUC 的合法上界 ----------

def test_random_enabled_round_bound_is_valid_upper_bound(client):
    rng = random.Random(20261203)
    num_ranks = 3
    # 每卡生成最终数据；清单直接取各卡生成总量（配额与计划完全一致）
    final_data = []
    targets = []
    for _ in range(num_ranks):
        by_score: dict[float, list[int]] = {}
        for _ in range(rng.randint(20, 50)):
            score = round(rng.uniform(0.3, 0.99), 1)
            idx = 0 if rng.random() < 0.5 else 1
            by_score.setdefault(score, [0, 0])[idx] += 1
        data = sorted(by_score.items(), key=lambda kv: -kv[0])
        final_data.append(data)
        targets.append({"pos": sum(p for _, (p, _) in data),
                        "neg": sum(n for _, (_, n) in data)})
    rid = create_enabled(client, num_ranks, 0.99, targets)

    pos_all, neg_all = [], []
    for data in final_data:
        for score, (p, n) in data:
            pos_all += [score] * p
            neg_all += [score] * n
    final_auc = brute_auc(pos_all, neg_all)
    assert final_auc is not None

    def batches_of(rank_data):
        batches, cur = [], []
        for score, (p, n) in rank_data:
            chunks = [(p, n)] if rng.random() < 0.5 else [
                (p // 2, n // 2), (p - p // 2, n - n // 2)]
            for cp, cn in chunks:
                if cp == 0 and cn == 0:
                    continue
                cur.append(e(score, cp, cn))
                if len(cur) >= rng.randint(1, 3):
                    batches.append(cur)
                    cur = []
        if cur:
            batches.append(cur)
        return batches

    # 逐卡逐批上报，每个中间快照都核对：实时上界 ≥ 最终 AUC（协议保证）
    for rank in range(num_ranks):
        for i, b in enumerate(batches_of(final_data[rank])):
            r = post_batch(client, rid, rank, 1, b, done=False)
            assert r.status_code == 202, r.text
            s = summary(client, rid)
            ub = s["stop"]["upper_bound"]
            assert ub is not None and 0.0 <= ub <= 1.0 + 1e-9
            assert ub >= final_auc - 1e-9, (rank, i, ub, final_auc)
        # 该卡末批（空 done 或最后一批带 done）：用一个空 done 标记，配额恰好报足
        r = post_batch(client, rid, rank, 1, [], done=True)
        assert r.status_code == 202, r.text

    s = summary(client, rid)
    assert s["complete"] is True
    assert s["arrived"]["pos_total"] == len(pos_all)
    assert s["arrived"]["neg_total"] == len(neg_all)
    assert s["auc"] == pytest.approx(final_auc)
    assert s["stop"]["upper_bound"] == pytest.approx(final_auc, abs=1e-12)


# ---------- 并发核算与上报 ----------

def test_concurrent_stop_assessments_with_ingest(client):
    num_ranks = 2
    targets = [{"pos": 5, "neg": 5}, {"pos": 5, "neg": 5}]
    # min_auc=0：任何上界都不可能严格低于 0 → 全程不会停，专注并发安全
    rid = create_enabled(client, num_ranks, 0.0, targets)
    # 每个批次是"条目列表"，这里每批只含一个条目
    plan = {r: [[e(0.9 - 0.1 * i, 1, 1)] for i in range(5)] for r in range(num_ranks)}
    errors = []

    def worker(rank):
        try:
            for i, b in enumerate(plan[rank]):
                resp = post_batch(client, rid, rank, 1, b, done=(i == len(plan[rank]) - 1))
                assert resp.status_code == 202, resp.text
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def assessor():
        try:
            for _ in range(30):
                assert client.get(f"/rounds/{rid}/summary").status_code == 200
                resp = apply_stop(client, rid)
                # 核算期间（未收齐）返回 200 且不会停（floor=0）；收齐后申请停跑 → 409
                if resp.status_code == 200:
                    assert resp.json()["stopped"] is False
                else:
                    assert resp.status_code == 409
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(num_ranks)]
    threads += [threading.Thread(target=assessor) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    s = summary(client, rid)
    assert s["complete"] is True
    pos = [0.9 - 0.1 * i for i in range(5) for _ in range(num_ranks)]
    assert s["auc"] == pytest.approx(brute_auc(pos, list(pos)))


# ---------- /docs / openapi 暴露新接口 ----------

def test_openapi_exposes_stop_endpoint_and_config(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/rounds/{round_id}/stop" in spec["paths"]
    assert "post" in spec["paths"]["/rounds/{round_id}/stop"]
    round_schema = spec["components"]["schemas"]["RoundIn"]["properties"]
    assert "min_auc" in round_schema and "targets" in round_schema
