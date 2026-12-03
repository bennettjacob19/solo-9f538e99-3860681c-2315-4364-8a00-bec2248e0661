"""端到端测试：同分跨批、水位到齐、中途重跑、迟到拒收、AUC 对拍。"""
from __future__ import annotations

import random
import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


# ---------- 辅助 ----------

def e(score, pos, neg):
    return {"score": score, "pos": pos, "neg": neg}


def create_round(client, num_ranks):
    r = client.post("/rounds", json={"num_ranks": num_ranks})
    assert r.status_code == 201, r.text
    return r.json()["round_id"]


def post_batch(client, rid, rank, attempt, entries, done=False):
    return client.post(
        f"/rounds/{rid}/batches",
        json={"rank": rank, "attempt": attempt, "entries": entries, "done": done},
    )


def summary(client, rid):
    r = client.get(f"/rounds/{rid}/summary")
    assert r.status_code == 200, r.text
    return r.json()


def brute_auc(pos_scores, neg_scores):
    """Mann-Whitney 暴力对拍：正例分高得 1 分，同分半分。"""
    if not pos_scores or not neg_scores:
        return None
    total = 0.0
    for p in pos_scores:
        for n in neg_scores:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
    return total / (len(pos_scores) * len(neg_scores))


# ---------- 同分跨批 + 水位 ----------

def test_same_score_spanning_batches_and_watermark(client):
    rid = create_round(client, 2)

    # rank0 第一批；rank1 尚未上报 → 无任何分数到齐
    assert post_batch(client, rid, 0, 1, [e(0.9, 1, 0), e(0.8, 1, 1)]).status_code == 202
    s = summary(client, rid)
    assert s["watermark"] is None
    assert s["arrived"]["segments"] == []

    # rank1 第一批 → 水位 = max(0.8, 0.85) = 0.85，只有 0.95/0.9 到齐
    post_batch(client, rid, 1, 1, [e(0.95, 0, 1), e(0.85, 1, 0)])
    s = summary(client, rid)
    assert s["watermark"] == 0.85
    assert [(x["score"], x["pos"], x["neg"]) for x in s["arrived"]["segments"]] == [
        (0.95, 0, 1), (0.9, 1, 0)]
    assert s["arrived"]["pair_score_total"] == 0.0  # 0.9 的正例下方暂无到齐负例

    # rank0 同分 0.8 跨批续报并下探 0.7 → 水位仍被 rank1 卡在 0.85
    post_batch(client, rid, 0, 1, [e(0.8, 2, 0), e(0.7, 0, 2)])
    s = summary(client, rid)
    assert s["watermark"] == 0.85
    assert [x["score"] for x in s["arrived"]["segments"]] == [0.95, 0.9]

    # rank1 同分 0.85 跨批续报并下探 0.6 → 水位 = max(0.7, 0.6) = 0.7
    post_batch(client, rid, 1, 1, [e(0.85, 1, 1), e(0.6, 0, 1)])
    s = summary(client, rid)
    assert s["watermark"] == 0.7
    assert [(x["score"], x["pos"], x["neg"]) for x in s["arrived"]["segments"]] == [
        (0.95, 0, 1), (0.9, 1, 0), (0.85, 2, 1), (0.8, 3, 1)]
    segs = {x["score"]: x for x in s["arrived"]["segments"]}
    assert segs[0.8]["pair_score"] == 1.5   # 3*0 + 0.5*3*1
    assert segs[0.85]["pair_score"] == 3.0  # 2*1 + 0.5*2*1
    assert segs[0.9]["pair_score"] == 2.0   # 1*2
    assert segs[0.95]["pair_score"] == 0.0
    assert s["arrived"]["pair_score_total"] == 6.5
    assert s["arrived"]["pos_total"] == 6 and s["arrived"]["neg_total"] == 3
    assert s["auc"] is None and s["complete"] is False

    # 双方末批结束 → 收齐，全量 AUC 与暴力对拍一致
    post_batch(client, rid, 0, 1, [e(0.7, 1, 0), e(0.5, 0, 1)], done=True)
    post_batch(client, rid, 1, 1, [], done=True)
    s = summary(client, rid)
    assert s["complete"] is True and s["watermark"] is None
    pos = [0.9, 0.8, 0.8, 0.8, 0.7, 0.85, 0.85]
    neg = [0.8, 0.7, 0.7, 0.5, 0.95, 0.85, 0.6]
    assert s["arrived"]["pos_total"] == 7 and s["arrived"]["neg_total"] == 7
    assert s["auc"] == pytest.approx(brute_auc(pos, neg))
    assert s["auc"] == pytest.approx(33.5 / 49)


# ---------- 中途重跑（换发 attempt） ----------

def test_reissue_midway_rejects_late_and_keeps_others(client):
    rid = create_round(client, 2)
    post_batch(client, rid, 0, 1, [e(0.9, 2, 1), e(0.6, 1, 1)], done=True)
    post_batch(client, rid, 1, 1, [e(0.8, 0, 2)])  # rank1 旧数据，将被撤下

    r = client.post(f"/rounds/{rid}/ranks/1/reissue")
    assert r.status_code == 200 and r.json()["attempt"] == 2

    # 旧 attempt 的迟到批次被拒收
    r = post_batch(client, rid, 1, 1, [e(0.7, 1, 0)])
    assert r.status_code == 409

    # rank0 无需重报，数据原样保留；rank1 旧批已撤
    s = summary(client, rid)
    ranks = {x["rank"]: x for x in s["ranks"]}
    assert ranks[0]["done"] is True and ranks[0]["reported_pos"] == 3
    assert ranks[1]["attempt"] == 2 and ranks[1]["reported_pos"] == 0
    assert s["arrived"]["segments"] == []  # rank1 重新上报前无到齐分数

    # rank1 用新 attempt 重报订正后的数据并结束
    post_batch(client, rid, 1, 2, [e(0.8, 1, 1), e(0.5, 0, 1)], done=True)
    s = summary(client, rid)
    assert s["complete"] is True
    expected = brute_auc([0.9, 0.9, 0.6, 0.8], [0.9, 0.6, 0.8, 0.5])
    assert s["auc"] == pytest.approx(expected)


def test_reissue_after_complete_rejected(client):
    rid = create_round(client, 1)
    post_batch(client, rid, 0, 1, [e(0.5, 1, 1)], done=True)
    assert summary(client, rid)["complete"] is True
    r = client.post(f"/rounds/{rid}/ranks/0/reissue")
    assert r.status_code == 409


# ---------- 上报规则校验 ----------

def test_validation_errors(client):
    rid = create_round(client, 2)
    # 批内升序 → 400
    assert post_batch(client, rid, 0, 1, [e(0.5, 1, 0), e(0.9, 1, 0)]).status_code == 400
    # 正常上报到 0.6
    post_batch(client, rid, 0, 1, [e(0.9, 1, 0), e(0.6, 0, 1)])
    # 分数回升 → 400
    assert post_batch(client, rid, 0, 1, [e(0.7, 1, 0)]).status_code == 400
    # 同分跨批 → 允许
    assert post_batch(client, rid, 0, 1, [e(0.6, 1, 0)]).status_code == 202
    # 末批结束后再报 → 409
    post_batch(client, rid, 0, 1, [e(0.4, 1, 1)], done=True)
    assert post_batch(client, rid, 0, 1, [e(0.3, 1, 0)]).status_code == 409
    # 错误 attempt → 409
    assert post_batch(client, rid, 1, 99, [e(0.9, 1, 0)]).status_code == 409
    # round / rank 不存在 → 404
    assert post_batch(client, "no-such-round", 0, 1, [e(0.9, 1, 0)]).status_code == 404
    assert post_batch(client, rid, 7, 1, [e(0.9, 1, 0)]).status_code == 404
    # 正负例同时为 0 → 422
    assert post_batch(client, rid, 1, 1, [e(0.9, 0, 0)]).status_code == 422


# ---------- 缺正例/负例 ----------

@pytest.mark.parametrize(
    "batches,note_kw",
    [
        ([[e(0.9, 2, 0), e(0.5, 1, 0)]], "缺少负例"),
        ([[e(0.9, 0, 2), e(0.5, 0, 1)]], "缺少正例"),
        ([[]], "缺少正例和负例"),
    ],
)
def test_auc_uncomputable(client, batches, note_kw):
    rid = create_round(client, 1)
    for i, b in enumerate(batches):
        post_batch(client, rid, 0, 1, b, done=(i == len(batches) - 1))
    s = summary(client, rid)
    assert s["complete"] is True
    assert s["auc"] is None
    assert note_kw in s["auc_note"]


# ---------- 随机对拍（含同分跨批与中途重跑） ----------

def test_random_round_against_bruteforce(client):
    rng = random.Random(20261203)
    num_ranks = 4
    rid = create_round(client, num_ranks)

    # 每个 rank 生成最终数据：分数落在 0.1 网格上以制造大量同分
    final_data = []  # per rank: list of (score, pos, neg)
    for _ in range(num_ranks):
        by_score: dict[float, list[int]] = {}
        for _ in range(rng.randint(30, 80)):
            score = round(rng.uniform(0.3, 0.99), 1)
            idx = 0 if rng.random() < 0.5 else 1
            by_score.setdefault(score, [0, 0])[idx] += 1
        final_data.append(sorted(by_score.items(), key=lambda kv: -kv[0]))

    def batches_of(rank_data):
        """把每个分数的计数随机拆成 1~2 块，保持整体降序（同分跨批）。"""
        batches, cur = [], []
        for score, (p, n) in rank_data:
            chunks = [(p, n)] if rng.random() < 0.5 else [(p // 2, n // 2), (p - p // 2, n - n // 2)]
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

    # rank 2 先用 attempt 1 报一半"脏"批次，随后换发 attempt 重跑
    dirty = batches_of(final_data[2])
    for b in dirty[: max(1, len(dirty) // 2)]:
        assert post_batch(client, rid, 2, 1, b).status_code == 202
    assert client.post(f"/rounds/{rid}/ranks/2/reissue").json()["attempt"] == 2
    assert post_batch(client, rid, 2, 1, dirty[0]).status_code == 409  # 旧 attempt 迟到批次

    attempts = [1, 1, 2, 1]
    for rank in range(num_ranks):
        bs = batches_of(final_data[rank])
        for i, b in enumerate(bs):
            r = post_batch(client, rid, rank, attempts[rank], b, done=(i == len(bs) - 1))
            assert r.status_code == 202, r.text

    s = summary(client, rid)
    assert s["complete"] is True
    pos, neg = [], []
    for rank_data in final_data:
        for score, (p, n) in rank_data:
            pos += [score] * p
            neg += [score] * n
    assert s["arrived"]["pos_total"] == len(pos)
    assert s["arrived"]["neg_total"] == len(neg)
    assert s["auc"] == pytest.approx(brute_auc(pos, neg))


# ---------- 并发上报与查询快照 ----------

def test_concurrent_ingest_and_summary(client):
    num_ranks = 4
    rid = create_round(client, num_ranks)
    plan = {
        r: [[e(0.9 - 0.1 * i, 1, 1)] for i in range(5)] for r in range(num_ranks)
    }
    errors = []

    def worker(rank):
        try:
            for i, b in enumerate(plan[rank]):
                resp = post_batch(client, rid, rank, 1, b, done=(i == len(plan[rank]) - 1))
                assert resp.status_code == 202, resp.text
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for _ in range(20):
                resp = client.get(f"/rounds/{rid}/summary")
                assert resp.status_code == 200
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(num_ranks)]
    threads += [threading.Thread(target=reader) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    s = summary(client, rid)
    assert s["complete"] is True
    pos = [0.9 - 0.1 * i for i in range(5) for _ in range(num_ranks)]
    neg = list(pos)
    assert s["auc"] == pytest.approx(brute_auc(pos, neg))


# ---------- /docs 可用 ----------

def test_docs_page_served(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
