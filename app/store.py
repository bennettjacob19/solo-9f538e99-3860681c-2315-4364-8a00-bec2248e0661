"""轮次状态与核心汇总逻辑（内存实现）。

核心概念：
- 水位（watermark）：未结束的 rank 各自有一个"已越过"阈值（当前已上报的最小分），
  取所有未结束 rank 阈值的最大值。严格大于水位的分数即被所有未结束 rank 越过，视为到齐。
  已结束的 rank 不再设限；有 rank 尚未上报任何批次时没有任何分数到齐。
- 配对得分（pair score）：对到齐的每个分数段 s，
  得分 = P_s * (分数严格低于 s 的到齐负例数) + 0.5 * P_s * N_s。
  同分对（无论跨卡还是同卡）都得半分；各段求和即全量配对总得分。
- 收齐（complete）：所有 rank 都报了末批。此时全量配对平均得分即 ROC AUC；
  缺正例或缺负例时给出无法计算的说明。
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field


class RoundError(Exception):
    """业务规则冲突，由上层映射为 HTTP 响应。"""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class RankState:
    rank: int
    attempt: int = 1
    done: bool = False
    min_score: float | None = None  # 当前 attempt 已上报的最小分数
    segments: dict[float, list[int]] = field(default_factory=dict)  # score -> [pos, neg]


@dataclass
class RoundState:
    round_id: str
    num_ranks: int
    ranks: list[RankState]

    @property
    def complete(self) -> bool:
        return all(r.done for r in self.ranks)


class Store:
    """进程内轮次存储；所有读写经同一把锁，查询先取同一时刻快照再计算。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rounds: dict[str, RoundState] = {}

    # ---- 轮次管理 ----

    def create_round(self, num_ranks: int) -> dict:
        with self._lock:
            round_id = uuid.uuid4().hex[:12]
            self._rounds[round_id] = RoundState(
                round_id=round_id,
                num_ranks=num_ranks,
                ranks=[RankState(rank=i) for i in range(num_ranks)],
            )
            return {
                "round_id": round_id,
                "num_ranks": num_ranks,
                "attempts": {str(i): 1 for i in range(num_ranks)},
            }

    def list_rounds(self) -> list[dict]:
        with self._lock:
            return [
                {"round_id": r.round_id, "num_ranks": r.num_ranks, "complete": r.complete}
                for r in self._rounds.values()
            ]

    # ---- 批次上报 ----

    def ingest(self, round_id: str, rank: int, attempt: int, entries, done: bool) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            rs = self._get_rank(rnd, rank)
            if attempt != rs.attempt:
                raise RoundError(
                    409,
                    f"rank {rank} 当前 attempt={rs.attempt}，拒收 attempt={attempt} 的迟到批次",
                )
            if rs.done:
                raise RoundError(409, f"rank {rank} 已标记末批结束；如需重跑请先换发 attempt")
            scores = [e.score for e in entries]
            for a, b in zip(scores, scores[1:]):
                if a < b:
                    raise RoundError(400, f"批内分数必须降序排列：{a} 之后出现 {b}")
            if scores and rs.min_score is not None and scores[0] > rs.min_score:
                raise RoundError(
                    400,
                    f"本批最高分 {scores[0]} 高于上批最小分 {rs.min_score}：只允许同分跨批，不允许回升",
                )
            for e in entries:
                seg = rs.segments.setdefault(e.score, [0, 0])
                seg[0] += e.pos
                seg[1] += e.neg
            if scores:
                rs.min_score = scores[-1]
            if done:
                rs.done = True
            return {
                "round_id": round_id,
                "rank": rank,
                "attempt": attempt,
                "accepted_entries": len(entries),
                "done": rs.done,
                "min_score": rs.min_score,
                "round_complete": rnd.complete,
            }

    # ---- 换发 attempt ----

    def reissue(self, round_id: str, rank: int) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            if rnd.complete:
                raise RoundError(409, "本轮已收齐，不能再换发 attempt")
            rs = self._get_rank(rnd, rank)
            rs.attempt += 1
            rs.done = False
            rs.min_score = None
            rs.segments = {}
            return {
                "round_id": round_id,
                "rank": rank,
                "attempt": rs.attempt,
                "note": "旧批次已撤下，其他 rank 无需重报；旧 attempt 的迟到批次将被拒收",
            }

    # ---- 汇总查询 ----

    def summary(self, round_id: str) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            # 锁内拷贝快照，锁外计算：每次查询用的都是同一时刻已接收的数据
            snap = [
                (r.rank, r.attempt, r.done, r.min_score, {s: list(v) for s, v in r.segments.items()})
                for r in rnd.ranks
            ]
            complete = rnd.complete
            num_ranks = rnd.num_ranks
        return build_summary(round_id, num_ranks, snap, complete)

    # ---- 内部 ----

    def _get_round(self, round_id: str) -> RoundState:
        rnd = self._rounds.get(round_id)
        if rnd is None:
            raise RoundError(404, f"round {round_id} 不存在")
        return rnd

    @staticmethod
    def _get_rank(rnd: RoundState, rank: int) -> RankState:
        if not 0 <= rank < rnd.num_ranks:
            raise RoundError(404, f"rank {rank} 超出范围 [0, {rnd.num_ranks})")
        return rnd.ranks[rank]


def build_summary(round_id: str, num_ranks: int, ranks: list[tuple], complete: bool) -> dict:
    """由快照计算汇总。ranks: [(rank, attempt, done, min_score, {score: [pos, neg]})]。"""
    # 水位：所有未结束 rank 的"已越过"阈值的最大值；严格大于水位即全员越过、到齐
    watermark = None
    if not complete:
        thresholds = []
        silent = False
        for _, _, done, min_score, _ in ranks:
            if done:
                continue
            if min_score is None:
                silent = True  # 有 rank 尚未上报任何批次
            else:
                thresholds.append(min_score)
        if not silent and thresholds:
            watermark = max(thresholds)

    # 合并各 rank 的同分段
    merged: dict[float, list[int]] = {}
    for _, _, _, _, segs in ranks:
        for s, (p, n) in segs.items():
            m = merged.setdefault(s, [0, 0])
            m[0] += p
            m[1] += n

    if complete:
        arrived = merged
    else:
        arrived = {s: v for s, v in merged.items() if watermark is not None and s > watermark}

    # 配对得分：段 s = P_s * (更低分负例数) + 0.5 * P_s * N_s（同分对跨卡/同卡均半分）
    segments = []
    cum_neg = 0
    for s in sorted(arrived):
        p, n = arrived[s]
        segments.append({"score": s, "pos": p, "neg": n, "pair_score": p * cum_neg + 0.5 * p * n})
        cum_neg += n
    segments.sort(key=lambda r: -r["score"])  # 高分段在前

    pos_total = sum(r["pos"] for r in segments)
    neg_total = sum(r["neg"] for r in segments)
    pair_score_total = sum(r["pair_score"] for r in segments)
    pair_count = pos_total * neg_total
    mean_pair_score = pair_score_total / pair_count if pair_count else None

    auc = None
    auc_note = None
    if complete:
        if pos_total == 0 and neg_total == 0:
            auc_note = "无法计算：全量数据缺少正例和负例"
        elif pos_total == 0:
            auc_note = "无法计算：全量数据缺少正例"
        elif neg_total == 0:
            auc_note = "无法计算：全量数据缺少负例"
        else:
            auc = mean_pair_score

    return {
        "round_id": round_id,
        "num_ranks": num_ranks,
        "complete": complete,
        "watermark": watermark,
        "arrived": {
            "segments": segments,
            "pos_total": pos_total,
            "neg_total": neg_total,
            "pair_count": pair_count,
            "pair_score_total": pair_score_total,
            "mean_pair_score": mean_pair_score,
        },
        "auc": auc,
        "auc_note": auc_note,
        "ranks": [
            {
                "rank": rank,
                "attempt": attempt,
                "done": done,
                "min_score": min_score,
                "reported_pos": sum(v[0] for v in segs.values()),
                "reported_neg": sum(v[1] for v in segs.values()),
            }
            for rank, attempt, done, min_score, segs in ranks
        ],
    }
