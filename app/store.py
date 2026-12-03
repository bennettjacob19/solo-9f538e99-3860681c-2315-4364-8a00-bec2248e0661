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

停跑判定（开轮时填各卡正负例清单 targets 与发版最低 AUC min_auc 后启用）：
- 清单即配额：某卡当前 attempt 累计正/负例不得超过清单，否则整批退回（不写入）；
  提交 done 末批时累计必须恰好报足清单，否则整批退回、rank 仍未结束。
- 申请停跑时，只取当前 attempt 的到齐高分段（与查询同一套水位口径），把清单中
  其余全部样本视为严格低于这些高分段，并在低分段内按最有利顺序（所有剩余正例排在
  剩余负例之上）求全量 AUC 上界：
      U = (S_AA + P_total * (N_total - N_A)) / (P_total * N_total)
  其中 S_AA 为到齐段之间已确定的配对总得分，N_A 为到齐负例数。
  仅当 U 严格低于 min_auc 时才置轮次为 stopped；否则继续跑。
- stopped 后：summary 显示停跑状态与判定当时冻结的上界，auc 恒为 null；
  上报与换发一律 409；重复申请停跑幂等返回同一结论。
- 换发会清空该 rank 当前 attempt 的全部段，旧 attempt 数据不复存在，天然不能作为
  停跑依据；所有判定都只读当前 attempt 的快照。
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


@dataclass(frozen=True)
class StopPolicy:
    """开轮时填写的停跑判定清单与发版下限。"""

    min_auc: float
    targets: tuple[tuple[int, int], ...]  # 每个 rank 的 (应测正例数, 应测负例数)

    @property
    def planned_pos(self) -> int:
        return sum(p for p, _ in self.targets)

    @property
    def planned_neg(self) -> int:
        return sum(n for _, n in self.targets)


@dataclass
class RoundState:
    round_id: str
    num_ranks: int
    ranks: list[RankState]
    stop_policy: StopPolicy | None = None
    stopped: bool = False
    stop_bound: float | None = None  # 停跑判定当时核算出的上界（冻结）
    stop_message: str | None = None

    @property
    def complete(self) -> bool:
        return all(r.done for r in self.ranks)


# 快照类型：(rank, attempt, done, min_score, {score: [pos, neg]})
RankSnap = tuple[int, int, bool, float | None, dict[float, list[int]]]


class Store:
    """进程内轮次存储；所有读写经同一把锁，查询先取同一时刻快照再计算。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rounds: dict[str, RoundState] = {}

    # ---- 轮次管理 ----

    def create_round(
        self,
        num_ranks: int,
        min_auc: float | None = None,
        targets: list[tuple[int, int]] | None = None,
    ) -> dict:
        with self._lock:
            round_id = uuid.uuid4().hex[:12]
            policy = None
            if min_auc is not None and targets is not None:
                policy = StopPolicy(min_auc=min_auc, targets=tuple(targets))
            self._rounds[round_id] = RoundState(
                round_id=round_id,
                num_ranks=num_ranks,
                ranks=[RankState(rank=i) for i in range(num_ranks)],
                stop_policy=policy,
            )
            return {
                "round_id": round_id,
                "num_ranks": num_ranks,
                "attempts": {str(i): 1 for i in range(num_ranks)},
                "stop_enabled": policy is not None,
                "stop": self._policy_echo(policy),
            }

    def list_rounds(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "round_id": r.round_id,
                    "num_ranks": r.num_ranks,
                    "complete": r.complete,
                    "stop_enabled": r.stop_policy is not None,
                    "stopped": r.stopped,
                }
                for r in self._rounds.values()
            ]

    # ---- 批次上报 ----

    def ingest(self, round_id: str, rank: int, attempt: int, entries, done: bool) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            if rnd.stopped:
                raise RoundError(
                    409,
                    f"轮次 {round_id} 已提前停跑（{rnd.stop_message}），此后拒绝上报；"
                    "如需重跑请新开一轮",
                )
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

            # 停跑清单配额校验：全部通过后才写入，保证"退回整批"时状态零变更。
            if rnd.stop_policy is not None:
                target_pos, target_neg = rnd.stop_policy.targets[rank]
                cur_pos = sum(v[0] for v in rs.segments.values())
                cur_neg = sum(v[1] for v in rs.segments.values())
                add_pos = sum(e.pos for e in entries)
                add_neg = sum(e.neg for e in entries)
                new_pos, new_neg = cur_pos + add_pos, cur_neg + add_neg
                if new_pos > target_pos or new_neg > target_neg:
                    raise RoundError(
                        400,
                        f"rank {rank} 累计超出清单：正例 {new_pos}/{target_pos}、"
                        f"负例 {new_neg}/{target_neg}（本批新增 正{add_pos}/负{add_neg}）；"
                        "整批退回，本批任何计数均未写入",
                    )
                if done and (new_pos != target_pos or new_neg != target_neg):
                    raise RoundError(
                        400,
                        f"rank {rank} 提交末批(done=true)时仍未报足清单："
                        f"正例 {new_pos}/{target_pos}、负例 {new_neg}/{target_neg}；"
                        "整批退回（含 done 标记），请补齐后重新提交末批",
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
            if rnd.stopped:
                raise RoundError(
                    409,
                    f"轮次 {round_id} 已提前停跑（{rnd.stop_message}），此后拒绝换发 attempt",
                )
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
                "note": "旧批次已撤下，其他 rank 无需重报；旧 attempt 的迟到批次将被拒收；"
                "停跑核算只认当前 attempt，旧尝试不能作为停跑依据",
            }

    # ---- 申请停跑（核算 + 判定，锁内原子完成） ----

    def apply_stop(self, round_id: str) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            if rnd.stop_policy is None:
                raise RoundError(
                    400,
                    "本轮开轮时未启用停跑判定：开轮需填写各卡应测正负例数 targets 与 "
                    "发版最低 AUC min_auc；未启用的轮次按原流程运行",
                )
            if rnd.stopped:
                return self._stop_decision(rnd, upper_bound=rnd.stop_bound, already=True)
            if rnd.complete:
                raise RoundError(409, "轮次已收齐，照常输出最终 AUC，无需停跑")

            snap = self._snapshot(rnd)
            analysis = analyze_arrived(snap, complete=False)
            upper_bound = compute_upper_bound(analysis, rnd.stop_policy)
            floor = rnd.stop_policy.min_auc
            if upper_bound < floor:  # 严格低于才停；相等或更高都继续
                rnd.stopped = True
                rnd.stop_bound = upper_bound
                rnd.stop_message = (
                    f"当前尝试到齐高分段核算的全量 AUC 上界 {upper_bound:.6f} "
                    f"严格低于发版最低 AUC {floor:.6f}，已提前停跑"
                )
                return self._stop_decision(rnd, upper_bound=upper_bound, already=False)
            return self._stop_decision(rnd, upper_bound=upper_bound, already=False)

    # ---- 汇总查询 ----

    def summary(self, round_id: str) -> dict:
        with self._lock:
            rnd = self._get_round(round_id)
            # 锁内拷贝快照，锁外计算：每次查询用的都是同一时刻已接收的数据
            snap = self._snapshot(rnd)
            complete = rnd.complete
            num_ranks = rnd.num_ranks
            policy = rnd.stop_policy
            stopped = rnd.stopped
            frozen_bound = rnd.stop_bound
            stop_message = rnd.stop_message
        return build_summary(
            round_id,
            num_ranks,
            snap,
            complete,
            policy=policy,
            stopped=stopped,
            frozen_bound=frozen_bound,
            stop_message=stop_message,
        )

    # ---- 停跑状态只读查询 ----

    def stop_status(self, round_id: str) -> dict:
        summary = self.summary(round_id)
        block = summary["stop"]
        return {
            "round_id": round_id,
            "stop_enabled": summary["stop_enabled"],
            "stopped": summary["stopped"],
            "status": summary["stop_status"],
            "stop_status": summary["stop_status"],
            "upper_bound": summary["stop_upper_bound"],
            "auc_upper_bound": summary["stop_upper_bound"],
            "min_auc": block["min_auc"] if block else None,
            "auc": summary["auc"],
            "auc_note": summary["auc_note"],
            "stop": block,
        }

    # ---- 内部 ----

    @staticmethod
    def _snapshot(rnd: RoundState) -> list[RankSnap]:
        return [
            (r.rank, r.attempt, r.done, r.min_score, {s: list(v) for s, v in r.segments.items()})
            for r in rnd.ranks
        ]

    @staticmethod
    def _policy_echo(policy: StopPolicy | None) -> dict | None:
        if policy is None:
            return None
        return {
            "enabled": True,
            "min_auc": policy.min_auc,
            "targets": [
                {"rank": i, "pos": p, "neg": n} for i, (p, n) in enumerate(policy.targets)
            ],
            "planned_pos": policy.planned_pos,
            "planned_neg": policy.planned_neg,
        }

    def _stop_block(
        self,
        policy: StopPolicy,
        upper_bound: float | None,
        *,
        stopped: bool,
        frozen_bound: float | None,
        message: str | None,
        analysis: "ArrivedAnalysis | None" = None,
    ) -> dict:
        live_below = upper_bound is not None and upper_bound < policy.min_auc
        return {
            "enabled": True,
            "status": "stopped" if stopped else "running",
            "stopped": stopped,
            "min_auc": policy.min_auc,
            "targets": [
                {"rank": i, "pos": p, "neg": n} for i, (p, n) in enumerate(policy.targets)
            ],
            "planned_pos": policy.planned_pos,
            "planned_neg": policy.planned_neg,
            "upper_bound": frozen_bound if stopped else upper_bound,
            "upper_bound_at_stop": frozen_bound,
            "strictly_below_floor": True if stopped else live_below,
            "arrived_pos_total": analysis.pos_total if analysis is not None else None,
            "arrived_neg_total": analysis.neg_total if analysis is not None else None,
            "reason": message if stopped else (
                "上界未严格低于下限，无法证实不达标，继续跑" if not live_below else
                "当前上界已严格低于下限，可调用 POST /rounds/{id}/stop 申请停跑"
            ),
        }

    def _stop_decision(self, rnd: RoundState, *, upper_bound: float | None, already: bool) -> dict:
        assert rnd.stop_policy is not None
        analysis = analyze_arrived(self._snapshot(rnd), complete=rnd.complete)
        block = self._stop_block(
            rnd.stop_policy,
            upper_bound,
            stopped=rnd.stopped,
            frozen_bound=rnd.stop_bound,
            message=rnd.stop_message,
            analysis=analysis,
        )
        return {
            "round_id": rnd.round_id,
            "status": block["status"],
            "stopped": rnd.stopped,
            "already_stopped": already and rnd.stopped,
            "min_auc": rnd.stop_policy.min_auc,
            "upper_bound": block["upper_bound"],
            "auc_upper_bound": block["upper_bound"],
            "strictly_below_floor": block["strictly_below_floor"],
            "stop": block,
            "message": rnd.stop_message if rnd.stopped else block["reason"],
        }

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


@dataclass
class ArrivedAnalysis:
    """同一时刻快照的到齐分段分析结果。"""

    watermark: float | None
    segments: list[dict]          # 高分段在前，含 score/pos/neg/pair_score
    pos_total: int
    neg_total: int
    pair_count: int
    pair_score_total: float


def analyze_arrived(ranks: list[RankSnap], complete: bool) -> ArrivedAnalysis:
    """计算水位、到齐分段与配对得分（纯函数，快照入参）。"""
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
    return ArrivedAnalysis(
        watermark=watermark,
        segments=segments,
        pos_total=pos_total,
        neg_total=neg_total,
        pair_count=pos_total * neg_total,
        pair_score_total=pair_score_total,
    )


def compute_upper_bound(analysis: ArrivedAnalysis, policy: StopPolicy) -> float:
    """全量 AUC 最有利顺序上界。

    到齐高分段得分固定（S_AA）；清单中其余样本全部视为严格低于到齐段：
    - 到齐正例 × 剩余负例：到齐正例必胜，贡献 P_A * N_R；
    - 剩余正例 × 剩余负例：低分段内按最有利顺序（正例全在负例之上），贡献 P_R * N_R；
    - 到齐负例 × 剩余正例：剩余正例分数更低，贡献 0。
    合并 P_A*N_R + P_R*N_R = P_total * N_R = P_total * (N_total - N_A)。
    """
    p_total = policy.planned_pos
    n_total = policy.planned_neg
    remaining_neg = n_total - analysis.neg_total
    numerator = analysis.pair_score_total + p_total * remaining_neg
    return numerator / (p_total * n_total)


def build_summary(
    round_id: str,
    num_ranks: int,
    ranks: list[RankSnap],
    complete: bool,
    policy: StopPolicy | None = None,
    stopped: bool = False,
    frozen_bound: float | None = None,
    stop_message: str | None = None,
) -> dict:
    """由快照计算汇总。ranks: [(rank, attempt, done, min_score, {score: [pos, neg]})]。"""
    analysis = analyze_arrived(ranks, complete)
    segments = analysis.segments
    pos_total = analysis.pos_total
    neg_total = analysis.neg_total
    pair_count = analysis.pair_count
    pair_score_total = analysis.pair_score_total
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
    elif stopped:
        # 停跑轮次最终 AUC 留空；说明里带上判定当时的上界与下限
        if policy is not None and frozen_bound is not None:
            auc_note = (
                f"本轮已提前停跑：判定时全量 AUC 上界 {frozen_bound:.6f} "
                f"严格低于发版最低 AUC {policy.min_auc:.6f}；最终 AUC 留空，"
                "上报与换发均已拒绝"
            )
        else:
            auc_note = "本轮已提前停跑，最终 AUC 留空"

    stop_block = None
    stop_upper_bound = None
    if policy is not None:
        if stopped:
            stop_upper_bound = frozen_bound
        else:
            stop_upper_bound = compute_upper_bound(analysis, policy)
        live_below = stop_upper_bound is not None and stop_upper_bound < policy.min_auc
        stop_block = {
            "enabled": True,
            "status": "stopped" if stopped else "running",
            "stopped": stopped,
            "min_auc": policy.min_auc,
            "targets": [
                {"rank": i, "pos": p, "neg": n} for i, (p, n) in enumerate(policy.targets)
            ],
            "planned_pos": policy.planned_pos,
            "planned_neg": policy.planned_neg,
            "upper_bound": stop_upper_bound,
            "upper_bound_at_stop": frozen_bound,
            "strictly_below_floor": bool(stopped or live_below),
            "arrived_pos_total": pos_total,
            "arrived_neg_total": neg_total,
            "reason": stop_message if stopped else (
                "上界未严格低于下限，无法证实不达标，继续跑"
                if not live_below
                else "当前上界已严格低于下限，可申请停跑"
            ),
        }

    return {
        "round_id": round_id,
        "num_ranks": num_ranks,
        "complete": complete,
        "watermark": analysis.watermark,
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
        # 停跑判定：未启用时 stop_enabled=False、stop=None，其余字段与旧版一致
        "stop_enabled": policy is not None,
        "stopped": stopped,
        "stop_status": stop_block["status"] if stop_block else "disabled",
        "stop_upper_bound": stop_upper_bound,
        "auc_upper_bound": stop_upper_bound,
        "stop": stop_block,
        "ranks": [
            {
                "rank": rank,
                "attempt": attempt,
                "done": done,
                "min_score": min_score,
                "reported_pos": sum(v[0] for v in segs.values()),
                "reported_neg": sum(v[1] for v in segs.values()),
                "target_pos": policy.targets[rank][0] if policy is not None else None,
                "target_neg": policy.targets[rank][1] if policy is not None else None,
            }
            for rank, attempt, done, min_score, segs in ranks
        ],
    }
