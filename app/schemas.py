"""请求体的 Pydantic 模型。

停跑判定（可选启用）：开轮时同时给出
- ``min_auc``：发版最低 AUC，全量 AUC 上界严格低于它才允许停跑；
- ``targets``：各卡（rank）应测的 ``{pos, neg}`` 正/负例清单，长度必须等于
  ``num_ranks``，且全轮清单中正例总数、负例总数都至少为 1（两类样本都须有）。

为便于不同调用方/演示脚本对接，开轮体接受若干等价写法（嵌套 ``stop_policy``
或顶层平铺、``quotas``/``plan`` 等别名、``[pos, neg]`` 二元组、按 rank 键控的
字典等），统一在 before-validator 中归一化为 ``min_auc`` / ``targets``。
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

MIN_AUC_KEYS = (
    "min_auc",
    "minimum_auc",
    "min_auc_threshold",
    "release_min_auc",
    "auc_floor",
    "auc_threshold",
    "threshold_auc",
)
POLICY_KEYS = (
    "stop_policy",
    "stop_config",
    "stop_check",
    "early_stop",
    "stop_rule",
    "stopping",
    "stop",
)
TARGETS_KEYS = (
    "targets",
    "target_counts",
    "rank_targets",
    "rank_quotas",
    "quotas",
    "quota",
    "plan",
    "manifest",
    "expected_counts",
    "sample_plan",
    "cards",
    "counts",
)
POS_KEYS = ("pos", "positive", "positives", "pos_count", "num_pos", "p")
NEG_KEYS = ("neg", "negative", "negatives", "neg_count", "num_neg", "n")
RANK_KEYS = ("rank", "rank_id", "card", "card_id", "index")


def extract_key(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in data and data[k] is not None:
            return data[k]
    return None


def norm_target(raw: Any) -> dict[str, int] | None:
    """把单个清单条目归一化为 ``{"pos": int, "neg": int, optional "rank": int}``。"""
    if isinstance(raw, TargetIn):
        return {"pos": raw.pos, "neg": raw.neg}
    if isinstance(raw, (list, tuple)):
        if len(raw) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw
        ):
            return {"pos": int(raw[0]), "neg": int(raw[1])}
        return None
    if isinstance(raw, dict):
        pos = next((raw[k] for k in POS_KEYS if k in raw), None)
        neg = next((raw[k] for k in NEG_KEYS if k in raw), None)
        if pos is None or neg is None:
            return None
        norm: dict[str, int] = {"pos": int(pos), "neg": int(neg)}
        rank = next((raw[k] for k in RANK_KEYS if k in raw), None)
        if rank is not None:
            norm["rank"] = int(rank)
        return norm
    return None


class TargetIn(BaseModel):
    """单卡应测的正例数 / 负例数清单。"""

    pos: int = Field(ge=0, description="该卡应测的正例总数（累计上报不得超出）")
    neg: int = Field(ge=0, description="该卡应测的负例总数（累计上报不得超出）")


class RoundIn(BaseModel):
    num_ranks: int = Field(ge=1, le=4096, description="参与本轮验证的 rank 数")

    # 停跑判定配置；二者同时为 None 表示本轮不启用停跑（行为与旧版一致）。
    min_auc: float | None = Field(
        default=None, ge=0.0, le=1.0, description="发版最低 AUC；上界严格低于此值才停跑"
    )
    targets: list[TargetIn] | None = Field(
        default=None, description="各卡应测正负例清单，顺序与 rank 0..num_ranks-1 对齐"
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_stop_config(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        out = dict(data)
        policy = next((data[k] for k in POLICY_KEYS if isinstance(data.get(k), dict)), None)

        min_auc = extract_key(data, MIN_AUC_KEYS)
        if policy is not None and min_auc is None:
            min_auc = extract_key(policy, MIN_AUC_KEYS)
        if min_auc is not None:
            out["min_auc"] = float(min_auc)

        targets_raw = extract_key(data, TARGETS_KEYS)
        if policy is not None and targets_raw is None:
            targets_raw = extract_key(policy, TARGETS_KEYS)

        if targets_raw is None:
            return out

        num_ranks = data.get("num_ranks", data.get("ranks", data.get("num_cards")))
        try:
            num_ranks = int(num_ranks) if num_ranks is not None else None
        except (TypeError, ValueError):
            num_ranks = None

        normalized: list[Any] = []
        rank_aligned: dict[int, dict[str, int]] = {}

        if isinstance(targets_raw, dict) and all(
            isinstance(k, str) and k.lstrip("-").isdigit() for k in targets_raw
        ):
            # 按 rank 键控：{"0": {"pos":..,"neg":..}, "1": [p,n]}
            for key, val in targets_raw.items():
                item = norm_target(val)
                if item is None:
                    continue
                rank_aligned[int(key)] = {"pos": item["pos"], "neg": item["neg"]}
        elif isinstance(targets_raw, (list, tuple)):
            for raw_item in targets_raw:
                item = norm_target(raw_item)
                if item is None:
                    normalized.append(raw_item)  # 保留原样，让 Pydantic 报清晰校验错误
                    continue
                if "rank" in item:
                    rank_aligned[item["rank"]] = {"pos": item["pos"], "neg": item["neg"]}
                else:
                    normalized.append({"pos": item["pos"], "neg": item["neg"]})
        else:
            # 单个对象被误放进 targets
            item = norm_target(targets_raw)
            if item is not None:
                normalized.append({"pos": item["pos"], "neg": item["neg"]})

        if rank_aligned:
            size = num_ranks if num_ranks is not None else (max(rank_aligned) + 1)
            aligned: list[dict[str, int] | None] = [None] * size
            for r, t in rank_aligned.items():
                if 0 <= r < size:
                    aligned[r] = t
            # 与顺序条目合并：顺序条目按空缺顺序填入
            seq_iter = iter(normalized)
            final: list[dict[str, int]] = []
            for slot in aligned:
                if slot is not None:
                    final.append(slot)
                else:
                    try:
                        final.append(next(seq_iter))
                    except StopIteration:
                        final.append({"pos": -1, "neg": -1})  # 触发范围校验
            out["targets"] = final
        else:
            out["targets"] = normalized
        return out

    @model_validator(mode="after")
    def check_stop_policy(self) -> "RoundIn":
        if (self.min_auc is None) != (self.targets is None):
            raise ValueError(
                "启用停跑判定必须同时提供 min_auc（发版最低 AUC）与 targets（各卡应测正负例数）；"
                "二者都不填则本轮不启用停跑判定"
            )
        if self.targets is not None:
            if self.min_auc is None:
                raise ValueError("启用停跑判定必须提供 min_auc")
            if len(self.targets) != self.num_ranks:
                raise ValueError(
                    f"targets 长度 {len(self.targets)} 与 num_ranks={self.num_ranks} 不一致："
                    "每个 rank 都要有一份应测正负例清单"
                )
            total_pos = sum(t.pos for t in self.targets)
            total_neg = sum(t.neg for t in self.targets)
            if total_pos <= 0 or total_neg <= 0:
                raise ValueError(
                    "启用停跑判定要求全轮两类样本都须有：清单正例总数与负例总数都必须至少为 1"
                )
        return self


class BatchEntry(BaseModel):
    score: float = Field(allow_inf_nan=False, description="分数；同一 rank 内按降序上报")
    pos: int = Field(ge=0, description="该分数上的正例数")
    neg: int = Field(ge=0, description="该分数上的负例数")

    @model_validator(mode="after")
    def _not_both_zero(self) -> "BatchEntry":
        if self.pos == 0 and self.neg == 0:
            raise ValueError("pos 与 neg 不能同时为 0")
        return self


class BatchIn(BaseModel):
    rank: int = Field(ge=0, description="rank 编号，从 0 开始")
    attempt: int = Field(ge=1, description="尝试号：开轮时为 1，换发后必须用新值")
    entries: list[BatchEntry] = Field(
        default_factory=list,
        description="批内分数必须降序；同一分数可跨批续报",
    )
    done: bool = Field(default=False, description="末批标记：该 rank 上报结束")
