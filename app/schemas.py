"""请求体的 Pydantic 模型。"""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class RoundIn(BaseModel):
    num_ranks: int = Field(ge=1, le=4096, description="参与本轮验证的 rank 数")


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
