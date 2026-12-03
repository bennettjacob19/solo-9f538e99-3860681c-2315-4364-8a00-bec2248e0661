"""FastAPI 入口：验证集 ROC AUC 汇总服务。"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .schemas import BatchIn, RoundIn
from .store import RoundError, Store

app = FastAPI(
    title="验证集 ROC AUC 汇总服务",
    version="0.2.0",
    description=(
        "各 rank 按分数降序分批上报（分数, 正例数, 负例数），同分可跨批，末批标记结束。"
        "服务维护到齐水位：所有未结束 rank 都越过的分数才算到齐。"
        "查询返回已到齐高分段、段内正负例数与配对得分；收齐后以全量配对平均得分给出 ROC AUC。"
        "收齐前可为某 rank 换发 attempt 并撤下其旧批，旧 attempt 的迟到批次一律拒收。\n\n"
        "**提前停跑判定（可选启用）**：`POST /rounds` 时填写 `min_auc`（发版最低 AUC）与 "
        "`targets`（各卡应测的正/负例清单，长度等于 num_ranks，全轮两类样本都须有）即启用。"
        "启用后：某卡当前 attempt 累计超出清单、或提交末批时未报足，整批退回；"
        "`POST /rounds/{rid}/stop` 只用当前 attempt 的到齐高分段核算全量 AUC 最有利顺序上界，"
        "仅当**严格低于** `min_auc` 才停跑；停跑后查询显示状态与当时上界、`auc=null`，"
        "上报与换发一律 409。上界不低于下限或轮次已收齐时继续走原流程。"
    ),
)
store = Store()


@app.exception_handler(RoundError)
async def round_error_handler(_: Request, exc: RoundError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.get("/", summary="服务信息")
def root() -> dict:
    return {"service": "验证集 ROC AUC 汇总服务", "docs": "/docs", "openapi": "/openapi.json"}


@app.post("/rounds", status_code=201, summary="开一轮验证（填 rank 数；可选填停跑清单与最低 AUC）")
def create_round(body: RoundIn) -> dict:
    targets = None
    if body.targets is not None:
        targets = [(t.pos, t.neg) for t in body.targets]
    return store.create_round(body.num_ranks, min_auc=body.min_auc, targets=targets)


@app.get("/rounds", summary="列出全部轮次")
def list_rounds() -> list[dict]:
    return store.list_rounds()


@app.post("/rounds/{round_id}/batches", status_code=202, summary="上报一个分数批次（降序，末批置 done）")
def ingest_batch(round_id: str, body: BatchIn) -> dict:
    return store.ingest(round_id, body.rank, body.attempt, body.entries, body.done)


@app.post(
    "/rounds/{round_id}/ranks/{rank}/reissue",
    summary="为某 rank 换发 attempt 并撤下其旧批（停跑轮停跑后拒绝）",
)
def reissue_attempt(round_id: str, rank: int) -> dict:
    return store.reissue(round_id, rank)


@app.post(
    "/rounds/{round_id}/stop",
    summary="申请提前停跑：核算全量 AUC 上界，仅严格低于下限才停",
)
def apply_stop(round_id: str) -> dict:
    return store.apply_stop(round_id)


# 等价路径别名，便于不同调用方对接；语义与 /stop 完全一致（一次申请、原子判定）。
@app.post(
    "/rounds/{round_id}/stop-check",
    include_in_schema=False,
    summary="停跑核算（/stop 的别名）",
)
def apply_stop_check(round_id: str) -> dict:
    return store.apply_stop(round_id)


@app.post(
    "/rounds/{round_id}/early-stop",
    include_in_schema=False,
    summary="提前停跑（/stop 的别名）",
)
def apply_early_stop(round_id: str) -> dict:
    return store.apply_stop(round_id)


@app.get(
    "/rounds/{round_id}/stop",
    summary="查询停跑状态、下限与核算上界",
)
def get_stop_status(round_id: str) -> dict:
    return store.stop_status(round_id)


@app.get("/rounds/{round_id}/summary", summary="查询到齐高分段、配对得分、AUC 与停跑状态/上界")
def get_summary(round_id: str) -> dict:
    return store.summary(round_id)
