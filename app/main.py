"""FastAPI 入口：验证集 ROC AUC 汇总服务。"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .schemas import BatchIn, RoundIn
from .store import RoundError, Store

app = FastAPI(
    title="验证集 ROC AUC 汇总服务",
    version="0.1.0",
    description=(
        "各 rank 按分数降序分批上报（分数, 正例数, 负例数），同分可跨批，末批标记结束。"
        "服务维护到齐水位：所有未结束 rank 都越过的分数才算到齐。"
        "查询返回已到齐高分段、段内正负例数与配对得分；收齐后以全量配对平均得分给出 ROC AUC。"
        "收齐前可为某 rank 换发 attempt 并撤下其旧批，旧 attempt 的迟到批次一律拒收。"
    ),
)
store = Store()


@app.exception_handler(RoundError)
async def round_error_handler(_: Request, exc: RoundError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.get("/", summary="服务信息")
def root() -> dict:
    return {"service": "验证集 ROC AUC 汇总服务", "docs": "/docs", "openapi": "/openapi.json"}


@app.post("/rounds", status_code=201, summary="开一轮验证（填 rank 数）")
def create_round(body: RoundIn) -> dict:
    return store.create_round(body.num_ranks)


@app.get("/rounds", summary="列出全部轮次")
def list_rounds() -> list[dict]:
    return store.list_rounds()


@app.post("/rounds/{round_id}/batches", status_code=202, summary="上报一个分数批次（降序，末批置 done）")
def ingest_batch(round_id: str, body: BatchIn) -> dict:
    return store.ingest(round_id, body.rank, body.attempt, body.entries, body.done)


@app.post("/rounds/{round_id}/ranks/{rank}/reissue", summary="为某 rank 换发 attempt 并撤下其旧批")
def reissue_attempt(round_id: str, rank: int) -> dict:
    return store.reissue(round_id, rank)


@app.get("/rounds/{round_id}/summary", summary="查询到齐高分段、配对得分与 AUC")
def get_summary(round_id: str) -> dict:
    return store.summary(round_id)
