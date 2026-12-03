# 验证集 ROC AUC 汇总服务

质检模型分卡发版前的验证集 ROC AUC 汇总接口。各 rank 按分数降序分批上报
`(分数, 正例数, 负例数)`，服务维护"到齐水位"，查询返回已到齐高分段、段内正负例数
与配对得分；全部 rank 末批结束后，以全量配对平均得分输出 AUC。

## 实现

### 结构

```
app/
  main.py     FastAPI 路由与异常映射
  schemas.py  请求体校验（Pydantic）
  store.py    轮次状态、水位/配对得分核心逻辑（内存实现，单锁）
tests/test_auc.py   端到端测试（TestClient）
scripts/demo.py     实跑演示脚本（同分跨批 / 中途重跑 / 缺负例）
Dockerfile, docker-compose.yml
```

### 规则与语义

- **开一轮**：`POST /rounds` 填 `num_ranks`，返回 `round_id`；各 rank 初始 `attempt=1`。
- **分批上报**：`POST /rounds/{rid}/batches`，体为 `{rank, attempt, entries:[{score,pos,neg}], done}`。
  - 批内分数必须降序；跨批只允许同分续报，不允许回升（违反 → 400）。
  - `pos/neg` 均 ≥ 0 且不同时为 0（违反 → 422）。
  - `done=true` 为末批标记；结束后该 rank 再报 → 409。
- **到齐水位**：未结束的 rank 以"当前已上报的最小分"为已越过阈值，水位 = 所有未结束
  rank 阈值的最大值。**严格大于水位的分数即被所有未结束 rank 越过，记为到齐**；
  有 rank 尚未上报任何批次时无到齐分数（响应中 `watermark=null`）；全部末批结束
  （`complete=true`）后全量到齐。
- **配对得分**：对到齐的每个分数段 s（各 rank 同分已合并），
  `pair_score = P_s × (分数严格低于 s 的到齐负例数) + 0.5 × P_s × N_s`。
  同分对无论跨卡还是同卡都得半分；各段求和 = 全量配对总得分，
  `mean_pair_score = 总得分 / (正例总数 × 负例总数)`。
- **AUC**：收齐后 `auc = 全量配对平均得分`；缺正例、缺负例或两者皆缺时 `auc=null`，
  `auc_note` 说明"无法计算：…"。
- **中途重跑**：收齐前 `POST /rounds/{rid}/ranks/{rank}/reissue` 换发 attempt（自增），
  该 rank 旧批次全部撤下，其他 rank 数据保留、无需重报；旧 attempt 的迟到批次 → 409。
  已收齐的轮次拒绝换发（409）。
- **一致性**：所有读写经同一把锁；查询在锁内拷贝同一时刻的快照后在锁外计算，
  每次查询用的都是同一时刻已接收的数据。

### 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/rounds` | 开一轮（填 rank 数） |
| GET | `/rounds` | 列出轮次 |
| POST | `/rounds/{rid}/batches` | 上报一个批次（降序，末批 `done=true`） |
| POST | `/rounds/{rid}/ranks/{rank}/reissue` | 换发 attempt 并撤下旧批 |
| GET | `/rounds/{rid}/summary` | 到齐分段、配对得分、AUC |
| GET | `/docs` | Swagger UI 交互演示 |

### 查询响应要点

```json
{
  "complete": false,
  "watermark": 0.7,                  // 严格大于它才到齐；null=已收齐或有 rank 未上报
  "arrived": {
    "segments": [{"score": 0.9, "pos": 1, "neg": 0, "pair_score": 2.0}],
    "pos_total": 6, "neg_total": 3,
    "pair_count": 18, "pair_score_total": 6.5,
    "mean_pair_score": 0.3611        // 到齐部分的平均配对得分
  },
  "auc": null, "auc_note": null,     // 收齐后给出；缺正/负例时说明无法计算
  "ranks": [{"rank": 0, "attempt": 1, "done": false, "min_score": 0.7,
             "reported_pos": 4, "reported_neg": 2}]
}
```

## 运行

```bash
# Docker Compose（推荐）
docker compose up --build
# 打开 http://127.0.0.1:8000/docs 交互演示

# 本地开发
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
pytest -q                      # 测试
python scripts/demo.py         # 实跑演示（需服务已启动）
```

## 实测

本仓库交付前在 Python 3.11 环境实际执行（本沙箱无 docker 守护进程，
Compose 未实跑，见"待补项"）：

- `pytest -q`：**10 passed**。覆盖：同分跨批与水位推进、段配对得分精确值、
  中途重跑（旧 attempt 迟到批次 409、其他 rank 保留）、收齐后拒绝换发、
  降序/回升/零计数等校验、缺正例/缺负例/全缺三种无法计算情形、
  4 rank 随机数据（0.1 网格制造大量同分 + 随机拆批 + rank2 中途重跑）
  与 Mann-Whitney 暴力对拍一致、并发上报与查询冒烟、`/docs` 与
  `/openapi.json` 可访问。
- `uvicorn` 实跑 + `python scripts/demo.py`：
  - 场景 A（同分跨批）：rank0 的 0.8、rank1 的 0.85 各分两批续报，水位按
    `max(各未结束 rank 最小分)` 推进（0.85 → 0.7），到齐段与配对得分逐段正确；
    收齐后 `auc=0.6836734693877551`，与本地暴力对拍完全一致。
  - 场景 B（中途重跑）：rank1 换发 `attempt=2` 后旧批撤下（`reported_pos=0`），
    旧 attempt 批次返回 `409`；rank0 已结束数据原样保留；重报后收齐
    `auc=0.6875`，与暴力对拍一致。
  - 场景 C（只有正例）：`auc=null`，`auc_note="无法计算：全量数据缺少负例"`。
  - `GET /docs` 与 `GET /openapi.json` 均返回 200。

## 待补项

- **Docker Compose 未在本环境实跑**：沙箱无 docker 守护进程。`Dockerfile` 为标准
  `pip install + uvicorn` 启动，与已验证的本地启动命令一致；请在有 docker 的机器上
  `docker compose up --build` 复核一次。
- **持久化**：状态在内存中，进程重启即丢失。生产需落盘（如 Redis/Postgres）或
  定期快照恢复。
- **幂等去重**：网络重试导致的同批重复上报目前会重复计数（靠降序校验只能挡住
  乱序）。可加客户端批次号做去重。
- **鉴权与限流**：接口无认证，仅限内网/流水线内使用；对外需加鉴权。
- **规模**：分段按分数值聚合，内存随"不同分数个数"增长；超高基数（如每样本一个
  唯一分数）场景需评估分桶或外部存储。
- **多实例**：单进程内存态，不能水平扩展；如需多副本需共享存储或一致性哈希路由。
