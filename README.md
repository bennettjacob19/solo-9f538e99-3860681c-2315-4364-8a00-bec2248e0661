# 验证集 ROC AUC 汇总服务

质检模型分卡发版前的验证集 ROC AUC 汇总接口。各 rank 按分数降序分批上报
`(分数, 正例数, 负例数)`，服务维护"到齐水位"，查询返回已到齐高分段、段内正负例数
与配对得分；全部 rank 末批结束后，以全量配对平均得分输出 AUC。

在此基础上新增**提前停跑判定**（可选启用）：开轮时填写各卡应测的正负例清单与发版
最低 AUC；服务按清单强制配额（超量/末批未报足整批退回），申请停跑时只用当前尝试
已到齐的高分段求全量 AUC 的最有利顺序上界，**仅当上界严格低于下限**才停跑，为值班员
省下剩余卡时。未启用的轮次行为与旧版完全一致。

## 实现

### 结构

```
app/
  main.py      FastAPI 路由与异常映射（含 /rounds/{id}/stop）
  schemas.py   请求体校验（Pydantic；停跑配置兼容多种等价写法）
  store.py     轮次状态、水位/配对得分、配额与停跑上界核心逻辑（内存实现，单锁）
tests/test_auc.py   原有端到端测试（10 个）
tests/test_stop.py  停跑判定端到端测试（46 个）
scripts/demo.py     实跑演示脚本（场景 A–F：跨批/重跑/缺类 + 停跑/继续/核算时换发）
Dockerfile, docker-compose.yml
```

## 规则与语义

### 基础汇总（未启用停跑时照旧）

- **开一轮**：`POST /rounds` 填 `num_ranks`，返回 `round_id`；各 rank 初始 `attempt=1`。
  旧请求体 `{"num_ranks": n}` 仍然合法，等价于不启用停跑判定。
- **分批上报**：`POST /rounds/{rid}/batches`，体为 `{rank, attempt, entries:[{score,pos,neg}], done}`。
  - 批内分数必须降序；跨批只允许同分续报，不允许回升（违反 → 400）。
  - `pos/neg` 均 ≥ 0 且不同时为 0（违反 → 422）。
  - `done=true` 为末批标记；结束后该 rank 再报 → 409。
- **到齐水位**：未结束的 rank 以"当前已上报的最小分"为已越过阈值，水位 = 所有未结束
  rank 阈值的最大值。**严格大于水位的分数即被所有未结束 rank 越过，记为到齐**；
  有 rank 尚未上报任何批次时无到齐分数（`watermark=null`）；全部末批结束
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

### 停跑判定（可选启用）

**启用方式**：`POST /rounds` 时同时给出 `min_auc`（发版最低 AUC，∈ [0,1]）与
`targets`（各卡应测的 `{pos, neg}` 清单，长度必须等于 `num_ranks`，顺序对齐 rank
0..N-1）。开轮校验还要求**全轮清单正例总数与负例总数都 ≥ 1**（全轮两类样本都须有），
否则 422。只给其中一个 → 422；都不给 → 未启用。

```json
{
  "num_ranks": 1,
  "min_auc": 0.8,
  "targets": [{"pos": 10, "neg": 10}]
}
```

多卡示例（2 张卡，清单长度与 `num_ranks` 一致）：

```json
{
  "num_ranks": 2,
  "min_auc": 0.85,
  "targets": [{"pos": 100, "neg": 100}, {"pos": 60, "neg": 90}]
}
```

> 请求体兼容写法（归一化为同一配置）：嵌套 `stop_policy`/`stop_config` 等对象；
> 顶层平铺 `min_auc` + `quotas`/`quota`/`plan`/`manifest` 等别名；清单条目支持
> `{"positive":..,"negative":..}`、`[pos, neg]` 二元组、按 rank 键控的字典
> `{"0": {"pos":..,"neg":..}}`。规范契约以上面的 `min_auc`/`targets` 为准。

**清单配额（仅启用轮次生效；按当前 attempt 累计）**：

- 某卡本批写入后累计正例 > 清单 `pos` 或负例 > 清单 `neg` → **整批退回**（400，
  明细含 `累计超出清单…整批退回，本批任何计数均未写入`），批次校验全部通过后才写状态，
  因此被拒批次对计数、水位零影响。
- 提交 `done=true` 末批时累计仍不等于清单（配额下不可能超过，故即"未报足"）→
  **整批退回**（400，含 done 标记一并回滚），rank 保持未结束；值班员补齐缺口后
  重新提交末批即可（被退回批次里的计数需随补报重新发送）。
- 清单恰好报足时，空 `entries` 的 `done=true` 末批也合法（与基线演示习惯一致）。
- 换发后该卡 attempt 自增、段清空，配额在新 attempt 上重新累计；清单本身不变。

**停跑上界（`POST /rounds/{rid}/stop` 申请，锁内快照核算+原子判定）**：

1. 取**当前 attempt** 的到齐高分段（与 summary 同一套水位口径），记段间已确定的
   配对总得分 `S_AA`、到齐正/负例数 `P_A / N_A`；
2. 清单全量为 `P = Σ target.pos`、`N = Σ target.neg`。按降序上报协议与水位定义，
   所有未到齐样本（含已报但低于水位的段、各卡尚未报的清单尾样）分数都严格低于
   到齐段，故把它们统一视为更低分；
3. 其余样本在低分段内按**最有利顺序**排列（剩余正例全部置于剩余负例之上，同分对
   不损失），全量配对总得分的上界为
   `U_num = S_AA + P_A·(N−N_A) + (P−P_A)·(N−N_A) = S_AA + P·(N−N_A)`，
   全量 AUC 上界：

   ```
   U = (S_AA + P · (N − N_A)) / (P · N)
   ```

   （到齐负例 × 剩余正例这一类对在"其余样本分数更低"的结构下恒为 0；该公式已用
   300 组小规模穷举最优排序对拍、以及随机轮次多快照"上界 ≥ 最终真实 AUC"属性测试验证。）

**判定与状态机**：

- `U < min_auc`（**严格**低于；相等不算）→ 置 `stopped=true`，冻结 `stop_bound=U`
  与说明，返回 `{stopped:true, upper_bound:U, ...}`（200）。
- `U ≥ min_auc` → 不停，返回 `{stopped:false, upper_bound:U, ...}`（200），轮次继续；
  值班员可在后续上报后再次申请（每次按最新快照重新核算）。
- 轮次已收齐 → `/stop` 返回 409，照常查询最终 AUC；未启用轮次 → `/stop` 返回 400。
- 已停跑：`GET /summary` 与 `GET /rounds/{id}/stop` 显示 `stop.status="stopped"`、
  `upper_bound`/`upper_bound_at_stop`（判定当时的上界）、`min_auc`；顶层 `stopped=true`、
  `auc=null`，`auc_note` 说明停跑原因；此后任何批次上报（含旧 attempt）与换发一律
  409；重复 `POST /stop` 幂等返回同一冻结结论。
- **核算不锁死上报**：核算只是一次快照上的纯计算，不存在"核算中"的中间拒绝态；
  并发上报/换发与 `/stop` 经同一把锁线性化。换发会撤下旧 attempt 全部段，旧尝试
  数据不再参与任何核算（旧 attempt 迟到批次 409），因此"已经换发的旧尝试不能作为
  停跑依据"由状态结构本身保证。
- 若有卡尚未上报、到齐段为空，`U=1.0`，无法证明不达标 → 必然继续跑。

### 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/rounds` | 开一轮（`num_ranks`；可选 `min_auc`+`targets` 启用停跑） |
| GET | `/rounds` | 列出轮次（含 `stop_enabled`/`stopped`） |
| POST | `/rounds/{rid}/batches` | 上报一个批次（降序，末批 `done=true`；启用轮强制清单配额） |
| POST | `/rounds/{rid}/ranks/{rank}/reissue` | 换发 attempt 并撤下旧批（停跑后 409） |
| POST | `/rounds/{rid}/stop` | 申请停跑：核算上界，严格低于下限才停（幂等） |
| GET | `/rounds/{rid}/stop` | 只读查询停跑状态、下限与上界 |
| GET | `/rounds/{rid}/summary` | 到齐分段、配对得分、AUC 与停跑状态/上界 |
| GET | `/docs` | Swagger UI 交互演示（含新接口与请求 schema） |

`POST /rounds/{rid}/stop-check` 与 `/rounds/{rid}/early-stop` 是 `/stop` 的等价别名
（同样会原子判定并停跑），方便不同调用方对接。

### 查询响应要点（启用停跑的轮次）

```json
{
  "complete": false,
  "watermark": 0.9,
  "arrived": {
    "segments": [{"score": 0.99, "pos": 0, "neg": 9, "pair_score": 0.0}],
    "pos_total": 0, "neg_total": 9,
    "pair_count": 0, "pair_score_total": 0.0, "mean_pair_score": null
  },
  "auc": null,
  "auc_note": null,
  "stop_enabled": true,
  "stopped": false,
  "stop_status": "running",
  "stop_upper_bound": 0.1,
  "stop": {
    "enabled": true,
    "status": "running",
    "min_auc": 0.8,
    "targets": [{"rank": 0, "pos": 10, "neg": 10}],
    "planned_pos": 10, "planned_neg": 10,
    "upper_bound": 0.1,
    "upper_bound_at_stop": null,
    "strictly_below_floor": true,
    "arrived_pos_total": 0, "arrived_neg_total": 9,
    "reason": "当前上界已严格低于下限，可申请停跑"
  },
  "ranks": [{"rank": 0, "attempt": 1, "done": false, "min_score": 0.9,
             "reported_pos": 1, "reported_neg": 9,
             "target_pos": 10, "target_neg": 10}]
}
```

停跑后同一响应中 `stopped=true`、`stop.status="stopped"`、
`stop.upper_bound == stop.upper_bound_at_stop == 0.1`、`auc=null`，
`auc_note` 为"本轮已提前停跑：判定时全量 AUC 上界 0.100000 严格低于发版最低
AUC 0.800000；最终 AUC 留空，上报与换发均已拒绝"。

## 运行

```bash
# Docker Compose（推荐，交付环境的标准启动方式）
docker compose up --build
# 打开 http://127.0.0.1:8000/docs 交互演示；或跑实跑脚本：
python scripts/demo.py http://127.0.0.1:8000

# 本地开发（与 Dockerfile 中 CMD 完全一致的启动命令）
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
pytest -q                      # 测试（56 passed）
python scripts/demo.py         # 实跑演示（需服务已启动；场景 A–F 带自检断言）
```

## 实测

本仓库交付前在沙箱内实际执行（Python 3.11.2，按 `requirements*.txt` 锁定版本建独立
venv：fastapi 0.165.0 / pydantic 2.14.4 / pytest 9.2.0 / httpx 0.29.0；
**本沙箱无 docker 二进制也无守护进程/socket，Compose 未实跑，见"待补项"**）：

- `pytest -q`：**56 passed**（原 10 个全部保持通过 + 新增 `tests/test_stop.py` 46 个）。
  新增覆盖：未启用轮次照旧（无配额、`/stop` 400）；开轮配置 7 类非法 payload → 422 与
  3 种兼容写法 201；正/负例超量整批退回且状态零变更；末批未报足整批退回后补齐收齐；
  空 done 在报足时合法；上界公式对独立暴力参考的 20 组随机对拍 + 300 组穷举最优排序
  对拍；`U=0.1 < 0.8` 停跑全链路（响应/查询/冻结上界/auc 留空/上报换发 409/幂等/
  列表标记/别名路由）；`U=1.0 ≥ 0.8` 继续跑并收齐得 `auc=0.945` 与暴力对拍一致；
  **`U` 恰等于下限 0.5 不停**（严格不等号）后跑完得 0.375；无上报时 `U=1.0` 不停；
  换发后上界从 0.1 复位到 1.0、旧 attempt 409（"核算时换发"）；`/stop` 与换发并发
  12 轮线性化竞态（两种一致结局均断言）；3 rank 随机轮在每个中间快照验证
  `实时上界 ≥ 最终暴力 AUC` 且收齐后上界收敛为 AUC；并发核算+上报冒烟；
  `/docs` 与 `/openapi.json` 暴露新路径/字段。
- 以 Dockerfile 同款命令 `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
  实跑服务（`GET /`、`GET /docs`、`GET /openapi.json` 均 200，OpenAPI 含
  `/rounds/{round_id}/stop` 的 get/post 与 `RoundIn.min_auc/targets`），随后执行
  `python scripts/demo.py http://127.0.0.1:8000`：**24 项自检全部 PASS，进程退出码 0**。
  三个要求的场景实测要点：
  - **停跑（场景 D）**：清单 10 正/10 负、下限 0.8；rank 报 `0.99 段 9 负 + 0.9 段
    1 正`（水位 0.9，到齐仅 0.99 段）→ 实时/判定上界均为 **0.1**；`POST /stop` 返回
    `stopped=true`；summary 显示 `stop.status=stopped`、
    `upper_bound_at_stop=0.1`、`auc=null`；停跑后批次与换发均 **409**，重复申请
    `already_stopped=true`。
  - **继续跑（场景 E）**：同清单报 `0.99 段 9 正 + 0.9 段 1 负` → 上界 **1.0**；
    `/stop` 返回 `stopped=false`；补报 `0.5 段 1 正 9 负` 收齐 →
    `auc=0.945`（与 Mann-Whitney 暴力对拍一致）；收齐后 `/stop` → 409。
  - **核算时换发（场景 F）**：attempt=1 绝望前缀核算上界 0.1；换发 attempt=2 后
    旧段撤下、核算上界复位 **1.0**；旧 attempt 迟到批次 **409**；新 attempt 优质数据
    收齐 `auc=0.945`。
- `docker-compose.yml` 已用 YAML 解析校验结构（服务、构建、端口 `8000:8000`）；
  `Dockerfile` 为标准 `pip install -r requirements.txt + uvicorn` 启动，与本地实跑命令
  一致。

## 待补项

- **Docker Compose 未在本环境实跑**：该沙箱无 `docker` 命令、无 daemon、无
  `/var/run/docker.sock`（与上一版交付时相同限制）。已完成的替代验证：compose YAML
  结构校验通过；用 Dockerfile 中完全相同的 uvicorn 启动命令在锁定依赖的 venv 中实跑
  并通过全部接口/演示。请在有 Docker 的机器上执行 `docker compose up --build`，
  打开 http://127.0.0.1:8000/docs 按场景 D–F 复核一次。
- **持久化**：状态在内存中，进程重启即丢失（含停跑结论与清单）。生产需落盘
  （如 Redis/Postgres）或定期快照恢复；停跑状态尤其需要持久化以防重启后重复跑卡。
- **幂等去重**：网络重试导致的同批重复上报目前会重复计数（清单配额会放大该问题：
  重试可能误触超量 400）。可加客户端批次号做去重。
- **鉴权与限流**：接口无认证，仅限内网/流水线内使用；停跑/换发属高影响操作，
  对外需加鉴权与操作审计（记录值班员、申请时间、当时上界）。
- **规模**：分段按分数值聚合，内存随"不同分数个数"增长；上界核算为 O(分段数 log)，
  超高基数场景需评估分桶或外部存储。
- **多实例**：单进程内存态，不能水平扩展；多副本需共享存储或一致性哈希路由。
- **停跑上界的口径**：当前严格按需求给定的保守构造（未到齐样本一律视为低于到齐段、
  低分段内最有利排序）实现；它是"能否证明不达标"的充分判据（假阴性=继续跑，安全），
  不保证给出最紧的数值上界。若后续需要更紧的界，可结合各卡已报但未到齐段的真实分数
  与剩余尾样的降序位置细化。
