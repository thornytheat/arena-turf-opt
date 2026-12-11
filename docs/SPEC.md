# arena_turf_opt 数据契约与接口规范

## 1. 领域数据契约

### 1.1 观测与候选垫层记录 (`PaddockObservation`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `record_id` | `str` | 观测唯一标识 |
| `arena_id` | `str` | 马术场馆/片区编号（如 `arena-north-01`） |
| `shard_id` | `str` | 归属分片标识 |
| `mix_id` | `str` | 候选海砂毛毡混拌配方编号 |
| `event_tier` | `str` | 赛事等级（如 `STANDARD`、`CSI3_STAR`、`CSI5_STAR`） |
| `observed_at` | `int` | 观测时间戳（Unix 秒） |
| `sand_mesh_mm` | `float \| None` | 海砂中值粒径（mm） |
| `felt_ratio_pct` | `float \| None` | 聚酯毛毡纤维掺比（%） |
| `moisture_pct` | `float \| None` | 垫层含水率（%） |
| `rebound_kn` | `float \| None` | 落锤冲击回弹模量（kN） |
| `shear_mpa` | `float \| None` | 蹄铁剪切抓地力（MPa） |
| `drain_mmh` | `float \| None` | 渗透排水速率（mm/h） |
| `target_elasticity` | `float` | 目标弹性评估标签（0.0 ~ 1.0） |
| `sample_weight` | `float` | 样本基础权重（> 0） |
| `is_padding` | `bool` | 是否为定长微批填充空槽位 |

### 1.2 规范键与时间窗约束
- 规范排序键：`canonical_key = (arena_id, shard_id, mix_id, observed_at, record_id)`。
- 养护时间窗：半开区间 `[window_start, window_end)`；超出区间或 `is_padding=True` 的记录不进入特征统计、归约与精排梯度计算。

### 1.3 数值不变式与误差上界
- **定点整数缩放因子**：`FIXED_SCALE = 10**15`。
- **五态等价残差容限**：单条、微批、合批、乱序与分片切分五种执行形态下，聚合均值残差 `<= 1e-12`、方差残差 `<= 1e-12`、精排权重最大分量差 `<= 1e-12`、候选配方排序顺序 100% 一致。
- **极端量纲保护**：输入含 `1e120`、`1e-120`、`-999.0`、`NaN` 或零方差常量列时，缩放输出必须全部为有限浮点数（`math.isfinite` 为真），不得抛出除零或溢出异常。
- **大基底抵消防护**：对形如 `1e9 + delta` 的序列计算均值与方差，相对真实解析方差误差 `<= 1e-9`。

## 2. HTTP API 规范

所有接口返回 `application/json; charset=utf-8`。

### `GET /healthz`
返回服务健康状态、当前规则代次、检查点版本号及活跃分片计数。

### `GET /routes`
返回已注册路由与方法列表。

### `POST /arena/footing/rank`
请求体：
```json
{
  "batch_id": "batch-20261210-001",
  "rule_epoch": "epoch-2026-q4-v1",
  "window_start": 1700000000,
  "window_end": 1700003600,
  "micro_batch_size": 4,
  "records": [...]
}
```
响应包含：`batch_id`、`rule_epoch`、`idempotent_replay`、`checkpoint_version`、`ranked_mixes`、`weights`、`quarantined_shards`、`probe_report`。重复提交相同 `batch_id` 且载荷摘要一致时返回幂等重放回执；相同 `batch_id` 但载荷摘要不同返回 HTTP `409`。

### `GET /arena/vault`
返回当前规则代次列表、活跃权重检查点快照、最近批次幂等回执与已撤回分片清单。

### `POST /arena/shards/retract`
请求体：`{"shard_id": "shard-west-03", "reason": "sensor_recalibration"}`。
将指定分片置为撤回态（持久登记于 `shard_retractions`，并把该分片全部贡献明细标记为 `RETRACTED`），按原批次顺序对剩余有效历史逐批重放，重建与“该分片从未上报”完全一致的权重、隔离结果与各批榜单，返回新检查点版本号、更新后权重、`remaining_shards` 与 `quarantined_shards`。受影响的旧 `batch_id` 以相同载荷重试时返回重建后的有效回执（回执状态 `REBUILT_AFTER_RETRACTION`，响应含 `retraction_rebuilt=true`），不得返回撤回前的作废榜单；撤回生效后新提交批次一律剔除已撤回分片的观测。并发上报与撤回由流水线锁线性化：撤回前已完整提交的批次照常出榜，撤回后的新榜不得混入作废观测。600 条观测的撤回端到端耗时 ≤ 1 秒，`tracemalloc` 峰值内存 ≤ 8 MiB。

### `POST /arena/rules`
请求体：
```json
{
  "epoch_id": "epoch-2027-q1-v2",
  "weights": {"sand_mesh_mm": -0.2, "felt_ratio_pct": 0.5, "moisture_pct": 0.3, "rebound_kn": 0.6, "shear_mpa": 0.45, "drain_mmh": 0.25},
  "l2_lambda": 0.02,
  "clip_norm": 2.0,
  "activate": true
}
```
注册新规则代次；若 `activate=true` 则切换活跃代次并重置累积器状态。

## 3. CLI 规范

入口命令：`python3 -m arena_turf_opt <subcommand>`

- `demo`：使用内置多赛场海砂毛毡样本运行完整流水线并输出五态等价对拍与优选排序 JSON。
- `bench --paddocks <N> --batch-size <B>`：构造 `N` 条赛场观测执行端到端归约与重排基准，输出吞吐量（records/s）、P95 批次耗时（ms）、`tracemalloc` 峰值内存（KB）与 O(N) 线性度比值。
- `fault-replay`：依次注入积水板结/落锤尖峰分片、五星长尾保护场馆、极端量纲与哨兵值、跨代次混入、乐观锁并发冲突与迟到分片撤回故障，输出每项演练的断言结果。
- `serve --host <H> --port <P> --db <PATH>`：启动多线程 HTTP 服务。

## 4. 二期契约扩展预留

1. `PaddockObservation` 预留可扩展属性字典 `climate_meta`，供二期接入风速、太阳辐射与地表温度梯度特征而不破坏现有序列反序列化。
2. `RuleEpochSpec` 预留 `season_profile` 字段，供二期按季节气候族进行分桶路由。
3. `VaultSnapshot` 预留摘要校验字段，供二期对接跨赛区离线同步与加密校验。
