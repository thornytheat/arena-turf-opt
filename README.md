> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# arena_turf_opt — 马术赛场海砂毛毡混拌垫层优选微批分片聚合与重排等价

本项目基于纯 Python 3.11 标准库实现，面向马术障碍赛与盛装舞步场地养护场景，完成多片区气候温湿与海砂/聚酯毛毡拌合配方批次的接入、版本化特征稳健缩放、物理安全裁决、跨场馆确定性微批分片归约、代次锁定精排打分更新、SQLite WAL 持久化检查点与五态等价残差审计。

## 本机纯 Python 快速验证

无需安装第三方包，直接在本机运行全量单元测试与命令行验证：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

运行内置演示、性能基准与故障演练：

```bash
PYTHONPATH=src python3 -m arena_turf_opt demo
PYTHONPATH=src python3 -m arena_turf_opt bench --paddocks 600 --batch-size 16
PYTHONPATH=src python3 -m arena_turf_opt fault-replay
```

启动本机 HTTP 服务：

```bash
PYTHONPATH=src python3 -m arena_turf_opt serve --host 127.0.0.1 --port 18560 --db /tmp/arena_turf_opt.sqlite
```

## 模块架构与核心能力

代码全部位于 `src/arena_turf_opt/` 下，由七个职责独立的子包按有向无环图组织，跨子包仅通过公开契约（`contracts.py`）与服务门面（`service.py`）交互：

- `paddock_feed`：马术赛场气候温湿与海砂毛毡拌合候选批次接入、赛前半开养护时间窗边界裁剪、空位/填充槽位掩码屏蔽与按规范键切分微批。
- `sand_rescale`：版本化海砂粒径级配、毛毡纤维掺比、基层含水率、冲击回弹模量等特征缩放；隔离缺失哨兵值，对 `1e120` / `1e-120` 等极端量纲执行指数安全映射，并对零方差列提供稳健退化保护。
- `hoof_arbiter`：识别积水板结区与落锤仪尖峰异常分片并实施降权或隔离，同时在满足排水与物理安全包络前提下保留国际五星障碍赛（`CSI5_STAR`）高回弹长尾赛场工况。
- `felt_reducer`：跨赛场分片确定性归约，采用规范键排序、定点整数缩放（`10^15`）精确累加与锚点平移二阶矩归约，保证单条流式、微批、合批、乱序与多分片切分五种执行形态完全一致，抵御 `1e9 + delta` 大偏移相消误差。
- `bounce_ranker`：规则代次锁定的垫层配方精排打分器，支持微批正则化排序梯度精确累积、切换规则代次时强制清零防串染、梯度范数裁剪步进以及确定性平分决胜排序。
- `equine_vault`：基于 SQLite WAL 的持久化检查点账本，提供规则代次版本表、批次幂等去重回执、乐观锁版本冲突检测，以及迟到场馆分片撤回后的检查点回滚重算。
- `footing_probe`：批前/批后候选配比排序一致性与评分残差对账、五态等价对拍验证器以及基于 `tracemalloc` 的线性吞吐与 P95 时延基准。

详细设计与契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口说明

服务使用标准库 `http.server.ThreadingHTTPServer` 监听，暴露以下路由：

- `GET /healthz`：健康检查与当前活跃规则代次、检查点版本状态。
- `GET /routes`：返回全部可用业务端点清单。
- `POST /arena/footing/rank`：提交多赛场气候与海砂毛毡配方批次，执行清洗、安全裁决、确定性归约、代次锁定精排与幂等落库，返回排序结果与残差摘要。
- `GET /arena/vault`：查询持久化检查点、当前权重向量、已入账批次与撤回分片状态。
- `POST /arena/shards/retract`：撤回指定迟到或复核不通过的场馆分片，并回滚重建一致权重检查点。
- `POST /arena/rules`：注册或激活新的配方排序规则代次（触发隔离校验与版本递增）。

## 可选容器化运行

如需在独立容器中启动服务（仅含单个 `app` 服务，映射宿主机 `18560` 端口至容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18560/healthz
```
