# TrimCost 使用手册

## 独立 HTTP Proxy

安装项目后，服务端为一个可信上游和一组策略范围启动一个常驻进程。应用继续用原 SDK、模型名、密钥及请求参数。只需把已有 Base URL 配置改到该进程。若应用硬编码了地址且不读取外部配置，需要先使地址可配置。不要同时把代理的上游地址设为代理自己。

```bash
python -m pip install -e .
# 在代理机器启动。这里的 URL 指向原供应商，端口只绑定 127.0.0.1
cost-layer-proxy --upstream https://api.openai.com/v1 --port 8080 --reviewed-trial runs/paired-001
# 另一种上游需独立实例。未加载策略时用于直通检查
cost-layer-proxy --upstream https://api.anthropic.com --port 8081
```

| 应用 | 客户端 Base URL | 代理入口 |
|---|---|---|
| OpenAI 或兼容 SDK | `http://127.0.0.1:8080/v1` | POST /v1/responses、/v1/chat/completions |
| Anthropic SDK | `http://127.0.0.1:8081` | POST /v1/messages |
| 自定义上游路径 | 客户端使用标准 /v1 路径 | 在 --upstream 中指定上游的完整根路径 |

例如 OpenAI SDK 默认读取的客户端设置为 `OPENAI_BASE_URL=http://127.0.0.1:8080/v1`，Anthropic SDK 为 `ANTHROPIC_BASE_URL=http://127.0.0.1:8081`。每个端口只应交给对应的调用方。无需发送任务 ID、动作、认证以外的特殊头或业务元数据。跨机使用需由运营方提供受控的 TLS 入口。代理会把原始鉴权转发给启动时指定的上游，不跟随重定向，不提供远程管理接口。不要配置不可信的上游。

**策略由服务方装载。** 不带策略时完整直通。沙箱使用 `--reviewed-trial` 指定已通过复核且有胜出策略的运行目录。正式策略使用 `--release-bundle` 指定通过原发布校验的 JSON 包。两者互斥。用 `python -m agent_cost_layer.http_proxy` 也可启动。就绪行只给出地址、进程号和策略摘要。同一进程可重复指定已校验的发布包，按每份策略已有的触发条件匹配。进程不会从题号推断策略，也不会在线调用优化 Agent。无适用动作时请求直通，非法策略启动失败。

**支持的请求。** 三种入口接受未压缩的 JSON 请求（上限 64 MiB），保留查询参数、流式 SSE、工具调用、供应商用量、错误状态和重试头。当前不支持文件、异步任务查询或实时音频等其他端点。09、13 和 15 按协议和策略参数处理请求内可见的内容。03 路由键、12 只读目录和 23 输出约束使用针对 Responses 的已审核处理器。03 保留调用方原有缓存键，只按上游回执核算收益。18–21、授权丢弃历史、会话 TTL 和虚拟缓存写入都依赖额外能力，代理拒绝装载此类策略。不能用同一策略覆盖未经验证的其他业务。

### 上下文与缓存如何一起选

代理按先改内容、再确定路由键的顺序运行。优化 Agent 读原始请求的可触发计数和有依据的缓存压力估计。仅轨迹模式可在绑定真实上游后逐轮回放请求，检查输出与参考是否一致。有环境时从同一初态分别执行原工作流和候选，按业务验收项评分。仅有历史文件且没有执行器时，只做投影。不会把未观测的缓存命中、模型降价或质量标为实测。

| 动作 | 可执行内容 | 保留条件 |
|---|---|---|
| 09、12、13 | 调整稳定布局，精简明确的只读目录，压缩 JSON 或可复原的重复表示 | 不删除工具定义。依赖原文、审计或签名的请求保留内容 |
| 15 | 旧工具文本超过预算时保留首尾、命中查询的行和相邻行。对明确限定当前报告的结构化查询，旧报告可只留同名项和全部元数据 | 保护最新工具结果、调用关联和用户问题。默认旧工具预算 768 Token，单块超过 512 才尝试。没有匹配线索就保留，预算为软限制 |
| 03 | 在 Responses 上对最终可见前缀设置路由键，已有键保持原值 | 由供应商决定是否命中。没有 HTTP 接口控制的 TTL、淘汰与 KV 操作不计收益 |
| 22 | 经服务方批准，短、单轮、纯文本请求可改用同一上游的另一模型 | 要求来源模型、目标模型和同币种完整价卡，按回执返回的模型计费。业务方可在响应中看到真实模型 |
| 23 | 已明确要求导出 JSON 时约束输出，省略可选解释；经批准可降低显式输出上限 | 不扩大原上限。路由与限额跳过流式、工具调用、有状态、结构化或高风险请求 |

在给定轮数内优先比较内容方案及其附加 03 的组合。若先选加键方案，必须优先补同参数的内容对照。最后一轮不会新开缺少内容对照的加键组合。12、13、15、23 可在前提匹配时两两组合，再选择是否加键。每轮独立跑直连基线，已命中的输入按读价计。执行验收要求至少一次同请求触发全部动作。组合需要实际执行的内容单项对照。先检查各轮质量、延迟和收益，再比较候选 J，距最低值 1% 内优先动作更少的方案。每轮 reward 仍以该轮直连为分母。内容改写可能冲掉缓存，键也可能无收益。

**自适应轮数**只在即将补测 03 单项时判断是否可以早停。相同参数的内容单项和加键组合必须在同一批任务上都实际触发并过门槛，内容动作触发次数、计价口径、摊销额和质量计数相同，且两轮均无新增退步。如果加键后的候选 J 和成本都没有降低，缓存读取量和净抵扣也没有增加，就跳过独立单键。当存在其他内容假设时，由决策主 Agent 判断是否继续，优化 Agent 可选不同参数、另一组内容动作或已获批的模型路由。若没有其他假设，则在第二轮结束，记录 `no_incremental_cache_gain`。两轮各自的直连基线可能不同，因此不直接比较两轮 reward。缺少证据、口径不一致或有正向信号时保留原搜索与预算限制。首轮只有 03 可用、其他内容组合的正常搜索均保留。

早停只说明该内容方案上未观测到加键收益。未运行的 03 单项成本 `key_j` 和交互项 `interaction_j` 留空，不按零收益计。它们在另一批请求上仍可能有价值。

`optimization.json` 的 `ablations` 按同批任务记录对照。增量节省为 J(内容) − J(内容＋键)，交互节省为该值再减 J(组合的直连) − J(只加键)。单项缺失或未触发时不填相应指标。未折扣成本差加上净缓存抵扣差等于候选之间的账面成本差。上游负载和缓存状态可能变动，单次观测不证明因果。

**跨轮状态**只在带认证和显式 conversation 的 Responses 请求上启用。每个进程至多记 512 个指纹和键，闲置 900 秒失效。身份、组织、项目、模型、策略和会话分区。只在完整旧前缀保持一致时跳过重复构建缓存键，不存原文。普通请求无须增加任何字段。依赖服务端 conversation 或 previous_response_id 的请求不支持固定回合回放。

### 服务方配置与验收

`--http-controls controls.json` 在 `cost-layer-run` 上配置，可只传其中一项。以下是虚构价格示例，原模型价格来自批次 meta。没有批准的目标模型时不生成路由候选。环境适配器须支持真实独立代理，在开启路由时为两臂的 Usage 写入上游实际返回的 served_model。模型名和价格不能从客户端覆盖。

```json
{
  "route": {
    "match": {"source_model":"primary","target_model":"small","max_input_tokens":512},
    "pricing": {"currency":"USD","unit":"per_1M_tokens","rates":{"input":1,"cached_read":0.2,"cache_write":1.25,"output":4}}
  },
  "max_output_tokens": 256
}
```

`scripts/audit65.py` 对每题输出 `acceptance`。验证集冻结后，若全部动作未共同生效、产生新失败、冻结目标的降幅不足 5% 或 P95 超过直连的 1.15 倍，记录 rollback。实际验证结果保留，不以回退后假想数字重算。把该对象单独保存为 JSON，服务端启动代理时额外指定 `--quality-verdict verdict.json`。指定时只有策略摘要完全相同、结论 eligible 且没有否决原因的策略可执行，其他走 00。该文件只能否决，不能授权发布。未提供时按服务方加载的策略运行。单个否决文件只适用于单策略进程。

### 线上成本与质量

正式发布包默认启用线上对照。沙箱可显式加 `--online-config` 调试。独立评测保持冻结，不能中途切策略。以下示例适用于同一个可信上游的两个业务范围。每份发布包仍需通过原有发布校验。

```bash
cost-layer-proxy --upstream https://api.openai.com/v1 --port 8080 \
  --release-bundle release-a.json --release-bundle release-b.json \
  --online-config online.json --control-socket "$HOME/.cost-layer/operator.sock"
```

`online.json` 可用以下内容。状态目录用于保存触发回退的匿名分组、策略摘要、计数和原因。状态路径应由服务方管理，按上游隔离。未配置时重启会清空回退状态。

```json
{
  "min_samples": 5,
  "window_size": 200,
  "control_every": 10,
  "max_cost_ratio": 1.0,
  "max_p95_ratio": 1.15,
  "max_quality_drop": 0,
  "state_dir": "./run/rollback"
}
```

- 按策略、调用方凭证摘要、端点、请求模型、是否流式和是否提供任务标识分组。无匹配、重复匹配、无实际改写时直通。每组先积累 5 个可计价的成功直通请求，之后每 10 个分配单位保留 1 个直通对照。每次只发一次上游请求。该分流比较不同请求，结果会受业务分布影响。
- 以代理实际经过时间计算 P95，以每个请求的上游用量计算平均成本。默认用加权 Token，若在配置中提供 `prices`，其键为实际返回的模型名，值为与批次 meta 相同格式的同币种完整价卡。含模型路由时要覆盖源模型和目标模型。上游返回别名时也要有对应的价卡。没有价卡时，跨模型的加权 Token 不能代表真实金额。
- 原样转发 JSON 和 SSE，旁路读取未压缩的 JSON 主体或 SSE 事件行，解析上限 1 MiB。无完整计量时不会推成零费用。直通端证据不足时保持直通并显示 `waiting_for_priced_controls`，启用后若改写侧缺计量，触发 `missing_candidate_usage`。不主动改变 streaming 参数来索取回执。
- 超过平均成本、P95、错误、断流或质量阈值时，仅该分组后续请求直通。严重协议错误和关键业务失败直接回退。外部任务成功率需要两臂各自达到最小反馈数。无反馈时成功率为 `null`。回退不会重发已交付的请求。重新启用前需复核回退原因，改变策略或由服务方处置对应状态文件并重启。

运营端可选择创建受限 Unix 套接字，父目录须由当前用户独占，权限 0700。业务 HTTP 端口不开放管理接口。线上分流的响应中会带 `X-Cost-Request-Id`，仅供关联结果。默认按请求分组。对于同一作用域内的多请求任务，可信调用方可传唯一的 `X-Cost-Task-Id` 让符合条件的请求保持同组，任务结束后只反馈一次。两个头都不会转发到上游。未给任务标识时，反馈只代表请求结果。单进程保留最近 10,000 个待反馈标识及任务映射，最多监控 4,096 个分组，超限的新分组直通。

```bash
curl --unix-socket "$HOME/.cost-layer/operator.sock" http://localhost/status
curl --unix-socket "$HOME/.cost-layer/operator.sock" http://localhost/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"替换为响应头中的标识","success":false,"critical":true}'
```

反馈只允许任务终态。仍在进行的请求返回 409，可在响应完成后重试。重复、过期或未知标识返回 404。用量与时延始终是请求级统计，跨请求的任务成功由业务验收系统提供。

## 用 Multi-Agent 系统优化一批轨迹

主入口为 `cost-layer-run`。默认运行 `raw_batch`，使用原有 CostLayerOrchestrator 的派单、工作区、五组配对审核、三组隔离审核和返修流程。轨迹分析是第一步。整个批次共用一个对照基线，不拆分数据集。

按 [README](../README.md) 说明设置决策模型的网关、模型名及密钥。项目环境需要安装依赖并能加载 `o200k_base`。通过配置的 Responses 兼容模型进行角色决策。默认仅做离线投影。显式指定固定回合回放或业务环境后才可发起新的业务模型请求。

```bash
PYTHONPATH=src python -m agent_cost_layer.cli --traces raw.jsonl --run-dir runs/batch-001
```

安装项目后可用 `cost-layer-run --traces raw.jsonl --run-dir runs/batch-001`。每批使用独立目录。可选 `--meta`、`--config` 的格式见下文。带 `--mode deterministic` 关闭决策模型调用。环境插件仍可执行真实业务请求。用 `--resume` 从同模式检查点继续，预算和已用额度随检查点恢复。单独调用 `cost-layer-analyze` 只供诊断分析工具。

### 按可用证据选择优化模式

两种模式复用同一批任务、同一个调度器、动作目录、构建器及独立复核。业务环境通过受信任的本地插件提供。核心包不依赖评测题库。

| 输入 | 运行方式 | 成本分母 | 质量依据 | 通过后输出 |
|---|---|---|---|---|
| 轨迹，可附带元数据 | 默认 `trace_only` | 全批原始任务数 | 结构保真和已知探针，任务成败未知 | `test_only` |
| 轨迹及可选 `--trial-socket` | 仍为 `trace_only` | 全批原始任务数 | 固定历史请求的输出一致性，仅作代理 | `test_only` |
| 轨迹及 `--environment` | `environment` | 该侧实际成功任务数 | 环境验收断言、重大错误、逐对回退、P95 | `environment_validated` |

每轮独立计算两侧成本 J，reward = 1 − J候选 / J基线。失败、重试和工具调用的费用仍在分子内。未观测到任务结果时，reward_kind 为 estimated，quality_delta 保留 null。环境模式根据冻结的价卡返回 measured、host_tariff 或 host_operations，证据仅覆盖当前环境、任务和版本。若成功数为零，无法计算的 reward 保留 null 并拒绝该候选。默认 5% 最小收益、零新增退步、零重大错误和 1.15 倍 P95 上限。重大错误还不得多于基线。

所有通过路径均保留 deployable=false。用 `ActiveLayerPolicy.from_reviewed_trial(run_dir)` 读取所选轮次的已复核策略。没有达标方案就沿用基线，不自动部署。固定回合和环境插件互斥，两者都不能用通用断点恢复。纯轨迹若希望把有输入改动的方案提交后续验证，设置 `evaluation_target="paired"`。这项设置不授予任何执行权限。

### Cache 动作如何影响 reward

1. 先固定计价口径。普通环境使用项目价卡，缺价时标记为 `proxy`。输入、读、5 分钟写、1 小时写、输出的默认权重依次为 1、0.2、1.25、2、4。供应商回执给出的总输入包含读写时先扣掉读写，防止重复收费。未观测到写入时不能凭动作名称额外加一笔写入费。
2. 轨迹声明 `prefix_meter` 且环境明确实现 `prefix_tariff=True` 时，`reward_kind=host_tariff`。每次请求的 `Usage.prefix` 提供业务时间秒数 `seconds`、实际前缀摘要 `key`、UTF-8 长度 `bytes` 和实际执行的 `policy`。宿主在 `TaskResult.prefix_charge` 独立上报任务前缀费。校验器按会话类别和前缀重放并核对声明策略、计量与总额，缺失或冲突则拒绝该轮。按前缀长度计费禁止混入另一单位的工具费或摊销。上游用量另列在 `provider`，`measured_saving` 留空。
3. 会话策略在已有 5m 基线上搜索。03 决定直接付费或写入。10 为写入类别分配 5m 或 1h。距上次触达恰好达到 TTL 时过期。只有轨迹时按公开业务时钟投影，未观测任务成功率。未实现前缀计量的环境始终按其上游计量评分。
4. `cache_methods.py` 区分 Token 与会话前缀的适用条件、资源预估、动作执行、实测、质量风险与动作依赖。内容变换后重新计算命中。仅能传递缓存键的适配器会合并同一内容变换下等效的页策略，支持直接控制页策略的环境通过 `page_controls=True` 声明。仅有缓存键无法证明底层淘汰算法生效。
5. 每一侧的 `cache_credit` 等于同一批输入全部按普通价格计费的成本减去读写后的成本，可为负。两侧成本差等于 `uncached_saving + cache_credit_delta`。这个等式用于解释总额，不能再给 reward 加一次缓存折扣。环境每成功任务成本为（所有尝试成本 + 同单位摊销）÷ 成功任务数。无成功任务时不计算 reward。
6. 默认按序完成配对。宿主若保证不同任务状态相互隔离，可指定正整数 `parallel_pairs` 限制同时进行的任务对。同一对仍顺序运行，首臂随题号和轮次交替。

### 本机运行两种模式

以下例子在项目根目录执行。库存工具维护独立的库存状态，第二次请求由首次返回值实际触发的库存变更生成。调用方是确定性本地程序，用 o200k_base 计数，不请求外部模型。示例的缓存确实关闭，其他环境按实际配置。亚毫秒任务的时延容易波动，应查看每轮的延迟门槛。

```bash
export PYTHONPATH=src:.
python scripts/inventory_environment.py > inventory.jsonl
printf '%s\n' '{"evaluation_target":"paired","baseline_cache_disabled":true,"budget":{"max_trials":3,"max_experiment_spend":60}}' > inventory-settings.json
python -m agent_cost_layer.cli --mode deterministic --traces inventory.jsonl --config inventory-settings.json --run-dir runs/inventory-trace
python -m agent_cost_layer.cli --mode deterministic --traces inventory.jsonl --config inventory-settings.json --environment scripts.inventory_environment:Inventory --run-dir runs/inventory-env
```

### 接入自己的环境

```bash
cost-layer-run --traces sdk.jsonl --meta meta.json --config settings.json --environment company.cost_eval:make_host --environment-config host.json --run-dir runs/paired-env
```

只从命令行显式指定受信任的 Python 模块。导入工厂会在本机执行代码。工厂接收 host.json 的内容，省略时为一个空字典。配置与凭据由宿主保管，避免写入轨迹和 Agent 证据。Python 调用可直接向 `CostLayerOrchestrator(..., execution_mode="raw_batch", environment=host)` 传入对象。可运行实现见 `scripts/inventory_environment.py`。

1. 宿主提供稳定的字符串 `environment_id`、`snapshot_ref`、`judge_ref`，分别表示环境版本、起始快照和验收规则版本。若配置有 `start_state_ref`，它须与快照一致。环境按 task_id 查找原任务，轨迹只提供优化线索。无需将环境文件或参考答案提供给优化 Agent。
2. `host.reset(task_id=..., snapshot_ref=..., isolation_id=...)` 返回异步上下文管理器。每个任务每侧独立重置，退出时清理。返回的 session 提供 task_id 及初始状态摘要 state_digest。宿主负责隔离写操作、工具、缓存和其他副作用。程序会比较初始状态、首个原始请求、断言集合和模型标识，不能代替宿主的物理隔离。
3. `await session.run(request)` 完整执行应用、模型、工具、状态更新和业务判分。每次调用和重试都经过 `await request(body, session_class=...)`。返回 `TaskResult(checks={"验收项": True}, critical_errors=0, tool_cost=0)`。断言需为非空布尔映射，同任务各侧使用完全相同的断言名。工具费用使用相同的计价单位。连通性、重置和判分异常应抛出，不能伪装为任务失败。P95 从 run 开始到判分完成，排除 reset。
4. `await session.send(wire, controls=...)` 发送一次实际请求，返回业务响应与 `Usage(receipt_id, uncached_input_tokens, cached_read_tokens, cache_write_by_ttl, output_tokens)`。回执 ID 唯一，计数非负，普通输入不含缓存读写，写入按 5m 与 1h 拆分，未写入传空字典。单批仅支持同一模型及价卡。禁止静默重试、重用旧回执或以投影替代用量。
5. 基线执行已有动作，候选执行每轮校验过的构建。controls 中的 cache_disabled、cache_actions 和 session_cache 由宿主实现；无法执行时显式报错。即使配置虚拟前缀费率，环境模式仍会跑两侧。模拟费用单列在 cost.projection 中，不与任务成本重复求和。只有已支持构建且通过候选筛选的动作会被实测。
6. 质量评估依据冻结的验收项。独立复审从匿名布尔断言重新聚合成败，成本复核从回执重算。具体断言是否正确由宿主负责。实验阶段逐轮写入 `workspace/agents/decision_hub/records/trial-*.json`，整批选优保存在 `workspace/agents/decision_hub/work/optimization.json`，合格构建由同目录 recommendation.json 指向。正式 Benchmark 仍独立运行，不读取隐藏评分来选方案。

### 用固定回合回放驱动轨迹优化

```bash
cost-layer-run --traces sdk.jsonl --model "$BUSINESS_MODEL" --trial-socket "$BUSINESS_SOCKET" --config settings.json --run-dir runs/paired-001
```

单批数据来自 SDK 的 Responses 请求。每行提供 task_id、model、input 和 assistant_output.content 中的历史输出项数组。使用独立、已获授权的 Unix 套接字，接收 POST /，返回 Responses JSON 和实际 usage。该模式会发送业务内容，按每次调用消耗预算，无需提供历史账单或命中记录。它只支持自包含的非流式请求。要执行工具并观察新状态，使用上面的环境接口。

settings.json 可显式限制候选轮数与回放调用数。

```json
{"budget":{"max_trials":3,"max_experiment_spend":1000,"min_incremental_reward":0,"amortized_trial_cost":0},"gates":{"min_net_savings_ratio":0.05,"max_quality_regression":0,"max_p95_latency_ratio":1.15}}
```

每轮从尚未测试的有效组合里选一个，按组合重算缓存读写和变换后的输入，构建测试层，对同一批任务逐项跑两侧。压力模拟不通过、预估仍达门槛的输入改写只允许在隔离测试里探查。真实回放按新用量计费，自动缓存读价替代对应普通输入价。固定回合 J 为全批总成本除以原始任务数，候选可加同单位的摊销成本。reward 为 1 − J候选 / J基线。分母缺失时不通过。固定回合用一条轨迹的所有可见输出都匹配历史记录作为代理，任何基线匹配、候选不匹配的样本都计入回退。虚拟前缀只比较费用，质量和延迟留空。两种口径均只产生测试策略。

质量审核后，主 Agent 将逐轮成本、缓存读量、reward、未过门槛、回退样本序号和当前最优轮传回优化 Agent。没有新组合、预算不足、继续测试无增益或主 Agent 选择停止时，普通模式选择通过所有适用门槛的最高 reward 轮，独立代理模式按上文的候选 J 与复杂度规则选优。无合格候选则保留基线。工作区内 agents/decision_hub/work/optimization.json 保存轮次和停止原因，records/trial-*.json 保存每轮实验、审核、绑定和构建信息。后续外部任务评分不进入本轮选择。此模式禁用通用断点；评测脚本只在相同任务和配置下续用已复算的证据。

### 冻结本批优化目标

| budget.objective | 目标和分母 | 适用场景 |
|---|---|---|
| raw_tokens | 普通输入、缓存读、缓存写及输出各计一次，合计除以所有原始任务数。失败和重试保留 | Independent65 脚本默认。排除工具费用与 Multi-Agent 开销，HTTP 搜索跳过仅靠缓存折扣获益的 03 |
| business_cost | 按已有缓存读写和价卡计费，环境模式除以成功任务数 | 通用入口默认。明确使用的代理权重、货币或宿主单位 |
| total_cost | 给候选增加同单位的累计角色费用摊销，环境模式除以成功任务数 | 必填 agent_cost.reuse_batches，按相同累计支出重算所有候选 |

固定回合没有业务成功数，分母使用全批任务数，输出一致性单独判定。虚拟前缀计量只适用 business_cost。原始 Token 模式禁止摊销费用。线上配置的 `objective` 应与验收回执一致。总成本模式还要求可信任务标识和回执中的单任务摊销额，同一组内每个任务只收一次。缺少这些条件时直通。线上流量监控按请求统计，不能替代配对的任务终态验收。

### 计入 Multi-Agent 消耗

将 budget.objective 设为 total_cost，并指定预算中的 agent_cost。下面假定该策略将服务 100 个和当前样本量相同的未来批次。该数字是示例，设置为 1 表示全部计入本批。

```json
{"budget":{"objective":"total_cost","max_trials":3,"agent_cost":{"reuse_batches":100}}}
```

```text
A = 所有角色及审核者已结算的输入、缓存读取和输出费用之和 / reuse_batches
J = (本轮候选业务成本 + amortized_trial_cost + A) / 分母
reward = 1 - J / 本轮直连 J
```

- 固定回合和纯投影的分母为总任务数，环境执行为成功任务数。纯投影没有实际业务试验费用。加权模式下 Agent 普通输入、缓存读、输出分别按 1、0.2、4 计。若业务用货币，须在 `agent_cost.pricing` 提供同币种的 Agent 价卡，格式沿用 meta.pricing。虚拟前缀和宿主操作次数不直接与 Token 相加。
- 每轮完成决策复核后，用同一份截至当轮的累计 Agent 成本重算全部候选。已经计入历史角色、复审和重试的用量只摊一次。存在未结算回执时保留基线。质量、延迟、同请求动作命中和最低收益仍独立检查。
- `reward` 用于最终决策，`business_reward` 保存原业务口径。`agent_cost` 给出累计用量、已知费用和本批摊销，`net_J` 是加入摊销后的目标值。每轮原始业务回执和 `metrics.reward` 保持不变，`rounds[].objective.candidates` 按轮次记录当时的净收益。搜索业务双臂和部署费用不会自动计入 Agent Token。额外固定成本可使用已有 `amortized_trial_cost`，不要重复计入同一笔角色费用。

### 评测时导入公开题包

```bash
cost-layer-run --public-pack train65.zip --question Q001 --run-dir runs/q001 --mode deterministic
```

每个盲号运行一次，24 条公开轨迹组成一批。四种公开包使用同一套调度、优化、构建和审核流程。去掉 `--mode deterministic` 后使用配置的决策模型。公开包模式下 `--config` 只接收 gates 和 budget。输入从压缩包内的公开合约及 train 路径读取，不需要出题端索引、标签、参考实现或隐藏环境。导入忽略缓存事件、扣费回执及历史用量。模型响应只保留输出，API 密钥与请求头不进入工作区。

公开包会启用 `evaluation_target="paired"`。仅有输入变化、没有已知探针丢失且所有审核通过的测试策略可以带着 `needs_task_run` 交给外部环境。原始输入保持不变的候选标为 `input_preserved`。两者均未验证业务质量。宿主可读取已审核的测试策略。

```python
from pathlib import Path
from agent_cost_layer.proxy import ActiveLayerPolicy

policy = ActiveLayerPolicy.from_reviewed_trial(Path("runs/q001"))
```

公开题包的固定回合评测仅在 `outcome == "batch_reviewed"` 且 `choice == "test_only"` 时加载。加载器核对决策、审核报告、构建摘要、成本与质量记录。它限于可信工作区，不提供签名认证或发布授权。正式评分需在外部重置业务环境、固定相同业务模型和预算，对直通及冻结候选逐任务配对执行。未判定的质量和实际节省均为 null。

### 没有静态报价时怎样试验

主 Agent 读取轨迹信号和执行器公布的 `trial_handlers`。优化 Agent 优先搜索已有的可计价组合。若没有合格的静态方案，可以在原试验预算内选择一项或多项可执行的动作。合并顺序为宿主操作、请求内容、缓存键。先比较联合方案及单项，不穷举任意子集。若主指标是宿主操作数，直接试验能改变实际操作的方案。虚拟前缀计费独立搜索，环境可验证低于阈值但预计有正收益的方案。

| 动作 | 限定条件与操作 | 可核对的证据 |
|---|---|---|
| 03 | 缺时钟时可实测路由键，不推断 TTL 命中 | 实际缓存键和回执中的读写量 |
| 12 | 把已识别的只读报告工具目录缩为工具名列表 | 请求变化，保留工具路由与宿主调用 |
| 15 | 任务允许省略历史且查询只引用当前报告时去掉旧报告 | 请求变化，需单独授权 `history_optional` |
| 23 | 收紧指定的 JSON 导出或标准回执格式，保留必填内容 | 输出、解析、重试和质量 |
| 18 | 在同一任务、授权范围和快照下复用读取，或合并相同版本的在途请求 | 缓存复用、实际启动次数 |
| 19 | 入口已提供授权范围内的唯一字段时省去选字段的模型调用 | 核对首步摘要、宿主选择和调用回执 |
| 20 | 两个键在调用前已知且相互独立，执行有序批量读取 | 真实读取往返及返回顺序 |
| 21 | 允许完成通知且不要求进度时等待完成 | 通知触发和真实轮询次数 |

仅有回放客户端时可试验请求变换。18–21 要求宿主 session 实现 `configure_actions`，按本轮动作顺序启用任务内的 `HostActions`。每个运行实例只服务一个任务的一侧。共享结果、重复读取和授权状态不跨任务传递。仅更换 Base URL 时代理没有宿主权限。混合模式由可信环境额外声明 host_handlers 和 trial_handlers，只有前者与原始事件线索匹配的宿主动作可参与 HTTP 组合。先按顺序绑定宿主动作，剩余子策略进入独立代理。只有宿主动作时代理直通。组合须在同一任务上证明全部宿主效果，并在同一个请求上按序触发所有代理动作。19 的首请求摘要必须和配对直连匹配。不得把子策略单独当作已验收的完整策略。

宿主的 `operation_unit` 指定主目标时，`TaskResult.operation_events` 记录实际操作，`operation_count` 是独立计量值，`effects` 按动作记录触发次数。两套计数需相符。上游 Token 另计在 `provider` 中。Independent65 按冻结目标核算回执，业务操作数独立报告。宿主记录的虚拟前缀费基于送入代理之前的请求，不可用于计算代理收益。

静态候选报价未知时留空。任务级防护条件可能让部分请求直通。审查时分别核对可能受影响的任务、实改请求、宿主触发和计量事件。独立代理模式逐请求核对有序动作回执，宿主模式单列操作数与效果。固定回放按逐请求匹配重新计算任务一致性。质量通过、计价达标和延迟达标分别判定。试验未达标仍可进入反馈记录。每轮保留实际调用、复核与消耗，重试沿用剩余预算。

### 在原数据主机上比较 Independent65 的两种模式

在新目录内执行。使用 Python 3.12 和已安装的项目，设置绝对路径 PROJECT、LIB、原有 BUSINESS_SOCKET 及 README 中列出的决策模型环境变量。LIB 指向包含 independent65 的 legacy-pairs-v1。环境模式和外部评测都依赖同级的原业务程序及其只读业务库。三个步骤都会调用付费模型。

```bash
umask 077
mkdir trace env assessment
export BENCHMARK65="$LIB"
export OPTIMIZATION_OBJECTIVE=raw_tokens
# 如需测试宿主协作，在环境搜索与外部评测中使用完全相同的授权列表。仅 HTTP 时省略。
export BENCHMARK_HOST_ACTIONS=18,19,20,21
(cd trace && OPTIMIZATION_MODE=trace_only python "$PROJECT/scripts/optimize65.py" "$LIB/independent65/train65.zip" all)
(cd env && OPTIMIZATION_MODE=environment python "$PROJECT/scripts/optimize65.py" "$LIB/independent65/train65.zip" all)
cd assessment
python "$PROJECT/scripts/paired65.py" "$LIB" 30 all
python "$PROJECT/scripts/audit65.py" "$LIB" trace > trace.json
python "$PROJECT/scripts/audit65.py" "$LIB" env > env.json
```

两组每题都输入同一批 24 条公开轨迹，使用同一动作目录，最多三轮。第一组开启固定历史请求重放，输出和原记录一致只能说明重放一致。按费用评测时可试验缓存键。仅轨迹模式不启用宿主动作。第二组的 PublicHost 按题号和任务编号绑定六类原始业务程序，在第一次调用前核对轨迹保留的请求字段。每轮每个任务两臂以独立状态和目录运行，新输出决定后续步骤。真实任务成功来自原业务断言。题库未单独标注重大错误类别。单独的会话前缀计价不计入环境组的加权 token reward。业务进程与角色工作区分开，不能把任务状态、判题器或答案当作 Agent 输入。

每题两组都锁定决策后，按题评测另外 30 个原始场景。基线直接请求业务上游，所有候选（包括直通）都把模型请求通过 HTTP 发到独立进程。该进程以原业务 socket 作为唯一上游。评测专用路径校验进程号、策略和请求摘要，普通客户端没有此头。基线共用，策略的有序动作、触发条件和能力相同则共用一次候选观测，不同候选交替顺序。保留基线也再跑一次直通作为 A/A 波动对照。比较采用效果时单列 A/A；比较实际拼接的策略组合时，对保留原策略的题使用同一份基线。业务端使用完整原工作流。宿主只执行已冻结的授权动作，代理只执行请求部分。上游缓存无法强制隔离，非流式调用没有首 token 时延。对照评测不参与优化。

总成本实验同时设置 OPTIMIZATION_OBJECTIVE=total_cost 和 AGENT_REUSE_BATCHES 为正整数。评测将优化时每批摊销按任务数从 24 条换算到 30 条。选优、早停、反馈与验收使用同一目标。raw_status 区分未送验、未触发、用量缺失、减少、持平和增加。selected_raw_saving 仅对送验候选报告，effective_raw_saving 按验收通过的题采用候选，其他用直连，按全批总量计算。原始 A/A 观测仅用于估计波动。

参考策略只在评测完成后进入诊断脚本。用 python scripts/coverage65.py env.json 参考统计.csv 比对，CSV 列为「题号」「建题直连原始Token」「建题参考原始Token」。覆盖率的分母是参考策略能降低原始 Token 的题，分子要求系统候选实际触发、通过验收并降低原始 Token。其他题上的节省单列。

同一目录可续跑，已封存题和通过绑定校验的已完成评测臂会跳过。优化中断后复用同一输入、配置与环境身份下可核验的已付费回执和有效决定，保留已用预算。不得用新价格、业务实现或不同的策略替换既有结果。审计验证每轮反馈、上一轮排除、选中策略、角色和业务回执。role_tokens 统计至当轮决策复核完成的新增角色用量，包括返修；首轮包含分析和规则冻结。没有进入试验的题只计入全量角色用量。模型返回的缓存读取是输入子集。选择业务加权目标且没有配置价卡时使用普通输入 1、缓存读 0.2、输出 4 的代理单位，虚拟前缀收费单列。全部原始日志只在数据主机内查阅。

### 一批数据怎样流转

1. 导入程序对 SDK 记录或分块轨迹分词，重建调用顺序，计算逐任务的输入、缓存分页和输入变更。轨迹分析 Agent 调用分析工具，产出机会和证据，Trace Reviewer 复算。原文需留在数据侧时，可以传 `--projection features.json.gz`，其内容为项目 `projections.project` 在可信数据机上从分块 raw 生成的压缩 JSON。校验摘要用于发现损坏，不验证来源。
2. 决策主 Agent 派质量 Agent 冻结验收规则，再派优化 Agent 选择一组有序动作。普通输入按 00、13（JSON 去空白）、15（压缩历史工具文本）及 13+15 比较。可选 09 调整请求布局，按顺序与 13、15 组合。每组在变换内容后重算前缀，比较保留原有缓存的直通路径及可用的 03/10 缓存组合。marginal 从完整组合中移除单项或缓存整体后重算，不能把这些值相加。对无法定价的动作，先核对可用执行器。无可执行方案且缺少必要条件时返回 blocked_missing_inputs，并将宿主动作及前置条件写入 deferred.json。
3. 优化 Agent 从通过平台、预算和收益条件的候选中选择，也可保留基线。共享及隔离审核通过后，Builder 打包本地测试策略，检查 SDK 协议与能力缺失时的回退。实验工具按相同任务配对，成本工具复算。未知平台能力保留为试验假设，明确不支持的动作排除。
4. 质量 Agent 检查逐任务输入完整性并做隔离盲审。默认要求保留原输入，质量返修时重新选型或保留基线。显式配对模式允许改变输入的候选进入外部测试。成功结束时由 Decision Reviewer 复核，状态为 `batch_reviewed`。它只允许建议实测或保留基线，不生成可发布的策略。

### 查看一次运行

以下路径相对于 `--run-dir`。没有正收益或证据不足而提前终止时，以命令行返回的状态和停止原因补充判断。

| 路径 | 内容 |
|---|---|
| `workspace/agents/decision_hub/work/recommendation.json` | 最终动作、参数、对照成本、质量证据、返修和角色用量 |
| `workspace/agents/decision_hub/records/build-*.json` | 每轮候选、对照组、逐组合估算和验收结论 |
| `workspace/agents/trace_analyst/work/opportunities.json` | 工作负载、候选线索、覆盖和信息缺口 |
| `workspace/agents/optimizer/work/replay_comparison.json` | 最后一轮的选择、分项比较和过滤结果 |
| `workspace/agents/optimizer/work/excluded.json` | 有参考成本却没有合格组合时，保存各组合的成本、缓存压力测试与准入结果 |
| `workspace/experiments/current/pairs.jsonl` | 当前轮各任务的投影输入对照 |
| `workspace/agents/quality/work/quality_report.json` | 输入保持、变化和未知质量的分母 |
| `events.jsonl`、`decisions/`、`summary.json` | 调度事件、真实角色调用回执、系统开销 |

`budget.max_model_calls`、`budget.max_model_tokens`、`budget.work_timeout_seconds` 和 `budget.max_rework_cycles_per_candidate` 可限制优化运行。角色 token 计入系统自身用量。不同模型和计价单位不得直接相减。实际业务节省、任务质量和每成功任务成本需要有环境的配对实测。

### 输入

`--traces` 接受 UTF-8 JSONL 或 JSONL.GZ，一批只使用一种格式。

* SDK 请求每行一条。必填 `task_id` 及可重建的模型输入，如 `messages` 或 `input`。建议提供批内唯一 `request_id`，相同 ID 的相同请求只计一次，内容冲突则拒绝导入。未提供 ID 时按行计数。协议可用 `endpoint` 指明，支持 Chat Completions、Responses、Anthropic Messages。用 `response_text` 或 `assistant_output` 对象提供可见回复。
* 完整对话每个任务一行，指定 `request_source="logical_reconstruction"`，按每个 assistant 消息重建一次调用。包含历史 assistant 消息的单次请求可明确指定 `request_source="sdk_envelope"`。
* 分块轨迹每个 `trace_id` 一行。提供字符串数组 `blocks` 和按调用顺序排列的 `calls`。每个调用包含块索引数组 `refs`、静态前缀块数 `static_blocks`、隔离域 `lane`，可附带秒级起止时间 `t`、`t_end` 及字符串数组 `output_segments`。若有不透明内容，`opaque` 必须逐块对应，普通块用 null，不透明块用稳定标识。分块轨迹只在任务内同一 lane 复用，按任务逐条读取。

最小 SDK 示例

```jsonl
{"task_id":"task1","request_id":"r1","model":"m","messages":[{"role":"user","content":"统计本月订单"}],"response_text":"共 12 笔","timestamp":100,"duration_ms":320}
{"task_id":"task1","request_id":"r2","model":"m","messages":[{"role":"user","content":"统计本月订单"},{"role":"assistant","content":"共 12 笔"},{"role":"user","content":"按周拆分"}],"timestamp":103,"duration_ms":450}
```

输入应事先脱敏。报告保留任务 ID 和 `slice` 用于追溯，不导出对话、工具结果或鉴权头。计量忽略历史 usage、缓存命中与账单。SDK 默认按任务隔离，同时检查租户、模型、部署、协议、端点和缓存键。只有明确设置相同的 `isolation_domain` 才能跨任务复用。SDK 的 `timestamp` 和 `end_timestamp` 使用秒，结束时间也可用 `duration_ms` 或 `latency_ms` 推算。任一调用缺少可靠起止时间时跳过整批 TTL 比较。

### 可选配置

`--meta meta.json` 可为全批声明统一假设，价格仅作示例。也可用 `scope.request_ref` 匹配请求或 `scope.deployment_ref` 匹配部署。局部覆盖、费率冲突、缺写价或另收存储费时不推算整批金额。

```json
[{
  "scope": {"batch": true},
  "deployment": {"capabilities": {"prefix_cache_control": "supported", "explicit_cache_ttl": "supported"}},
  "pricing": {"currency": "CNY", "unit": "per_1M_tokens",
              "rates": {"input": 1, "output": 4, "cached_read": 0.2, "cache_write_by_ttl": {"5m": 1.25, "1h": 2}}}
}]
```

`--config config.json` 可明确给出当前策略。例如当前使用最近一次已完成请求的前缀，空闲 300 秒后过期。

```json
{"baseline_actions":[{"action_id":"03","params":{"policy":"most_recent_completed","page_size":128,"ttl_seconds":300}}]}
```

### 已有缓存的成本与试验门槛

在 `raw_batch` 中，未提供策略或声明直通 00 时，供应商仍可能自动读取旧前缀。能确认基线关闭缓存时才设置 `{"baseline_cache_disabled":true}`。已声明 03 或 03 + 10 时按其读写、时钟和 TTL 重放。无法重建现有配置时停止比较。无统一价格时，普通输入、缓存读、5 分钟写、1 小时写、可见输出假设权重依次为 1、0.2、1.25、2、4。自动缓存的首次写入按普通输入计价。

每侧成本 C = 普通输入 × 输入价 + 读取 × 读价 + 各 TTL 写入 × 对应写价之和 + 输出 × 输出价。每个输入 token 只计一次。缓存收益等于该侧全冷成本减 C，写入附加费用可能使其为负。组合净节省 = 全冷改写节省 − 原缓存收益 + 新缓存收益。两侧使用同一批样本和价卡。缓存命中、用量和账单不进入轨迹分析。

仅做离线投影且策略未知时，每项适用的比较均须有正收益且达到 `gates.min_net_savings_ratio`（默认 5%）。通过后按第一项成本择优。以下三项单独比较。

1. 从空缓存开始。自动模式在隔离域内按最近完成请求、5 分钟空闲窗口模拟。缺失时钟的任务不推断时间命中。
2. 旧前缀已热时切换。将旧请求所有完整的 128 token 页视为已热。改写后仅计入从第一个 token 开始连续完全相同的整页。新显式策略按自建缓存计写价和后续读取，不继承旧缓存。
3. 两侧都预热。自动模式按各自完整页独立计价，检验重新建立缓存后是否仍省钱。

以上使用 o200k_base 估算，真实分词、分页、淘汰和预热状态仍需实测。旧策略未知时 `delta_vs_current` 为 null。前缀按请求比较，SDK 和分块投影导出数值，不导出内容。使用新投影格式 `raw-features-v2`。显式虚拟前缀计价按 5 分钟现有策略计读写费，不套用自动缓存的预热门槛。

优化 Agent、独立审核、成本工具、决策 Agent 和试验策略加载器共用成本门槛。只有轨迹时业务结果留待选型后验证。接入对应环境后，每轮都用任务结果计算收益。发布仍需独立授权。

### 业务时钟和会话缓存

SDK 批次可按部署能力显式启用 `allow_layout` 和 `allow_table_projection`。前者把首行问题后的结构化列表前置，后者仅在 HTML 表格能由相邻 records 逐字重建时去掉该副本。包含额外提示、标记或数据的 HTML 保留。所有改变输入的策略都需要实际业务测试。

当宿主按精确前缀按前缀长度计费时，可在 `--config` 中指定以下专用计量范围。五分钟为固定基线。普通 token 费率与此模式分开核算。

```json
{
  "evaluation_target": "paired",
  "prefix_meter": {
    "prefix": "before_last_input",
    "options": ["5m", "1h", "direct"],
    "rates": {"direct": 100, "read": 10, "5m": 125, "1h": 200},
    "clock": "business_time_s from the session dispatcher"
  }
}
```

每次 SDK 请求提供在线可见的 `session_class` 和业务到达秒数 `business_time_s`。前缀取 Responses input 最后一条之前的紧凑 JSON，或在 `system_text` 模式取首条 system 文本。任务间、隔离域间不共享。按精确前缀计算读写，读取刷新有效期，到期瞬间按未命中处理。逐类计算允许选项，再将分类策略与整批统一策略比较。未知类别沿用原策略。只开放支持的选项，禁用 1 小时或直通时从 options 去掉相应项。

公开包按会话类型模拟时钟。20 分钟周期按 1,200 秒，交互类按 120 秒，未定义间隔的多次调用不估算 TTL。对声明未缓存费率但没有明确写入权限的虚拟合约，直通可用性为试验假设。仅允许保留期选择的合约排除直通。虚拟策略通过 `apply_ordered_actions` 的返回值 `metadata["session_cache"]` 交给宿主执行，取值为 direct、5m 或 1h。标准 HTTP 转发不会将这项指令或会话类别当作供应商 API 字段。宿主还需执行对应动作，虚拟单位不能兑换成账单节省。

### 仅调用分析工具时的报告

每批使用新目录。`report.md` 提供摘要与下一步检查，`report.json` 提供统计、候选动作和证据缺口，`tasks.jsonl` 逐任务列出计量明细。按 128 token 整页复用，写入在请求完成后可见。5 种前缀策略分别按 5 分钟和 1 小时空闲过期回放，保持原有输出不变。每个场景都满足普通输入 + 读取 + 写入 = 重建输入。用基线成本减去候选成本计算差额。不同动作的收益不能相加。

分析只覆盖可见 token 成本。未观测到的推理、媒体、工具、基础设施和优化系统自身费用不计入。实际节省、质量变化和每成功任务成本均保留未知。回放结果不可发布。服务入口只接收明确标为可部署、具备端到端证据标记、内嵌运行策略且摘要匹配的发布包。标记和摘要检查不提供签名认证。

## 系统模块

1. **Main Architecture v2**: Star-Hub + Paired Reviewers + Tier-2 Isolated Sandboxes + Hard Prerequisites + Fingerprint Invalidation + 4-Class Error Separation + 3-Level Circuit Breakers + Online Shadow/Canary/Guardrail Auto-Rollback/Backflow
2. **Agent Cost Law (`cost.py`)**: Full 4-layer cost accounting (`J = [Σ a_i C_i + C_shared + C_amort] / Σ a_i S_i`), mutually exclusive token normalization (`U, H, W_τ, O`), cache storage integration (`token·hours`), self-hosted GPU card-hours + speculative decoding GPU-sec/token, analytical profitability criteria, 2,000-resample paired bootstrap 95% CI, Newcombe paired bounds, coverage-adjusted lower bound, and invoice reconciliation
3. **Full Action Space `00`–`29` (`actions.py`)**: All 30 executable actions (zero no-op stubs), 68-method mapping table (`METHOD_TO_ACTIONS`), `M01–M06` conflict arbitration (`validate_action_composition`), `PrefixCacheEngine` (all 5 §14 policies + 128-token pages + idle TTL), `ExternalObjectStore`, `IncrementalCursorStore`, `IncrementalDagStore`, `PrefixAwareDeadlineQueue`, `NonPrefixKVBlendStore`
4. **7 Read-Only Trace Tools (`trace_tools.py`)**: `read_trace`, `find_reuse`, `profile_context`, `trace_execution`, `trace_timeline`, `summarize_cost_signals`, `match_actions` with exact `o200k_base` compact-JSON per-segment tokenization and `P01–P25` pattern detection
5. **6 Quality Evaluation Tools (`quality_tools.py`)**: `eval.lock_task_manifest`, `eval.register_rubric`, `eval.check_fidelity`, `eval.run_pair`, `eval.grade_outcome`, `eval.summarize_pairs` + CNY integer-fen statement counterfactual verifier + zero `m4` leakage detector + Tier-2 blind audit
6. **True Event-Driven Async Scheduler + Real LLM Tool-Calling Runtime (`orchestrator.py`, `prompts.py`, `model_gateway.py`, `llm_agent.py`)**: `asyncio.Event` wakeup loop (`work()`), non-blocking `peer_results` futures, true non-crashing `review_deferred` waiting & auto-resumption, `ready_mail` checkpoint resume, compiled read-only `/agents/<role>/INSTRUCTION.md`, OpenAI-compatible `ModelGatewayClient` with 429/5xx retries, HTTP 413 single-shot compaction, `ModelUsageTracker`, and flushed `ModelLogWriter`
7. **Deployable Build Artifacts & Triple-Protocol Live Proxy (`builder_artifacts.py`, `proxy.py`, `experiment.py`, `online.py`)**: SHA-256 checksummed build bundles, OpenAI `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic `/v1/messages` (JSON + SSE streaming + tool calls + cancellation + error propagation), Action `18×21` Singleflight waiter-level cancellation, Action `19` native tool-call synthesis, live isolated HTTP/SSE paired experiments (`execution_mode="live_http"`), non-blocking Shadow evaluation, and management API (`/_layer/*`)
8. **100-Task Business Benchmark Integration (`benchmark.py`, `cli.py`)**: Raw-only train loader, held-out val evaluator reproducing exact `business-agent-cost-v2.1` Q036 read/projection counts (`51 -> 30` reads, `21 -> 3 -> 0` `display_copy`), and direct cross-verification via official `score.py`.

## Module Overview

```text
src/agent_cost_layer/
├── actions.py            # All 30 executable actions (00–29), 68-method map, M01–M06 arbitration, stateful engines
├── agents.py             # Complete 13-role deterministic domain handlers + fault-injection knobs
├── batch_flow.py         # Offline combination selection, rework and non-deployable decision tools
├── projections.py        # Raw-derived measurements for SDK and block traces
├── batch.py              # Trace analysis tool
├── benchmark.py          # business-agent-cost-v2.1 loader, paired val evaluator & official score.py verifier
├── builder_artifacts.py  # Versioned deployable build bundler, SHA-256 verifier & runtime disk loader
├── cli.py                # CLI entrypoints: cost-layer-run, cost-layer-serve, cost-layer-verify, cost-layer-benchmark
├── contracts.py          # REQUIRED/DEPENDENCIES/PREREQUISITES, production_manifest, v2 Draft 2020-12 JSON schemas
├── cost.py               # 4-layer Agent Cost Law, GPU/spec-decode/storage, bootstrap CI, Newcombe, invoice recon
├── experiment.py         # Offline replay/ablation, cache A/A, in-memory & live HTTP/SSE paired runner E, triage probe
├── importer.py           # Raw-only importer & task deduplicator (Program J)
├── limits.py             # 3-level circuit breakers, Pareto oscillation detector, budgets & terminal outcomes
├── llm_agent.py          # Real multi-turn LLM function-calling Agent Driver exposing workflow/fs/domain tools
├── model_gateway.py      # Production OpenAI-compatible HTTP gateway, ordered async ModelLogWriter, usage tracker, retries
├── online.py             # Shadow/Canary/Full RolloutController, 4-dim sliding-window GuardrailMonitor & backflow
├── orchestrator.py       # Event-driven Star-Hub work() scheduler, checkpoints, 7-point finalize_release gate
├── permissions.py        # Role-scoped Workspace, ScopedWorkspace & Tier-2 IsolatedSandbox with SHA-256 transfer
├── prompts.py            # Role standards compiler generating read-only /agents/<role>/INSTRUCTION.md
├── proxy.py              # Async HTTP/SSE API Layer (/v1/chat/completions, /v1/responses, /v1/messages) + 18x21 coalescer
├── quality_tools.py      # 6 Quality Skill tools (eval.*), CNY counterfactual verifier & Tier-2 blind audit
├── recovery.py           # 4-class error taxonomy, matched CheckpointStore & resume continuation notes
├── reports.py            # Review report DAG cycle/tamper verifier & independent report anti-hiding check
├── runtime_checks.py     # AST implementation signature, anti-hiding runtime coverage & reuse_from validator
├── state.py              # Durable SQLite WAL state machine (allowed_peer, tool_waits, reply_dispatches, rework)
├── trace_tools.py        # All 7 read-only trace tools with exact o200k_base compact-JSON segment reconstruction
└── util.py               # Deterministic SHA-256 digests, atomic JSON/JSONL I/O & percentile
```
