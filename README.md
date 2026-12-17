# TrimCost

**Find a cheaper way to run an AI agent while checking that it still completes the task.**

TrimCost analyzes one batch of agent traces, proposes combinations of changes, and compares them with the current workflow. It records what ran, what changed, and why a candidate was selected or rejected. A standalone HTTP proxy can apply supported policies to OpenAI and Anthropic requests.

[中文使用手册](docs/guide.md) · [Local example](scripts/inventory_environment.py) · [Tests](tests/)

## Benchmark

**18.27% lower weighted token cost** · **29.48% fewer raw tokens**

On 65 benchmark tasks, environment search found policies that passed validation for 35 tasks. The estimate keeps the original workflow for the other 30. It covers business model usage only and excludes the cost of search and validation.

| Search method | Weighted cost saved | Raw tokens saved | Successful runs |
| --- | ---: | ---: | ---: |
| Original workflow | — | — | 1,948 / 1,950 |
| Traces only | 9.85% | 10.97% | 1,948 / 1,950 |
| Traces + environment | **18.27%** | **29.48%** | **1,949 / 1,950** |

<details>
<summary>How we calculated the savings</summary>

We searched each task separately for raw token savings. For both search methods, we [ran paired validation](scripts/paired65.py) in the task environment with 30 cases per task. The benchmark used the HTTP proxy and, for some actions, an application adapter. Identical policies shared validation results.

We [accepted a change](src/agent_cost_layer/http_quality.py) only when the actions ran together, raw token use fell by at least 5%, no previously successful case failed, and p95 latency stayed within 115% of baseline.

| Workflow after validation | Total input | Cached input (included) | Output | Raw tokens | Weighted cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original workflow | 756,535 | 366,336 | 14,504 | 771,039 | 521,482.2 |
| Traces only | 672,306 | 323,328 | 14,117 | 686,423 | 470,111.6 |
| Traces + environment | 531,496 | 192,896 | 12,263 | 543,759 | 426,231.2 |

The [benchmark tariff](scripts/audit65.py) counts uncached input at 1×, cached reads at 0.2× and output at 4×. These runs had no separate cache write charges. Raw tokens count all input and output once.

We compare totals across all 65 tasks. For environment search, `1 − 426,231.2 / 521,482.2 = 18.27%`. Actual bills depend on provider pricing and workload mix.

</details>

## How it works

TrimCost starts with **one batch of raw traces** and optional metadata. The decision hub coordinates four specialists. [Each role has its own reviewer](src/agent_cost_layer/state.py), including the hub.

![The trace analyst finds costly steps. The optimizer and builder prepare a policy for comparison with the baseline. Quality, cost and latency guide the decision to try again, recommend a policy or keep the baseline.](docs/search.svg)

**What drives the next round?** The quality agent fixes the task criteria before the first trial. In a live comparison, TrimCost checks which actions ran and compares task outcomes, p95 latency and cost under the same pricing rules. The hub can send the [reward, failed checks and best round so far](src/agent_cost_layer/optimization.py) back to the optimizer or stop and keep an earlier winner.

**Does a cache key help after trimming context?** A shorter prompt can lose cache hits. Before recommending both changes together, TrimCost [tests the same edit without the key](src/agent_cost_layer/http_search.py). If both HTTP trials pass with matching outcomes and the key adds no savings, cache reads or credits, the hub can skip a key-only trial.

### What the evidence supports

| Evidence available | What the result means |
| --- | --- |
| Raw traces | Projected token use and potential savings under explicit assumptions |
| Fixed-turn replay | New usage and agreement with the recorded response, with history held fixed |
| Resettable task environment | Paired runs from the same initial state, checked against task outcomes |

For mixed workloads, supply separate batches and explicit routing rules. A recommendation can be tested in the [HTTP proxy](#http-proxy). Production use requires a separately verified release bundle.

## Try it locally

Use Python 3.10 or newer. From the repository root, run the inventory example with a deterministic caller. It makes no paid model calls. The first tokenizer load may download the `o200k_base` vocabulary.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mkdir -p runs
python scripts/inventory_environment.py > runs/inventory.jsonl
cost-layer-analyze --traces runs/inventory.jsonl --out runs/report
```

Open `runs/report/report.md` for a summary. To test policies, run the same tasks in the local inventory environment. Each run needs a fresh output directory.

```bash
printf '%s\n' '{"evaluation_target":"paired","baseline_cache_disabled":true,"budget":{"max_trials":3,"max_experiment_spend":60}}' > runs/inventory.json
PYTHONPATH=. cost-layer-run --mode deterministic \
  --traces runs/inventory.jsonl --config runs/inventory.json \
  --environment scripts.inventory_environment:Inventory \
  --run-dir runs/inventory-env
```

Inspect `runs/inventory-env/summary.json` and the per-round checks in `runs/inventory-env/workspace/agents/decision_hub/work/optimization.json`. The example includes a legacy parser that depends on formatting. A smaller request can fail the task, and even a correct candidate can miss the latency limit. Keeping the baseline is a valid outcome. Token counts in this local example do not measure provider bills.

When the system recommends a candidate, it writes `workspace/agents/decision_hub/work/recommendation.json` under the run directory.

## Choose the cost objective

Set `budget.objective` in the run configuration. Use the same objective for search and validation.

| Objective | Accounting |
| --- | --- |
| `raw_tokens` | Count all input and output tokens once, including cached input. |
| `business_cost` | Apply the selected tariff, including existing cache credits. Measure cost per successful task when full task outcomes are available. |
| `total_cost` | Add the optimizer's amortized role cost. Set `budget.agent_cost.reuse_batches` and provide compatible prices. |

A shorter prompt can lose a cache discount. Check both token counts and cost against the same baseline.

## Model-backed runs

Configure the decision model before starting the default `raw_batch` mode. Use a trusted Responses-compatible gateway and inject credentials through your environment. Role calls and live business trials can incur charges.

| Variable | Meaning |
| --- | --- |
| `TRIMCOST_BASE_URL` | Trusted gateway base URL, without the final `/responses` path |
| `TRIMCOST_API_KEY` | Credential for decision-role calls |
| `TRIMCOST_MODEL` | Model or deployment ID sent in the request |
| `TRIMCOST_MODEL_VERSION` | Optional expected model ID in response receipts. Defaults to `TRIMCOST_MODEL`. |

Use separate model IDs when a gateway accepts a deployment alias and returns a versioned model ID. Set `TRIMCOST_TASK_MODEL` for the 65-task benchmark scripts or pass `--model` for HTTP replay. Live task trials need an evaluator or replay transport in addition to the decision model. See the [setup guide](docs/guide.md).

## HTTP proxy

Point your SDK's base URL to TrimCost. The proxy applies a change only when one policy matches and the request passes its checks. Otherwise it forwards the original request.

![The agent SDK sends a request to the HTTP proxy. It applies eligible actions or forwards the request unchanged to the configured model API.](docs/proxy.svg)

Start a local pass-through proxy and set your OpenAI client's base URL to `http://127.0.0.1:8080/v1`.

```bash
cost-layer-proxy --upstream https://api.openai.com/v1 --port 8080
```

Use `--reviewed-trial` for sandbox testing or `--release-bundle` for a verified production policy. The proxy forwards credentials to the configured upstream. Run a separate instance for each trusted upstream.

The proxy supports Responses, Chat Completions and Anthropic Messages. Host-side changes such as skipping a planning call require an application adapter.

## Verification

```bash
python -m pip install -e '.[test]'
python -m pytest -q
cost-layer-verify
```

The tests use local servers and include a public benchmark example for exact token-count checks. Set `AGENT_COST_BENCHMARK_ROOT` to a local business-agent-cost-v2.1 dataset for the optional external benchmark test. The full dataset, credentials, customer traces and run logs are excluded from this repository.
