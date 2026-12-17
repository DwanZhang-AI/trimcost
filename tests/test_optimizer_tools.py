"""Keep model-facing action arguments aligned with the composition and replay tools."""

import pytest
from jsonschema import Draft202012Validator

from agent_cost_layer.llm_agent import build_role_openai_tools


@pytest.mark.parametrize("role", ["optimizer", "optimizer_review"])
def test_optimizer_tool_action_shape(role):
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in build_role_openai_tools(role)}
    a = {"action_id": "03", "params": {"policy": "rolling", "ttl_seconds": 3600}}
    b = {"action_id": "10", "params": {"ttl": "1h"}}
    for name in ("opt_validate_composition", "opt_run_offline_replay", "opt_run_ablation_replay"):
        schema = Draft202012Validator(tools[name])

        def arguments(item):
            if name == "opt_run_ablation_replay":
                return {"action_a": item, "action_b": b}
            return {"ordered_actions": [item, b]}

        schema.validate(arguments(a))
        assert not schema.is_valid(arguments({"id": "03", "policy": "rolling"}))
        assert not schema.is_valid(arguments({"action_id": "03", "policy": "rolling"}))
        assert not schema.is_valid(arguments({"action_id": "unknown"}))
