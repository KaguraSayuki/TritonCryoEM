"""Exercise CryoAgentBench completion and grading outcomes offline."""

import numpy as np
import pytest

from benchmarks.scripts import eval_agent_interface as bench


@pytest.mark.parametrize(
    "finish,has_call,expected",
    [("stop", False, "completed"), ("length", False, "length"),
     ("length", True, "length"), ("tool_calls", True, "max_turns")],
)
def test_stop_reason(monkeypatch, tmp_path, finish, has_call, expected):
    message = {"role": "assistant", "content": "partial text"}
    if has_call:
        args = '{"code":' if finish == "length" else "{}"
        message["tool_calls"] = [{"id": "1", "function": {"name": "run_python", "arguments": args}}]
    response = {"choices": [{"message": message, "finish_reason": finish}],
                "usage": {"cost": 0.01, "total_tokens": 42}}
    executed = []
    monkeypatch.setattr(bench, "chat_completion", lambda *args: response)
    monkeypatch.setattr(bench, "_execute_tool", lambda name, *args: executed.append(name) or "ok")

    run = bench.run_task("test", "prompt", with_kit=False, workdir=tmp_path,
                         base_url="", api_key="", model="fake", prices={}, max_turns=1)
    assert run["stop_reason"] == expected
    assert run["finish_reasons"] == [finish]
    assert run["budget_exceeded"] is False
    assert run["usage"]["total_tokens"] == 42
    assert run["usage"]["est_cost"] == 0.01
    assert executed == run["tool_trace"] == (["run_python"] if finish == "tool_calls" else [])


@pytest.mark.parametrize(
    "limits,expected",
    [({"remaining_cost_budget": 0.0}, "cost_cap_exceeded"),
     ({"max_task_tokens": 10}, "token_budget_exceeded")],
)
def test_local_budget_stop(monkeypatch, tmp_path, limits, expected):
    message = {"role": "assistant", "tool_calls": [
        {"id": "1", "function": {"name": "run_python", "arguments": "{}"}}
    ]}
    response = {"choices": [{"message": message, "finish_reason": "tool_calls"}],
                "usage": {"cost": 0.01, "total_tokens": 10}}
    monkeypatch.setattr(bench, "chat_completion", lambda *args: response)
    monkeypatch.setattr(bench, "_execute_tool", lambda *args: "ok")
    run = bench.run_task("test", "prompt", with_kit=False, workdir=tmp_path,
                         base_url="", api_key="", model="fake", prices={}, **limits)
    assert run["stop_reason"] == expected
    assert run["budget_exceeded"] is True
    assert run["turns"] == (0 if "remaining_cost_budget" in limits else 1)


@pytest.mark.parametrize(
    "case,status,cc",
    [("missing", "missing", None), ("corrupt", "invalid", None),
     ("shape", "invalid", None), ("nan", "invalid", None),
     ("opposite", "below_threshold", -1.0), ("match", "passed", 1.0)],
)
def test_t8_reconstruction_status(tmp_path, case, status, cc):
    truth = np.arange(16**3, dtype=float).reshape((16,) * 3)
    fixtures = {"t8_hidden_vol": truth,
                "t8_gt": {"target_cc_threshold": 0.90, "wiener_baseline_cc": 0.7}}
    path = tmp_path / "recon_t8.npy"
    if case == "corrupt":
        path.write_bytes(b"broken")
    elif case != "missing":
        arrays = {"shape": truth[0], "nan": np.full_like(truth, np.nan),
                  "opposite": -truth, "match": truth}
        np.save(path, arrays[case])

    # The file can already exist when a later response is truncated.
    run = {"parsed_answer": None, "stop_reason": "length"}
    result = bench.grade_task("T8_missing_cone_3d", run, fixtures, tmp_path)
    assert result["stop_reason"] == "length"
    assert result["reconstruction_status"] == status
    assert result["hidden_gt_cc"] == cc
    assert result["passed"] is (case == "match")
