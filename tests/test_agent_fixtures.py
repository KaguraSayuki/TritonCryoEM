"""Exercise the offline CryoAgentBench entry point without a model or API key."""
import json
from pathlib import Path
import subprocess
import sys


def test_offline_agent_controls():
    result = subprocess.run(
        [sys.executable, "-B", "benchmarks/scripts/eval_agent_interface.py", "--check-fixtures"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )
    controls = json.loads(result.stdout)
    negative, positive = controls["t2_gt"], controls["t3_gt"]
    assert negative["micelle_detected"] is False
    assert positive["micelle_detected"] is True
    assert negative["bad_ctf_rows"] == 1
    assert positive["power_35A_over_8A_ref"] > negative["power_35A_over_8A_ref"]
