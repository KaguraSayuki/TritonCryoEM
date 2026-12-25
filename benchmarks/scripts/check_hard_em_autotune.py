"""Stress cached hard E/M plans after changing the shared pose bank.

Run tune_hard_em.py at 192 1024 64 normally, with --guarded and with --unguarded.
Use a temporary cache for the deliberate accuracy failure.
"""

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch

import cryo_bench_harness as h
import triton_cryoem as tc


def nearby(r):
    # Replace every eight candidates with a tight cluster near the first one.
    a = torch.arange(8, dtype=torch.float64) * math.radians(0.001)
    z = torch.eye(3, dtype=a.dtype).repeat(8, 1, 1)
    z[:, 0, 0] = z[:, 1, 1] = torch.cos(a)
    z[:, 1, 0], z[:, 0, 1] = torch.sin(a), -torch.sin(a)
    return (r[::8].cpu().double()[:, None] @ z).reshape(-1, 3, 3).to(r).contiguous()


def run(device, cache):
    ds = h.build_closed_loop_dataset(192, device="cpu" if device == "mps" else device)
    vol, p, r, c = (ds[k].to(device) for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    del ds
    args = vol, p, r, c
    keep = tc.AutoHardEM(cache, cache_only=True)
    keep(*args)
    assert keep.last_report["source"] == "disk" and keep.last_report["plan"][0] == "public"
    tuned = tc.AutoHardEM(cache, cache_only=True, preserve_scores=False)
    tuned(*args)
    if tuned.last_report["source"] != "disk":
        raise RuntimeError("expected a calibrated --guarded plan")
    record = {
        "plan": tuned.last_report["plan"],
        "hardware": tuned.last_report["hardware"],
        "public_reduction": tuned.last_report["public_reduction"],
        "e_candidates": tuned.last_report["e_candidates"],
    }
    original = tuned(*args)
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = tuned(*args)
        # Replay twice to detect stale output or accumulating atomics.
        for _ in range(2):
            graph.replay()
            assert torch.equal(result[1], original[1])
            assert h.rel_l2_error_real(result[0], original[0]) < 1e-5
            assert h.rel_l2_error(result[2], original[2]) < 1e-5
            assert h.rel_l2_error_real(result[3], original[3]) < 1e-5
        record["graph_replays"] = 2
    held = vol, p, nearby(r), c
    scores = tc.triton_estep_pose_search(*held)
    ids = scores.argmin(1)
    repeat = tc.triton_estep_pose_search(*held)
    record["public_repeat_changed"] = int((repeat.argmin(1) != ids).sum().item())
    record["public_repeat_exact"] = torch.equal(repeat, scores)
    fast_opts = {"cache_only": True, "preserve_scores": False, "guard_scores": False}
    fast = tc.AutoHardEM(cache, **fast_opts)
    naive = fast(*held)
    assert fast.last_report["source"] == "disk"
    changed = int((naive[1] != ids).sum().item())
    automatic = tuned(*held)
    auto_changed = int((automatic[1] != ids).sum().item())
    record.update(
        fast_plan=fast.last_report["plan"],
        changed=changed,
        score_error=h.rel_l2_error_real(naive[0].cpu(), scores.cpu()),
        auto_changed=auto_changed,
        auto_error=h.rel_l2_error_real(automatic[0].cpu(), scores.cpu()),
    )
    assert auto_changed == 0 and record["auto_error"] < 1e-5, record
    if device == "cuda":
        # Change a captured input in-place. The graph must compute new flags.
        r.copy_(held[2])
        graph.replay()
        assert torch.equal(result[1], ids)
        record["graph_changed_bank"] = True
    fixed = keep(*held)
    record.update(
        preserve_plan=keep.last_report["plan"],
        identical=torch.equal(fixed[0], scores),
        preserve_changed=int((fixed[1] != ids).sum().item()),
    )
    assert record["preserve_changed"] == 0, record
    if record["public_reduction"] == "direct":
        assert record["identical"], record
    # This test intentionally retires the winner. Never overwrite the user's plan.
    with tempfile.TemporaryDirectory() as tmp:
        path = cache / (fast.last_report["key"] + ".json")
        shutil.copyfile(path, Path(tmp) / path.name)
        guarded = tc.AutoHardEM(tmp, **fast_opts)
        actual = guarded(*held, verify=True)
        assert torch.equal(actual[1], ids)
        expected = tc.triton_mstep_backproject(p, held[2][ids].contiguous(), c)
        assert h.rel_l2_error(actual[2].cpu(), expected[0].cpu()) < 1e-5
        assert h.rel_l2_error_real(actual[3].cpu(), expected[1].cpu()) < 1e-5
        assert h.rel_l2_error(automatic[2].cpu(), expected[0].cpu()) < 1e-5
        assert h.rel_l2_error_real(automatic[3].cpu(), expected[1].cpu()) < 1e-5
        record.update(
            guard=guarded.last_report["source"],
            guarded_changes=int((actual[1] != ids).sum().item()),
        )
        if changed:
            assert record["guard"] == "fallback"
            new = tc.AutoHardEM(tmp, **fast_opts)
            assert torch.equal(new(*held)[1], ids)
            assert new.last_report["plan"] == ("public", "public")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "xpu", "mps"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    report = run(opt.device, opt.cache_dir)
    print(report)
    opt.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
