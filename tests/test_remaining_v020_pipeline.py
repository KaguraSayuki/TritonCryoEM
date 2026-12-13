"""CPU-only regression checks; no torch import, WSL launch, or GPU subprocess."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/cryoem/run_remaining_v020_pipeline.py"
SPEC = importlib.util.spec_from_file_location("remaining_v020_pipeline", SCRIPT)
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class PipelineTests(unittest.TestCase):
    def test_parent_imports_are_stdlib(self):
        for node in ast.walk(ast.parse(SCRIPT.read_text(encoding="utf-8"))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            )
            for name in names:
                self.assertIn(name.split(".")[0], sys.stdlib_module_names)

    def _micro_worker(self, *, half=1, part_index=2, previous=None, previous_exists=True,
                      completed_half0=False):
        """Execute the actual worker branch without importing torch or launching GPU work."""
        source = (ROOT / "benchmarks/cryoem/run_empiar10028_closed_loop_v2.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        worker = next(n for n in main.body if isinstance(n, ast.If) and ast.unparse(n.test) == "args.worker_stage is not None")
        branch = next(n for n in worker.body if isinstance(n, ast.If) and "args.worker_half in" in ast.unparse(n.test))
        function = ast.parse("def dispatch():\n    pass\n").body[0]
        function.body = [branch, ast.parse("return R_curr, V_real_pair, stage_half_stats").body[0]]

        class Array:
            def to(self, *_): return self
            def cpu(self): return self
            def numpy(self): return "half1_real"

        class Marker:
            def __init__(self, name, present=True):
                self.name, self.present, self.deleted = name, present, False
            def exists(self): return self.present and not self.deleted
            def unlink(self, **_):
                if self.deleted: raise AssertionError("temporary deleted twice")
                self.deleted = True

        part, half0 = Marker("part", previous_exists), Marker("half0", half == 1 or completed_half0)
        loads, calls, saves = [], [], []
        part_state = {"stage": 2, "half": half, "part_size": 1024,
                      "next_particle": part_index * 1024, "inv_nu_cpu": Array(), "acc_state": {}}
        part_state.update(previous or {})

        def load(path, **kwargs):
            self.assertFalse(path.deleted, "fallthrough attempted to reload a deleted half0 result")
            loads.append(path.name)
            if path is part:
                return part_state
            return {"stage": 2, "r_u": "r0", "s_u": "s0", "vf_cpu": "v0", "vr_np": "half0_real",
                    "st_m": "stat0", "p_err": "err0"}

        def stage(*args, **kwargs):
            calls.append(kwargs)
            if not kwargs["finalize"]:
                return {"accumulated": True}
            return "r1", "s1", Array(), Array(), "stat1"

        namespace = dict(
            args=types.SimpleNamespace(worker_half=half, worker_part=part_index, part_size=1024), ws=2,
            streamers=[types.SimpleNamespace(N=2500, meta={"R_gt": "gt"}) for _ in (0, 1)],
            part_tmp_p=part, h0_tmp_p=half0, torch=types.SimpleNamespace(load=load), device="mock",
            V_ref_f=[None, "v"], R_curr=[None, None], S_curr=[None, None], CTF_curr=[None, None],
            d_nxt=192, r_al=62, r_rc=94, st_deg=1, cn_deg=4, sh_hw=2, sh_st=0.4, b_sz=160,
            run_local_cone_em_stage_half=stage, gauge_aligned_pose_errors_deg=lambda *args: "err1",
            atomic_torch_save=lambda value, path: saves.append((value, path)),
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        exec(compile(module, "<actual-worker-dispatch>", "exec"), namespace)
        with contextlib.redirect_stdout(io.StringIO()):
            result = namespace["dispatch"]()
        return result, loads, calls, saves, (part, half0)

    def test_final_micro_worker_does_not_fall_through_or_delete_retry_inputs(self):
        result, loads, calls, saves, markers = self._micro_worker()
        self.assertEqual(result, (["r0", "r1"], ["half0_real", "half1_real"], ["stat0", "stat1"]))
        self.assertEqual(loads, ["part", "half0"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["finalize"])
        self.assertEqual((calls[0]["p_start"], calls[0]["p_end"]), (2048, 2500))
        self.assertFalse(saves)
        self.assertTrue(all(marker.exists() for marker in markers))

    def test_saved_part_and_completed_half_retries_do_no_gpu_work(self):
        result, _, calls, saves, _ = self._micro_worker(part_index=1, previous={"next_particle": 2048})
        self.assertIsNone(result)
        self.assertFalse(calls or saves)
        result, _, calls, saves, _ = self._micro_worker(half=0, completed_half0=True)
        self.assertIsNone(result)
        self.assertFalse(calls or saves)

    def test_partial_checkpoint_identity_and_contiguity_are_enforced(self):
        for field, value in (("stage", 1), ("half", 0), ("part_size", 16000)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity"):
                self._micro_worker(previous={field: value})
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self._micro_worker(previous={"next_particle": 1800})
        with self.assertRaisesRegex(ValueError, "Missing preceding"):
            self._micro_worker(previous_exists=False)

    def test_intermediate_part_saves_retry_identity_atomically(self):
        result, _, calls, saves, _ = self._micro_worker(part_index=1)
        self.assertIsNone(result)
        self.assertFalse(calls[0]["finalize"])
        self.assertEqual(len(saves), 1)
        saved, _ = saves[0]
        self.assertEqual({key: saved[key] for key in ("stage", "half", "part_size", "next_particle")},
                         {"stage": 2, "half": 1, "part_size": 1024, "next_particle": 2048})

    def test_atomic_save_failure_preserves_prior_checkpoint(self):
        source = (ROOT / "benchmarks/cryoem/run_empiar10028_closed_loop_v2.py").read_text(encoding="utf-8")
        function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "atomic_torch_save")
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "part.pt"
            checkpoint.write_bytes(b"committed")

            def interrupted_save(value, path):
                path.write_bytes(b"incomplete")
                raise RuntimeError("interrupted save")

            fake_torch = types.SimpleNamespace(save=interrupted_save)
            namespace = {"torch": fake_torch, "pathlib": types.SimpleNamespace(Path=Path)}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "<actual-atomic-save>", "exec"), namespace)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                namespace["atomic_torch_save"]({}, checkpoint)
            self.assertEqual(checkpoint.read_bytes(), b"committed")
            fake_torch.save = lambda value, path: path.write_bytes(b"new complete")
            namespace["atomic_torch_save"]({}, checkpoint)
            self.assertEqual(checkpoint.read_bytes(), b"new complete")
            self.assertFalse(checkpoint.with_name("part.pt.new").exists())

    def test_committed_stage_retry_returns_before_gpu_loading(self):
        source = (ROOT / "benchmarks/cryoem/run_empiar10028_closed_loop_v2.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        worker = next(n for n in main.body if isinstance(n, ast.If) and ast.unparse(n.test) == "args.worker_stage is not None")
        start = next(i for i, node in enumerate(worker.body)
                     if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "state")
        function = ast.parse("def check_stage():\n    pass\n").body[0]
        function.body = worker.body[start:start + 3] + [ast.parse("return 'continue'").body[0]]
        namespace = {"ws": 2, "ckpt_p": "checkpoint", "torch": types.SimpleNamespace()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                     "<actual-stage-guard>", "exec"), namespace)
        for count, expected in ((2, "continue"), (3, None)):
            namespace["torch"].load = lambda *a, n=count, **k: {"closed_loop_stages": [{}] * n}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(namespace["check_stage"](), expected)
        for count in (0, 1, 4, 6):
            namespace["torch"].load = lambda *a, n=count, **k: {"closed_loop_stages": [{}] * n}
            with self.assertRaisesRegex(ValueError, "refusing to repeat or skip"):
                namespace["check_stage"]()

    def test_probe_repairs_report_at_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = directory / "report.json"
            checkpoint = directory / "state.pt"
            checkpoint.write_bytes(b"committed checkpoint bytes")
            preserved_part_a = {"best": {"chen2013_fsc_true_0143_A": 3.125}, "keep": [1, 2]}
            report.write_text(json.dumps({"part_a_resolution_ceiling_push": preserved_part_a}), encoding="utf-8")
            state = {"closed_loop_stages": [{"stage": n, "half_stats": [
                {"gpu_estep_sec": 1.0, "gpu_mstep_sec": 2.0, "io_sec": 3.0},
                {"gpu_estep_sec": 4.0, "gpu_mstep_sec": 5.0, "io_sec": 6.0},
            ]} for n in pipeline.STAGE_NAMES],
                     "init_pose_err": [], "init_timings": [], "cum_wall": 1.2345, "cum_gpu": 0.5}
            controller = {"first_stage": 3, "stages": [{"stage": pipeline.STAGE_NAMES[2], "end_to_end_wall_sec": 10.0}],
                          "total_end_to_end_wall_sec": 10.0}
            (directory / "closed_loop_runtime.json").write_text(json.dumps(controller))
            fake_torch = types.ModuleType("torch")
            fake_torch.load = lambda *a, **k: state
            output = io.StringIO()
            argv = ["probe", str(directory / "state.pt"), str(report), json.dumps(pipeline.STAGE_NAMES)]
            with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
                exec(pipeline.CHECKPOINT_PROBE, {})
            self.assertEqual(json.loads(output.getvalue()), {"n_done": 6})
            repaired = json.loads(report.read_text())
            self.assertEqual(repaired["part_a_resolution_ceiling_push"], preserved_part_a)
            self.assertEqual(len(repaired["part_b_closed_loop"]["stages"]), 6)
            self.assertEqual(repaired["part_b_closed_loop"]["resume_controller_timing"], controller)
            for stage in repaired["part_b_closed_loop"]["stages"]:
                self.assertEqual((stage["gpu_estep_sec"], stage["gpu_mstep_sec"], stage["io_sec"]), (5.0, 7.0, 9.0))
            self.assertFalse((directory / "report.json.new").exists())
            self.assertEqual(checkpoint.read_bytes(), b"committed checkpoint bytes")

    def _mock_pipeline(self, figure_returncode=0):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            data, pack = repo / "data", repo / "pack"
            pack.mkdir()
            (pack / "_closed_loop_state.pt").touch()
            stale = ("_part_h0_tmp.pt", "_part_h1_tmp.pt", "_half0_tmp.pt")
            for name in stale: (pack / name).touch()
            for sub, name in (("results_empiar10028_v020", "report_empiar10028_v020.json"),
                              ("empiar10786_gpcr", "report_gpcr_10786_v020.json")):
                (data / sub).mkdir(parents=True)
                (data / sub / name).write_text(json.dumps({"n_half0": 2500, "n_half1": 2200,
                                                         "part_a_resolution_ceiling_push": {"keep": 3.125}}))
            (repo / "triton_cryoem").mkdir()
            (repo / "figures/v020").mkdir(parents=True)
            version_files = ("triton_cryoem/kernels.py", "triton_cryoem_kernels.py")
            for file in version_files: (repo / file).write_bytes(b'__version__ = "0.1.2"\r\n# keep\r\n')
            events, done = [], [2]

            def render(target):
                stem = {"ribosome": "ribosome_10028_closed_loop",
                        "gpcr": "gpcr_10786_membrane"}[target]
                (repo / "figures/v020" / f"fig_v020_{stem}.png").touch()

            def run(command, **kwargs):
                command = list(map(str, command))
                events.append(("run", command, kwargs.get("env")))
                if "-c" in command:
                    return types.SimpleNamespace(stdout=json.dumps({"n_done": done[0]}), stderr="", returncode=0)
                if "--worker-stage" in command and command[-1] == "2" and command[command.index("--worker-half") + 1] == "1":
                    done[0] += 1
                if "--target" in command:
                    if figure_returncode:
                        raise subprocess.CalledProcessError(figure_returncode, command)
                    render(command[-1])
                if command[0] == "mock-pytest":
                    self.assertIn(b"0.2.0", (repo / version_files[0]).read_bytes())
                    self.assertIn(b"0.1.2", (repo / version_files[1]).read_bytes())
                return types.SimpleNamespace(returncode=0)

            with patch.object(pipeline.subprocess, "run", run), contextlib.redirect_stdout(io.StringIO()):
                if figure_returncode:
                    with self.assertRaises(subprocess.CalledProcessError):
                        pipeline.run_pipeline(repo=repo, data_root=data, pack=pack, python="mock-python", pytest="mock-pytest")
                    self.assertTrue(all(b"0.1.2" in (repo / p).read_bytes() for p in version_files))
                    self.assertFalse(any("update_readme_v020.py" in " ".join(e[1]) for e in events))
                else:
                    pipeline.run_pipeline(repo=repo, data_root=data, pack=pack, python="mock-python", pytest="mock-pytest")
                    self.assertEqual((repo / version_files[0]).read_bytes(), b'__version__ = "0.2.0"\r\n# keep\r\n')
            workers = [e[1] for e in events if "--worker-stage" in e[1]]
            actual = [(int(c[c.index("--worker-stage") + 1]), int(c[c.index("--worker-half") + 1]), int(c[-1])) for c in workers]
            self.assertEqual(actual, [(s, h, p) for s in range(2, 6) for h in (0, 1) for p in (0, 1, 2)])
            self.assertTrue(all(c[c.index("--part-size") + 1] == "1024" for c in workers))
            runtime = json.loads((data / "results_empiar10028_v020/closed_loop_runtime.json").read_text())
            self.assertEqual(runtime["first_stage"], 3)
            self.assertEqual(runtime["controller_first_stage"], 3)
            self.assertGreaterEqual(runtime["controller_process_wall_sec"] + 0.004,
                                    runtime["total_end_to_end_wall_sec"])
            self.assertEqual([row["stage"] for row in runtime["stages"]], list(pipeline.STAGE_NAMES[2:]))
            self.assertTrue(all(row["attempts"] == 6 and row["part_size"] == 1024 for row in runtime["stages"]))
            synchronized = json.loads((data / "results_empiar10028_v020/report_empiar10028_v020.json").read_text())
            self.assertEqual(synchronized["part_b_closed_loop"]["resume_controller_timing"], runtime)
            self.assertEqual(synchronized["part_a_resolution_ceiling_push"], {"keep": 3.125})
            for kind, command, env in events:
                if "--target" in command:
                    self.assertTrue(all(env[k] == "" for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")))
            self.assertTrue(all(not (pack / name).exists() for name in stale))
            self.assertTrue((pack / "_closed_loop_state.pt").exists())

    def test_resume_sequence_and_deferred_version_updates(self):
        self._mock_pipeline()

    def test_failed_cpu_renderer_prevents_release_finalization(self):
        self._mock_pipeline(figure_returncode=3)

    def test_completed_checkpoint_starts_no_workers_and_keeps_temporaries(self):
        with patch.object(pipeline, "inspect_checkpoint", return_value=6), \
             patch.object(pipeline, "clear_interrupted_temporaries") as clear, \
             patch.object(pipeline, "run_checked") as run:
            pipeline.resume_ribosome(repo=ROOT, pack=ROOT, report=ROOT / "unused.json", base=["unused"], python="unused")
        clear.assert_not_called()
        run.assert_not_called()

    def test_resume_stops_if_worker_does_not_commit_exactly_one_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            pack = Path(temporary)
            report = pack / "report.json"
            report.write_text(json.dumps({"n_half0": 1, "n_half1": 1}))
            with patch.object(pipeline, "inspect_checkpoint", side_effect=[2, 2]), \
                 patch.object(pipeline, "run_checked", return_value={"wall_sec": 1.0, "attempts": 1}) as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "failed to commit exactly once"):
                    pipeline.resume_ribosome(repo=pack, pack=pack, report=report, base=["unused"], python="unused")
            self.assertEqual(run.call_count, 2)
            self.assertFalse((pack / "closed_loop_runtime.json").exists())

    def test_timeout_kills_and_reaps_before_retry_starts(self):
        """Exercise real subprocess.run cleanup with mocked Popen, not a live child."""
        events, active = [], [False]

        class Popen:
            def __init__(self, args, **kwargs):
                if active[0]:
                    raise AssertionError("retry launched before prior child was reaped")
                active[0] = True
                self.args, self.returncode = args, None
                self.index = sum(event[0] == "start" for event in events)
                events.append(("start", self.index))
            def __enter__(self): return self
            def __exit__(self, *args): self.wait()
            def communicate(self, input=None, timeout=None):
                events.append(("communicate", self.index))
                if self.index == 0:
                    raise subprocess.TimeoutExpired(self.args, timeout)
                self.returncode = 0
                return "", ""
            def kill(self): events.append(("kill", self.index))
            def wait(self, **kwargs):
                events.append(("reap", self.index))
                active[0] = False
                self.returncode = 0
                return 0
            def poll(self): return self.returncode

        with patch.object(pipeline.subprocess, "Popen", Popen), contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.run_checked(["mock-worker"], repo=ROOT, timeout=0.25, retries=1)
        self.assertEqual(result["attempts"], 2)
        self.assertLess(events.index(("kill", 0)), events.index(("reap", 0)))
        self.assertLess(events.index(("reap", 0)), events.index(("start", 1)))
        self.assertFalse(active[0])

    def test_failed_worker_retries_are_bounded(self):
        command = ["mock-worker", "--worker-stage", "2"]
        failure = subprocess.CalledProcessError(1, command)
        with patch.object(pipeline.subprocess, "run", side_effect=failure) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                pipeline.run_checked(command, repo=ROOT, timeout=0.25, retries=2)
        self.assertEqual(run.call_count, 3)
        self.assertTrue(all(call.kwargs["timeout"] == 0.25 and call.kwargs["check"] for call in run.call_args_list))

    def test_version_sync_preserves_flat_kernel_implementation(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            (repo / "triton_cryoem").mkdir()
            wrapper = repo / "triton_cryoem/kernels.py"
            wrapper.write_bytes(b'__version__ = "0.1.2"\r\n# keep\r\n')
            flat = repo / "triton_cryoem_kernels.py"
            flat.write_bytes(b'__version__ = "0.1.2"\r\n# Immutable kernel implementation.\r\n')
            original_flat = flat.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.sync_versions(repo)
            self.assertEqual(wrapper.read_bytes(), b'__version__ = "0.2.0"\r\n# keep\r\n')
            self.assertEqual(flat.read_bytes(), original_flat)

    def test_live_gpcr_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc = Path(temporary)
            (proc / "9999999").mkdir()
            (proc / "9999999/cmdline").write_bytes(b"python\0-u\0/path/run_gpcr_10786_membrane.py\0")
            with self.assertRaisesRegex(RuntimeError, "existing benchmark job"):
                pipeline.assert_no_active_benchmarks(proc)


if __name__ == "__main__":
    unittest.main()
