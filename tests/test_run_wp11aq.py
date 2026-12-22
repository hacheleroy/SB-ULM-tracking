"""Linux launcher tests. Only synthetic checkpoints in temporary directories."""

import fcntl
import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sbulm import wp11aq_bound_cohort_comparison as aq
from scripts import run_wp11aq as launcher


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.results = Path(temp.name)
        self.runs = self.results / "wp11aq_bound_cohort_runs"
        self.output = self.results / "wp11aq_bound_cohort_comparison.json"
        self.calls = []
        self.jobs = []
        self.exact = np.zeros((33, 2, 2))
        self.exact[0, 0, 0] = 1.0
        model = SimpleNamespace(sequence=SimpleNamespace(cardinalities=(1,) * 8))
        self.cases = dict.fromkeys(aq.CASE_BINDINGS, (SimpleNamespace(model=model), self.exact, 0))
        self.good = True
        self.failure = None

    def fake_run(self, argv, **kwargs):
        self.assertEqual(argv[:4], [sys.executable, "-m", aq.__name__, "--case"])
        for key in aq.THREAD_ENV:
            self.assertEqual(kwargs["env"][key], "1")
        self.assertTrue(kwargs["check"])
        self.assertEqual(len(kwargs["pass_fds"]), 1)
        case = argv[4]
        self.calls.append(case)
        if case == "run":
            options = dict(zip(argv[5::2], argv[6::2], strict=True))
            self.assertEqual(options["--run-dir"], str(self.runs))
            name, arm, seed = options["--observation"], options["--arm"], int(options["--seed"])
            self.jobs.append((name, arm, seed))
            if self.failure:
                raise self.failure
            # Deliberately bad TV for every control, optionally for candidates too.
            joint = self.exact if self.good and arm == "candidate" else 1.0 * self.exact[::-1]
            record = {
                "protocol": aq._protocol(), "name": name, "arm": arm, "seed": seed,
                "config": asdict(aq._config(arm, seed)), "cpu_seconds": 1.0,
                "wall_seconds": 2.0, "log_evidence_error": 0, "n_tempering_steps": 1,
                "stages": [{"beta": 1.0}], "joint_alive_by_sixth_by_last_clutter": joint.tolist(),
                "errors": aq._metrics(joint, self.exact),
            }
            aq._path(self.runs, name, arm, seed).write_text(json.dumps(record))
            return SimpleNamespace(stdout="synthetic result")
        # Use the actual parser, checkpoint validators and decision code.
        out = io.StringIO()
        with (patch.object(sys, "argv", argv[2:]), redirect_stdout(out),
              patch.object(aq, "_inputs", return_value=self.cases),
              patch.object(aq, "sample_slot_existence_posterior", side_effect=AssertionError)):
            aq.main()
        return SimpleNamespace(stdout=out.getvalue())

    def launch(self, **kwargs):
        with patch.object(subprocess, "run", self.fake_run), redirect_stdout(io.StringIO()):
            return launcher.execute(self.results, **kwargs)

    def test_check_pause_resume_and_repeat_complete(self):
        self.assertEqual(self.launch(check=True), 0)
        self.assertEqual(self.calls, ["protocol", "next"])
        self.assertEqual(self.launch(max_jobs=5), 0)
        self.assertEqual(self.jobs, aq._schedule()[:5])
        self.assertFalse(self.output.exists())
        self.assertNotIn("aggregate", self.calls)
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.jobs, aq._schedule())
        self.assertEqual(self.calls[-2:], ["next", "aggregate"])
        path = self.output.with_suffix(".md")
        report = path.read_text()
        self.assertIn("12/12", report)
        self.assertIn("median_cost | PASS", report)
        self.assertIn("WP8 closed", report)
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.jobs, aq._schedule())
        self.assertEqual(path.read_text(), report)

    def test_bad_accuracy_still_completes_and_reports_failure(self):
        self.good = False
        self.assertEqual(self.launch(), 2)
        self.assertEqual(self.jobs, aq._schedule())
        report = self.output.with_suffix(".md").read_text()
        self.assertIn("0/12", report)
        self.assertIn("absolute_targets | FAIL", report)
        self.assertIn(launcher.STATUS[False], report)

    def test_interrupt_resumes_at_first_unfinished_job(self):
        self.launch(max_jobs=1)
        self.failure = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.launch()
        self.failure = None
        self.launch(max_jobs=1)
        self.assertEqual(self.jobs, [aq._schedule()[i] for i in [0, 1, 1]])
        self.assertNotIn("aggregate", self.calls)

    def test_cpu_cap_blocks_relaunch(self):
        self.failure = subprocess.CalledProcessError(-signal.SIGXCPU, "run")
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch()
        with self.assertRaisesRegex(RuntimeError, "comparison stopped"):
            self.launch()
        self.assertEqual(self.jobs, aq._schedule()[:1])
        self.assertNotIn("aggregate", self.calls)

    def test_invalid_checkpoint_and_gap_are_never_repaired(self):
        self.launch(max_jobs=2)
        path = aq._path(self.runs, *self.jobs[0])
        record = json.loads(path.read_text())
        record["errors"]["full_joint_tv"] = 0.123
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "differs from pinned joint"):
            self.launch()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "out of frozen order"):
            self.launch()
        self.assertEqual(len(self.jobs), 2)
        self.assertNotIn("aggregate", self.calls)

    def test_failed_aggregate_never_publishes_report_or_repeats_jobs(self):
        real_invoke = launcher.invoke

        def fail_aggregate(fd, case, *args):
            if case == "aggregate":
                raise subprocess.CalledProcessError(1, case)
            return real_invoke(fd, case, *args)

        with patch.object(launcher, "invoke", fail_aggregate):
            with self.assertRaises(subprocess.CalledProcessError):
                self.launch()
        self.assertFalse(self.output.with_suffix(".md").exists())
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.jobs, aq._schedule())

    def test_sampler_error_stops_before_next_job(self):
        self.failure = subprocess.CalledProcessError(1, "run")
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch()
        self.assertEqual(self.calls, ["protocol", "next", "run"])
        self.assertTrue((self.runs / ".STOP").exists())
        self.assertFalse(self.output.exists())

    def test_lock_excludes_second_launcher(self):
        self.runs.mkdir()
        with (self.runs / ".launcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "another WP11aq"):
                self.launch()
        self.assertEqual(self.calls, [])

    def test_changed_protocol_or_early_completion_stops(self):
        changed = {**aq._protocol(), "process_cpu_cap_seconds_per_job": 751}
        with patch.object(launcher, "invoke", return_value=json.dumps(changed)):
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                self.launch()
        for job in (None, aq._schedule()[1]):
            replies = [json.dumps(aq._protocol()), json.dumps({"next": job})]
            with patch.object(launcher, "invoke", side_effect=replies) as invoke:
                with self.assertRaisesRegex(ValueError, "unexpected next job"):
                    self.launch()
                self.assertEqual(invoke.call_count, 2)


if __name__ == "__main__":
    unittest.main()
