# WP11aq — WP11al rule bound to the WP11ap absolute cohort

This executable binding is committed before the first sampler job. The
previously frozen WP11al rule is `docs/wp11al_conditional_cohort_gate.md`
(SHA-256 `693a34ae0a5a3da8f149e9087c8ee38441b748b1845596905a7a9b5afe2592ad`).
The validated WP11ap manifest is
`results/wp11ap_crowded_cohort_manifest.json` (SHA-256
`2e2e20acbb84524e5022d9eaa7ab40202420bad660214426dbcf0ecfca000e68`).
`src/sbulm/wp11aq_bound_cohort_comparison.py` checks the manifest,
geometry, selected screen and reference bytes against their pinned
hashes and regenerates each observation before a job can start.

The 18-detection index 36 gets matched seeds 1800–1803. The first
19-detection index 207 gets 1810–1813, and the second 19-detection
index 9 gets 1820–1823. Within each seed, control precedes candidate.
Each run uses the unchanged WP11g/WP11ag configuration: 2,048
particles, adaptive tempering, eight plus eight sweeps, and 20% exact
whole-slot proposals for the candidate at beta at least `.65`. All
four threading variables must equal one, and each job has its own
750-process-CPU-second limit. A hash, configuration, numerical or CPU
failure stops the comparison. Poor accuracy in an otherwise sound run
does not stop the prescribed 24 jobs.

The evaluator reuses the frozen WP11aa four-run decoy gate separately
for all three cases, including its absolute, relative, regression and
simultaneous mode limits. It adds WP11al's median CPU ratio limit
`1.25` to the per-seed `1.50` limit, then requires all three case gates
and at least 10/12 pooled full-joint TV wins and 10/12 pooled
simultaneous mode successes. The exact joint, stage summaries,
evidence error, timing and error metrics are stored per job. A decision
cannot be made from a partial cohort.

The references validate the four-slot arithmetic numerically under a
shared one-slot likelihood; they do not provide an interval proof or
an independent likelihood derivation. The WP8 holdout stays closed.

**Freeze checkpoint:** no WP11aq sampler job has run at this commit.

## Linux launcher

Use a dedicated checkout with Python 3.10+ and the core dependencies installed
(`python -m pip install -e .`). Keep the same checkout, machine and environment
throughout the comparison. From the repository root, first inspect the inputs
and the existing checkpoint prefix without starting a sampler or aggregating.

```bash
python scripts/run_wp11aq.py --check
```

To start or resume, use the same command each time.

```bash
python scripts/run_wp11aq.py
```

For a limited allocation, `python scripts/run_wp11aq.py --max-jobs 2` runs at
most two **new** jobs. It pauses between jobs and still aggregates if all 24
are complete. Ctrl+C interrupts the current process. On restart, the first
unfinished job starts from scratch. Save progress at job boundaries only.

The launcher verifies the canonical JSON from `--case protocol` (sorted keys,
compact separators) against the digest from commit `12bf9dec`. It sets
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`NUMEXPR_NUM_THREADS` to 1 before each child starts. The existing `run` command
owns the 750 s process CPU limit. The launcher waits for each child, then asks
`next` to validate all saved checkpoints before continuing. A Linux advisory
lock prevents concurrent launchers in this checkout. Do not mix in manual
jobs. The lock is released automatically when the processes exit.

Keep `results/wp11aq_bound_cohort_runs/` intact. Only the 24 prescribed jobs
may write JSON there. Never delete or edit a checkpoint to force a retry.
A failed sampler command, including a CPU limit signal, leaves a `.STOP`
marker that blocks further launches. Inspect the error and preserve the
directory for review. Operator interrupts (SIGINT, SIGTERM, SIGHUP) are
resumable. Invalid inputs or checkpoints stop validation on every attempt
until the original frozen state is restored.

After all 24 checkpoints validate, `aggregate` produces
`results/wp11aq_bound_cohort_comparison.json`. Its sibling Markdown report
`results/wp11aq_bound_cohort_comparison.md` lists the official gates, case
medians, per-seed CPU ratios, simultaneous modes and pooled counts. Repeating
the command checks the aggregate and regenerates the report without sampling.
A completed comparison leaves WP8 closed regardless of the verdict.

| Exit code | Meaning |
|---|---|
| 0 | Check succeeded, planned pause, or completed comparison passed |
| 1 | Launcher, validation or child process error |
| 2 | Completed comparison failed its gate, or invalid CLI arguments |
| 130 | Keyboard interrupt |

Run the orchestration tests without sampling. They substitute synthetic
checkpoints and exercise the evaluator in temporary directories.

```bash
python -m unittest discover -s tests -p 'test_run_wp11aq.py' -v
```
