# binom-eval

**Bayesian (Beta-binomial) grading for AI skill / agent evals, on any AI harness.**

Testing an AI skill or agent is not like testing ordinary code. The same
prompt can pass on one run and fail on the next, so a single run tells you
little: a lucky pass hides a flaky skill, and an unlucky fail condemns a good
one. Fixed rules like "pass if 3 of 5 runs succeed" are brittle too — they
ignore how much evidence you actually have, so they either waste runs or give
verdicts you can't trust. Take that 3-of-5 rule at face value:

- **It's a coin flip near the bar.** A skill whose true pass rate is exactly
  60% passes the rule only about 68% of the time, and one at 50% still passes
  50% of the time. Rerun the same eval and the verdict flips.
- **It misjudges clearly good and clearly bad skills.** A skill that truly
  passes 80% of the time fails the rule about 6% of the time; one that truly
  passes only 30% of the time slips through about 16% of the time.
- **It ignores how much you've seen.** 3 of 5 and 30 of 50 are the same ratio
  but very different evidence, and the rule can't tell them apart. Nor can it
  stop early: 5 passes in a row is already convincing, yet it still spends the
  full 5 runs, and a borderline 3-of-5 gets no extra runs to settle it.
- **Raising the count only trades one error for another.** Demanding 4 of 5
  rejects more good skills; relaxing to 2 of 5 admits more bad ones. No fixed
  count fixes the underlying problem, which is too few runs to know.

`binom-eval` solves this by grading a skill or agent statistically. It runs it
live, repeatedly, and decides pass/fail from a posterior over its true success
rate, stopping once the evidence is strong enough either way.

`binom-eval` is not tied to one vendor. It drives the skill or agent through a
pluggable **backend** (a `Runner` for whichever AI harness you use) and grades
the results the same way regardless of which one produced them. Claude
(`claude -p`) and Cursor are the two backends included, and they serve as the
examples throughout this README; adding another harness means implementing a
`Runner` for it.

## The idea

Each graded check is a **Bernoulli trial**: on any single run (e.g. one `claude -p` call) the
skill either satisfies the assertion (with unknown true pass rate `θ`) or it
doesn't. We never observe `θ` — only `k` passes out of `n` trials. So instead
of thresholding a raw count, `binom-eval` puts a posterior on `θ` and asks how
much of it clears a target rate.

- **Model:** `k ~ Binomial(n, θ)`, prior `θ ~ Beta(1, 1)` (uniform). Beta is
  conjugate to the binomial, so the posterior is closed-form:
  `θ | (k, n) ~ Beta(1 + k, 1 + (n − k))` — each batch of trials just bumps
  the two parameters, no sampling.
- **Bar:** a target rate (default `3/5`) is the true pass rate a good skill
  should clear. `posterior_pass_prob` returns `p_good = P(θ ≥ target | k, n)`
  via the regularized incomplete beta function — **stdlib only**, no SciPy.
- **Verdict band:** PASS once `p_good > 1 − e⁻²` (≈ 0.865), FAIL once
  `p_good < e⁻²` (≈ 0.135); in between, the evidence is inconclusive and more
  trials are worth running. The band is symmetric, so an early unlucky streak
  doesn't lock a verdict. The **final grade** (`eval_passed`) uses this same
  bar — see [Worked example](#worked-example) for what that means once the
  trial budget runs out.
- **Adaptive trials:** trials run in concurrent batches; after each batch the
  posterior is re-graded. Sampling stops as soon as every check locks PASS or
  any check locks FAIL — capping cost at `--live-eval-max-trials` (derived
  from `θ₀`, `τ` and `δ` — min 3 / max 69 by default; see [Variables](#variables))
  while usually spending far fewer. `--live-eval-min-trials` (default: the
  derived `N_min`) can force a minimum sample before early stopping is allowed, and
  `--live-eval-batch-max` (default 3) caps how many trials fire per round.
- **Concurrency:** the evals in a suite are driven in parallel, and each fans
  its trial batches out too. A single shared semaphore
  (`--live-eval-concurrency`, default 5) caps total in-flight backend calls (e.g. `claude -p`)
  across the whole session, so load and API-rate pressure stay bounded no
  matter how large the suite; set it to `1` to run fully serially. Skills that
  **write** to the working tree need `--live-eval-isolate`, which runs each
  trial in a throwaway copy of the repo root so concurrent runs can't clobber
  one another. The shared semaphore lives **inside one process**, so running
  under [pytest-xdist](https://pytest-xdist.readthedocs.io) (`-n N`) gives each
  of the `N` workers its own gate — total in-flight calls become
  `N × --live-eval-concurrency`, and because the eval fixture is
  session-scoped, every worker recomputes the *whole* suite. The built-in
  parallelism already saturates the gate, so the simplest answer is to **not
  pass `-n`** for the eval run. If you must shard across workers anyway, use
  `--dist loadgroup` (or `loadscope`) to keep a skill's eval tests on a single
  worker, and divide `--live-eval-concurrency` by the worker count to hold the
  global ceiling.

Evals are non-deterministic by design and are **never cached**: every trial is
a fresh live backend call (e.g. `claude -p`), so the suite measures the model's run-to-run
variance. Deterministic checks belong in an ordinary unit suite.

## Variables

| Symbol | Meaning (plain English) | Source |
| --- | --- | --- |
| `θ` | the skill's real, unobservable pass rate | model |
| `k`, `n` | passes and trials observed so far | data |
| `θ₀` | the bar, and the midpoint of the indifference zone | `--live-eval-target-rate` |
| `τ` | confidence: how sure the data must make us before PASS; the FAIL edge is `1 − τ` | `--live-eval-pass-threshold` |
| `δ` | tolerance: skills below `θ₀ − δ` should FAIL and skills above `θ₀ + δ` should PASS, each with confidence `τ`; inside `θ₀ ± δ` either verdict is acceptable | `--live-eval-delta` |
| `p_good` | `P(θ ≥ θ₀ ⎮ k, n)`, the posterior mass at or above the bar | derived from the data |
| `N_min`, `N_max` | the derived minimum and maximum number of trials | derived (below) |
| `k_min(N)` | the fewest passes out of `N` trials that still PASS | derived, reporting |

The verdict rule itself is unchanged: PASS iff `p_good > τ`. `δ` only decides
how many trials that rule needs:

- **`N_min = ⌈ln(1−τ) / ln θ₀⌉ − 1`** — the smallest `n` at which `n` of `n`
  passes can clear `τ` (from `1 − θ₀^(n+1) > τ`). It depends on `θ₀` and `τ`
  only, e.g. `(0.6, 0.865) → 3`, `(0.8, 0.90) → 10`.
- **`N_max`** — the smallest `N` where, with `k_min(N)` the fewest passes that
  PASS, both `P(Binomial(N, θ₀+δ) ≥ k_min) ≥ τ` (a good skill PASSes) and
  `P(Binomial(N, θ₀−δ) ≥ k_min) ≤ 1−τ` (a bad skill rarely does). Rounded up
  to a multiple of `--live-eval-batch-max`; an error if nothing up to 1000
  qualifies. E.g. `(θ₀=0.6, δ=0.1, τ=0.865) → 107`, `(0.8, 0.1, 0.90) → 85`.
- **Validation:** `δ > 0`, `θ₀ − δ > 0`, `θ₀ + δ < 1`, `τ` in `(0.5, 1)`.

**Caveat — adaptive power.** The adaptive driver can lock FAIL early on an
unlucky start, so the real chance a skill at `θ₀ + δ` PASSes within `N_max`
is below the fixed-`N` figure `τ` the derivation targets: e.g.
`(0.6, 0.1, 0.865)` drops from 0.87 to 0.80. `binom-eval` computes it exactly
(`adaptive_power`) and prints `adaptive power at N_max` in the run summary
rather than silently promising `τ`. Setting `--live-eval-min-trials` to
`N_min` (the derived default) limits, but does not remove, this.

**When you also give `--live-eval-min-trials` / `--live-eval-max-trials`**,
the explicit flags are the budget authority and always win:

| Specified | Behaviour |
| --- | --- |
| neither | derived `N_min` / `N_max` (`3` / `69` at the defaults) |
| min only | used as-is; `N_max` derived. Below `N_min`: no effect, noted. Above the max: error |
| max only | used as-is; min derived. Below `N_min`: **error** (PASS is impossible). Adaptive power at `θ₀ + δ` below `τ`: **warning** with the number |
| both | error unless `N_min ≤ max` and `min ≤ max`; same underpowered warning |

`δ` always applies (default `0.125`), so an explicit max is always checked against it. Derived and
effective values are shown at the end of the run.

## Worked example

Say a skill's target is the default `0.6` (three-of-five); batches are sized to the trials
needed to settle the verdict, capped at `BATCH_MAX = 3`. Here's how a few different outcomes grade,
using the actual posterior math (`posterior_pass_prob`):

| Outcomes so far | `k` (passes) | `n` (trials) | `p_good = P(θ ≥ 0.6 ⎮ k, n)` | Verdict |
| --- | --- | --- | --- | --- |
| ✅ ✅ ✅ | 3 | 3 | **0.870** | **PASS** — clears `PASS_THRESHOLD` (0.8647); stop here |
| ✅ ✅ ❌ | 2 | 3 | 0.525 | UNDETERMINED — inside the band; run another batch |
| ❌ ❌ | 0 | 2 | **0.064** | **FAIL** — drops below `FAIL_THRESHOLD` (0.1353); stop here |
| ✅ × 6 | 6 | 6 | 0.972 | **PASS**, and even more confidently than the 3/3 row |

The first row is why "good skills lock in a few rounds": three clean passes
against a `0.6` target is already enough evidence, so a healthy skill settles in a
handful of trials. The third row shows the same on the FAIL
side — two clean misses locks the verdict just as fast, so a badly broken
skill doesn't burn the full budget either. The second row is the case that
keeps sampling: one miss in three trials leaves `p_good` near the middle, so
`next_batch_size` computes another optimistic batch and the loop continues.

**What if the budget runs out and the eval is *still* inside the band?** That
only happens for a skill sitting almost exactly on the target rate. At the
default target and an explicit `--live-eval-max-trials 21` (below the
derived default of 69, so this run would also warn that it is underpowered):

| `k` (of 21) | `p_good` | In band? | Grade |
| --- | --- | --- | --- |
| 14 | 0.710 | yes | **FAIL** |
| 15 | 0.842 | yes | **FAIL** |
| 16 | 0.928 | no — clears `PASS_THRESHOLD` | **PASS** (would already have locked before trial 21) |

`eval_passed` grades on the *same* `pass_threshold` the band uses
(`p_good > pass_threshold`), not a looser `p_good >= 0.5` — so `k=14` and
`k=15` both grade FAIL even though more than half the posterior favors the
skill. There is no separate budget-exhausted tiebreak: reaching `MAX_TRIALS`
still inside the band is itself close enough to a coin flip that it should
grade the same way a genuinely undecidable check would.

`format_posterior_summary` (surfaced via `--live-eval-show-posterior` /
`--live-eval-verbose`) also reports `max θ₀ (pass@τ | k, n)` — the highest
target rate that *would* still lock PASS given the same `(k, n)`. For the
`k=3, n=3` row above that's `≈0.607`: three clean passes locks a `0.6` target
with a bit of room to spare, but wouldn't yet lock a much higher one like
`0.65`.

With `--live-eval-show-posterior` / `--live-eval-verbose`, each eval also
prints a k/n bar as it finishes (using its weakest assertion, which decides
the eval's grade): `k/n` out of 1 with `θ₀` marked, the PASS/FAIL grade at τ,
and the implied `δ` — the smallest tolerance the number of trials graded can
resolve (the inverse of `max_trials`; `θ₀=0.6`, default τ, `n=63` gives
`≈0.136`). The end of the run adds a footer (evals passing, raw graded-trial pass count, θ₀, τ,
planned and implied δ) and a bar chart of the graded-trials-per-eval
distribution. Errored trials are excluded from `n`; an eval with any shows
`[E errored of T run]` on its bar, and the chart notes them per row and in
its footer.

## Why these defaults

The defaults are tuned for the expected workload: **most eval runs are of
working skills in CI** (a broken skill gets fixed fast, so it's rarely the
thing under test). That makes the dominant failure mode a *false red* — a
working skill that the build rejects by chance — so the parameters are chosen
to keep that rare while still catching real regressions. The numbers below are
from an exact enumeration of the adaptive loop (the real `next_batch_size` rule
and `eval_passed` grade, default budget min 3 / max 69, `BATCH_MAX = 3`, prior
`Beta(1, 1)`); "false-FAIL" is a good skill wrongly failed, "caught" is a
broken skill correctly failed.

- **`TARGET_RATE = 3/5`.** The bar must sit *below* where good skills actually
  live (~0.9+), because asking the posterior to distinguish 0.90 from a bar
  near it is both expensive and flaky. At 3/5 a true-0.90 skill false-fails
  only ~0.4% of the time (true-0.80: ~4%), while clearly-broken skills are
  still caught reliably (true-0.40 ~92%, true-0.30 ~97%). This deliberately
  favours **never red-flagging a working skill** over catching *mildly*-broken
  ones: a true-0.60 skill is caught only ~55% (vs ~80% at a 2/3 bar, which
  false-fails a true-0.90 skill ~3% and a true-0.80 skill ~15%), on the
  assumption that real regressions crater well below 0.6 and get fixed fast.
  Raise the bar toward 2/3 if catching mild breakage matters more than CI
  quiet. "Passes at least three of every five attempts" is an easy bar to
  explain, and 0.6 sits just under the golden ratio (~0.618) that the
  Fibonacci-ratio candidates we compared converge to.
- **Band `(e^-2, 1 - e^-2)` ≈ (0.135, 0.865).** Symmetric about ½, so an early
  unlucky streak is as hard to lock a FAIL on as a lucky one is to lock a PASS.
  `e^-2` is a natural "two-units-of-evidence" tail. Raising the low edge (e.g.
  to 0.5, a FAIL-eager asymmetric band) was measured to ~10× the false-FAIL
  rate on good skills — rejected.
- **`BATCH_MAX = 3`.** A per-batch ceiling, not a floor. Each round runs the
  trials needed to settle the slowest undetermined check, but never more than
  3 (and never more than the remaining budget), so the posterior is re-graded
  often and trials are not spent past the point a verdict could lock. When
  the largest shortfall is 1 or 2, the batch is just that size.
- **`δ = 0.125` (→ min 3, max 69).** The trial budget is derived, not fixed.
  With `θ₀ = 0.6` and the default `τ`, `δ = 0.125` gives `N_min = 3` and
  `N_max = 69` (a multiple of `BATCH_MAX`), with adaptive power ≈0.87 at the
  max for a skill at `θ₀ + δ`. The max is a ceiling, not a target: good skills
  lock in a few rounds (~6–9 trials) and never approach it (see the worked
  example above); it only bites a skill sitting near the bar. A narrower `δ`
  costs far more trials (`δ = 0.1` → 107) and a wider one is cheaper
  (`δ = 0.2` → 22) but lets mildly-broken skills pass. The earlier fixed
  budget of 21 is now just an explicit `--live-eval-max-trials 21` away.
- **Prior `Beta(1, 1)` (uniform).** No prior opinion on a skill's pass rate —
  the verdict is driven by the trials, not by a thumb on the scale. Raise
  `PRIOR_ALPHA` for an optimistic prior ("skills usually work, demand less
  evidence") or `PRIOR_BETA` for a skeptical one.
- **No separate budget-exhausted tiebreak.** If a run exhausts the trial
  budget while still inside the band, it grades on the same `pass_threshold`
  the band's PASS edge uses — there's no looser `p_good >= 0.5` fallback. This
  only matters for skills sitting right at the bar (everything else locks via
  the band first); see the `k=14`/`k=15`/`k=16` table in
  [Worked example](#worked-example) for exactly where that bites.

`TARGET_RATE`, the trial budget, and the band's pass edge are per-run
overridable from the CLI: `--live-eval-target-rate`;
`--live-eval-pass-threshold` (the FAIL edge follows as its complement,
keeping the band symmetric about 1/2; values must sit strictly between
0.5 and 1.0 — and the same value gates the final grade, per above); and
`--live-eval-delta`, which derives the trial budget; and
`--live-eval-min-trials` / `--live-eval-max-trials` (`min-trials` must not
exceed `max-trials`; both override the derived values). The batch ceiling (`BATCH_MAX`) and prior
(`PRIOR_ALPHA`, `PRIOR_BETA`) are module constants, importable from
`binom_eval` — change them there if the workload assumptions shift.

## Tuning knobs

Every `--live-eval-*` pytest option, its default, and what it actually
changes:

| Flag | Default | What it controls |
| --- | --- | --- |
| `--live-eval-target-rate` | `0.6` (3/5) | The true pass rate `θ` a good skill should clear. Raise it (e.g. `0.8`) to demand a more reliable skill; lower it to tolerate a flakier one. See `TARGET_RATE` above. |
| `--live-eval-pass-threshold` | `≈0.8647` (`1 − e⁻²`) | The verdict band's PASS edge; `p_good` must exceed this to lock PASS, and drop below its complement (`≈0.1353`) to lock FAIL — always symmetric about `0.5`. Must sit strictly between `0.5` and `1.0`. Also the bar `eval_passed` uses for the final grade. Raise it (e.g. `0.95`) to demand more confidence before locking either verdict, at the cost of more trials. |
| `--live-eval-delta` | `0.125` | Tolerance `δ` of the indifference zone `θ₀ ± δ`. The default min/max trials are always derived from `θ₀`, `τ` and `δ` (see [Variables](#variables)). Needs `δ > 0`, `θ₀ − δ > 0`, `θ₀ + δ < 1`. |
| `--live-eval-min-trials` | derived `N_min` (`3` at the defaults) | Floor beneath the adaptive driver's early stop: even once the verdict locks, at least this many trials still run. Always wins when given. Must not exceed `--live-eval-max-trials`. |
| `--live-eval-max-trials` | derived `N_max` (`69` at the defaults) | Budget ceiling: the most times any single eval runs before the verdict is forced. Always wins when given; below `N_min` is an error and an underpowered value warns (see [Variables](#variables)). Good skills lock in far fewer trials (see [Worked example](#worked-example)); this only bites a skill sitting almost exactly at the target rate. |
| `--live-eval-batch-max` | `3` | Per-batch ceiling: the most trials fired in one round while a verdict is open. Each round runs the trials needed to settle the slowest undetermined check, capped by this and the remaining budget. Must be `>= 1`. Raise it for more parallelism per round; lower it to re-grade more often. |
| `--live-eval-concurrency` | `5` | Max backend calls (`claude -p` or otherwise) in flight at once, across the whole session — shared by every eval and every eval's own trial batches. Set to `1` to run fully serially. |
| `--live-eval-isolate` | off | Runs each trial in a throwaway copy of the repo root instead of the shared tree. Needed for skills that **write** to the working tree, so concurrent trials can't clobber each other. |
| `--live-eval-isolate-skill` | off | Implies `--live-eval-isolate`, but the throwaway copy keeps only the skill being evaluated (plus any named by `--live-eval-isolate-skill-path`): other skills (directories with a `SKILL.md`) in the skill containers are excluded, while shared non-skill entries there (a `README.md`, a `_shared/` directory) are kept. A symlinked container or skill directory must resolve inside the repo and is copied as a real directory; the in-repo target of a symlinked container (e.g. `shared/skills` behind `.claude/skills -> ../shared/skills`) is filtered too, so no sibling skill is visible at any location. The skill is found by name at `<repo_root>/.claude/skills/<skill>/` (or the `.cursor/skills/` / `skills/` equivalent); locations without a `SKILL.md` are ignored. Errors up front if no location holds a `SKILL.md`. |
| `--live-eval-isolate-skill-path` | *(unset)* | `PATH`, relative to the repo root; **repeatable**. Like `--live-eval-isolate-skill` (implies `--live-eval-isolate`) but names a skill directory explicitly, so helper skills the evaluated skill invokes can be kept too: `--live-eval-isolate-skill --live-eval-isolate-skill-path=.claude/skills/helper`. Additive with `--live-eval-isolate-skill`: the kept skills are the evaluated skill (if that flag is given) plus every `PATH`, de-duplicated; either option works alone. Other skills (directories with a `SKILL.md`) in the standard containers are dropped, but non-skill entries there are kept; for a path outside them (e.g. `plugins/x/skills/foo`) only those containers' sibling skills are dropped, and siblings in the path's own non-standard parent are NOT excluded. Absolute paths and paths escaping the repo root are rejected, as is a path at or under a standard container unless it is exactly `<container>/<name>` holding a `SKILL.md` (e.g. `.claude/skills/foo/sub` and `.claude/skills` are errors). Any invalid `PATH` fails the run up front, naming it. |
| `--live-eval-model` | *(required — no default)* | `backend:model`, e.g. `claude:claude-haiku-4-5-20251001` or `cursor:sonnet-4.5`. The `backend:` prefix is mandatory (known backends: `claude`, `cursor`), so every run names a single, explicit harness. |
| `--live-eval-timeout` | `300` (seconds) | Per-trial subprocess deadline; all retry attempts for one trial share this budget, so wall time per trial is capped at this value. |
| `--live-eval-failure-max-chars` | `2000` | Per-section character cap when a trial's structured sections (assistant reply, tool uses, assertion sections) are rendered — for failures always, and for passes too under `--live-eval-verbose`. Zero or negative disables truncation. |
| `--live-eval-show-posterior` | off | After each passing check, print the one-line posterior summary: `P(θ ≥ θ₀ ⎮ k, n)` and `max θ₀ (pass@τ ⎮ k, n)`. |
| `--live-eval-verbose` | off | Everything `--live-eval-show-posterior` prints, plus every trial's full detail (assistant reply, tool uses, or the handler's `assert_check` sections) for each passing check. |
| `--live-eval-progress` | off | Print per-batch progress to stderr while the suite runs (carriage-return overwrite on a TTY, plain newlines in CI/non-TTY environments). |

## Install

Not on PyPI yet — install from Git:

```bash
uv add "binom-eval @ git+https://github.com/noel-yap/binom-eval"
# or: pip install "git+https://github.com/noel-yap/binom-eval"
# pin a release: ...binom-eval.git@v0.1.0
```

Installing registers a pytest plugin, so the `--live-eval-target-rate`,
`--live-eval-pass-threshold`, `--live-eval-min-trials`, `--live-eval-max-trials`,
`--live-eval-batch-max`, `--live-eval-concurrency`, `--live-eval-isolate`, `--live-eval-isolate-skill`,
`--live-eval-isolate-skill-path`, `--live-eval-model`,
`--live-eval-failure-max-chars`, `--live-eval-show-posterior`,
`--live-eval-verbose`, `--live-eval-timeout`, and `--live-eval-progress`
options and the
`live_eval` marker become available to your test suite with no extra wiring. Live evals require the CLI of the backend you select (e.g. `claude` for
`claude:`, the Cursor CLI for `cursor:`) on `PATH`; when it's absent the fixture
skips rather than fails.

## Usage

A skill's eval suite supplies four things and lets `binom-eval` do the rest:

1. an **`evals.json`** — the prompts and per-eval assertion ids (each eval
   may supply a literal `"prompt"` or a `"prompt_template"` + `"fixture"` pair;
   fixture paths are relative to the directory containing `evals.json`).
   Expanded prompts also carry a before/after marker instruction: evals
   with `should_trigger` get `BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION`
   (always emit both, even if the skill changes nothing), others the
   conditional `BEFORE_AFTER_PROMPT_INSTRUCTION`. Code is delimited by the
   framework's sentinel markers, with only code (no commentary) inside
   them, and any code sits in language-tagged triple-backtick blocks
   inside the markers (the marker lines are not valid code);
2. **assertion handlers** — `dict[str, Callable[[EvalRun], None]]`, each
   raising `AssertionFailure` on failure;
3. a **`conftest.py`** that binds the `eval_runs` fixture; and
4. a **`test_evals.py`** that grades the runs.

```python
# conftest.py
from pathlib import Path
from binom_eval import bind_eval_runs_fixture
from ._assertions import ASSERTION_HANDLERS

EVAL_DIR = Path(__file__).resolve().parent
SKILL_NAME = EVAL_DIR.parent.name          # the skill the harness loads

eval_runs = bind_eval_runs_fixture(
    EVAL_DIR, SKILL_NAME, ASSERTION_HANDLERS,
    repo_root=EVAL_DIR.parents[3],         # omit to run in EVAL_DIR
)
```

```python
# test_evals.py
from pathlib import Path
from binom_eval import register_live_eval_tests
from ._assertions import ASSERTION_HANDLERS

EVAL_DIR = Path(__file__).resolve().parent

register_live_eval_tests(
    globals(),
    evals_path=EVAL_DIR / "evals.json",
    handlers=ASSERTION_HANDLERS,
    subject_name=EVAL_DIR.parent.name,
    trigger="skill",                       # or "agent" for agent suites
)
```

Run the live suite. `--live-eval-model` has no default and is **required**
(format `backend:model`; built-in backends: `claude` and `cursor`, shown as
examples — any harness with a `Runner` can be plugged in) — every example
below includes it:

```bash
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001
# demand a higher true rate over a smaller budget:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-target-rate 0.8 --live-eval-max-trials 12
# run at least five trials per eval before early stopping is allowed:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-min-trials 5 --live-eval-max-trials 12
# demand more posterior confidence before a verdict locks:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-pass-threshold 0.95
# also print P(θ ≥ θ₀ | k, n) and max θ₀ (pass@τ | k, n) for each passing check:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-show-posterior
# print full grading detail for every trial of each passing check too --
# the posterior summary plus each trial's sections (assistant reply, tool
# uses, or the handler's assert_check sections), in the same layout as
# failure output; respects --live-eval-failure-max-chars:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-verbose
# run more trials at once; isolate runs for a skill that writes to the tree:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-concurrency 8 --live-eval-isolate
# select a different model, or the cursor backend instead:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-sonnet-4-6
pytest path/to/evals -m live_eval --live-eval-model cursor:sonnet-4.5
# tighten the per-trial deadline (default 300 s) for fast models or CI:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-timeout 60
# print per-batch progress to stderr while the suite runs:
pytest path/to/evals -m live_eval --live-eval-model claude:claude-haiku-4-5-20251001 \
    --live-eval-progress
```

An unknown model is rejected before any trial runs. Validation is per-backend;
for example, for the `claude` backend the harness queries the Anthropic Models API to validate the model and, when
the model is not found, includes the list of valid models in the error:

```
model not found: claude-nope; valid models: claude-haiku-4-5-20251001, ...
```

If the API is unreachable the harness falls back to a cheap `claude -p` probe
so a transient network hiccup never blocks a run that might otherwise succeed.

See [`examples/`](examples/) for the full consumer pattern, including
`_assertions.py` text helpers and the `should_trigger` skill-invocation check.

If your suites import siblings relatively (`from ._assertions import ...`) so
several skills' eval dirs can be collected in one run, configure pytest for
namespace-package collection:

```toml
# pyproject.toml
[tool.pytest.ini_options]
addopts = "--import-mode=importlib"
consider_namespace_packages = true
```

## Public API

| Symbol | Purpose |
| --- | --- |
| `AssertionFailure`, `TrialFailure` | Structured failure types: `AssertionFailure` is what assertion handlers raise (`summary` + optional labeled `sections`); `TrialFailure` is the captured, renderable detail behind one graded trial. |
| `make_eval_runs_fixture` | Build the session-scoped `eval_runs` pytest fixture. |
| `bind_eval_runs_fixture`, `register_live_eval_tests` | Thin suite wiring for `conftest.py` / `test_evals.py`. |
| `run_eval_adaptive`, `next_batch_size` | The adaptive trial driver. |
| `min_trials`, `max_trials`, `k_min`, `resolve_trial_bounds`, `TrialPlan` | Derive `N_min` / `N_max` from `θ₀`, `τ`, `δ` and resolve them against explicit flags (see [Variables](#variables)). |
| `adaptive_power`, `adaptive_outcome_masses` | Exact probability the adaptive driver ends in PASS (and the PASS / FAIL / exhausted masses) for a given true rate and budget. |
| `posterior_pass_prob`, `eval_passed` | The Beta-binomial posterior (`p_good = P(θ ≥ target ⎮ k, n)`) and the final grade (`p_good > pass_threshold`). |
| `format_posterior_summary`, `max_target_at_pass_threshold` | Human-readable posterior summaries, and the highest target rate that would still lock PASS given the same `(k, n)` (see [Worked example](#worked-example)). |
| `trial_outcomes_passed`, `trial_outcomes_failure_message`, `trial_outcomes_posterior_summary`, `trial_outcomes_verbose_message`, `graded_runs_verbose_message`, `failing_assertions`, `trigger_pass_counts` | Grading rollups and pytest-facing messages for a completed batch of runs. |
| `assert_check`, `evaluate_check` | Helpers for writing assertion handlers — raise (or capture) a labeled `AssertionFailure`. |
| `graded_runs` | The trials that count toward the posterior — errored trials (`EvalRun.errored`, e.g. an API failure that survived the runner's bounded retries) are excluded rather than graded as failures. |
| `PASS_THRESHOLD`, `FAIL_THRESHOLD`, `PRIOR_ALPHA`, `PRIOR_BETA`, `BATCH_MAX` | The tunable constants behind the verdict band, the prior, and the per-batch ceiling — see [Why these defaults](#why-these-defaults). |
| `DEFAULT_TARGET_RATE`, `DEFAULT_DELTA`, `DEFAULT_CONCURRENCY`, `FAILURE_SECTION_MAX_CHARS` | The `--live-eval-*` CLI options' default values — see [Tuning knobs](#tuning-knobs). |
| `run_eval_batch`, `stripped_env` | The backend-agnostic subprocess I/O layer. |
| `ClaudeRunner`, `CursorRunner`, `resolve_runner`, `BACKENDS` | The per-backend `Runner` implementations, and the `backend:model` spec resolver used by `--live-eval-model`. |
| `EvalRun`, `parse_stream_json` | Stream-json parsing into the shared record. |
| `agent_invoked`, `skill_invoked_in_tools`, `skill_was_invoked`, `agent_or_skill_invoked`, `tool_invoked` | Inspect `EvalRun` for Agent/Skill delegation (bool predicates for use with `assert`). |
| `code_blocks`, `contains`, `contains_all`, `fenced_blocks`, `has_code_blocks`, `first_line`, `missing_from`, `NAMED_FN_RE`, `ARROW_FN_RE`, `BEGIN_BEFORE_MARKER`, `END_BEFORE_MARKER`, `BEGIN_AFTER_MARKER`, `END_AFTER_MARKER`, `before_after_snippets`, `BEFORE_AFTER_PROMPT_INSTRUCTION`, `BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION`, `without_input_echo`, `before_after_or_echo` | Assertion text/regex helpers. |
| `load_evals`, `expand_evals`, `assert_handler_coverage` | Load + expand + validate an `evals.json`. |

## Requirements

- Python ≥ 3.11
- `pytest` ≥ 7.0 (a runtime dependency — the package *is* a pytest plugin)
- the CLI of your chosen backend on `PATH` for live evals — e.g. `claude` or
  Cursor's CLI (unit tests need neither)

## Development

```bash
make test        # fast unit suite (no live backend calls)
make test-all    # every test, including live evals (needs the backend CLI, e.g. `claude`, on PATH)
make help        # list all targets
```

`make` wraps `uv`; a fresh checkout needs only `make test`. Override pytest
args with `ARGS`, e.g. `make test ARGS="-k grading"`. The equivalent without
make is `uv sync && uv run pytest -m 'not live_eval'`.

Releases are automatic: every push to `main` cuts the next version from the
Conventional Commits since the last tag and publishes the GitHub Release. The
version is derived from the git tag (`hatch-vcs`) — no manifest to bump. To
preview the next version without tagging, run `make release-dry`. See the
**Releasing** section in [`AGENTS.md`](AGENTS.md) for the full flow.
