"""Bayesian (Beta-binomial) grading for AI skill / agent evals.

`binom_eval` runs an eval suite by invoking `claude -p` against an
`evals.json`, parsing the stream-json output, and grading each assertion
over repeated live runs. Because a model's output is non-deterministic,
every check is treated as a Bernoulli trial with an unknown true pass rate
``θ``; the suite estimates ``θ`` with a Beta-binomial posterior and
decides PASS/FAIL from how much posterior mass clears a target rate, running
only as many trials as the verdict needs. The package is split by concern:

  * `text_utils` -- pure text/regex helpers for assertion modules
    (code-block extraction, the function-definition regexes, substring
    checks, decoration-tolerant `// ... <phrase>` comment-marker regions,
    `comment_sections` for splitting a block at arbitrary `//` comment
    headers, and the canonical bracketed `BEGIN/END BEFORE` and
    `BEGIN/END AFTER` sentinel markers with `before_after_snippets` for
    extracting a before/refactor region pair and
    `BEFORE_AFTER_PROMPT_INSTRUCTION` for requesting the markers in
    prompts, and `without_input_echo` for dropping a block that merely
    quotes the eval's input back).
  * `stream_json` -- the `EvalRun` dataclass and `parse_stream_json`, which
    turn one `claude -p` run's stdout into an `EvalRun`.
  * `runner` -- the subprocess/env layer: the `Runner` backends
    (`ClaudeRunner`, `CursorRunner`) selected via `resolve_runner`, the
    concurrent `run_eval_batch` (throttled by a shared semaphore), and
    `isolated_workdir` for per-run filesystem isolation.
  * `grading` -- the Beta-binomial verdict (`posterior_pass_prob`,
    `eval_passed`), the adaptive trial driver (`next_batch_size`,
    `run_eval_adaptive`), and the rollups used to grade a batch.
  * `planning` -- trial-budget derivation from θ₀, τ and δ (`min_trials`,
    `k_min`, `max_trials`, `adaptive_power`, `resolve_trial_bounds`).
  * `plugin` -- the pytest options, the `live_eval` marker,
    `live_eval_target_rate`, `live_eval_pass_threshold`,
    `live_eval_failure_max_chars`, `live_eval_verbose`,
    `live_eval_show_posterior`, and `make_eval_runs_fixture`. Registered as
    a pytest plugin (entry point `pytest11`), so installing the package
    wires up the `--live-eval-*` options and the `live_eval` marker
    automatically.

This `__init__` re-exports the public surface, so consumers import
`from binom_eval import ...`. A per-eval-suite `conftest.py` binds
`make_eval_runs_fixture(...)` to the name `eval_runs`, supplying its own
skill name, repo root, `evals.json` path, and assertion handlers; see
`examples/` for the consumer pattern.

Evals are inherently non-deterministic, so each is graded over repeated
live runs; there is deliberately no result caching (deterministic tests
belong in a separate unit suite, not here).

Stdlib + pytest only.
"""

from __future__ import annotations

from binom_eval.grading import (
    BATCH_MAX,
    FAILURE_SECTION_MAX_CHARS,
    FAIL_THRESHOLD,
    MAX_TRIALS_CAP,
    PASS_THRESHOLD,
    PRIOR_ALPHA,
    PRIOR_BETA,
    AssertionFailure,
    TrialPlan,
    TrialFailure,
    _check_failures,
    _eval_checks,
    _no_other_skill_check,
    _trigger_check,
    adaptive_outcome_masses,
    adaptive_power,
    implied_delta,
    assert_check,
    assert_handler_coverage,
    eval_passed,
    evaluate_check,
    expand_eval_item,
    expand_evals,
    failing_assertions,
    format_posterior_summary,
    graded_runs,
    graded_runs_verbose_message,
    k_min,
    load_evals,
    max_target_at_pass_threshold,
    max_trials,
    min_trials,
    next_batch_size,
    posterior_pass_prob,
    resolve_trial_bounds,
    run_eval_adaptive,
    trial_outcomes,
    trial_outcomes_failure_message,
    trial_outcomes_passed,
    trial_outcomes_posterior_summary,
    trial_outcomes_verbose_message,
    trigger_pass_counts,
)
from binom_eval.plugin import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DELTA,
    DEFAULT_TARGET_RATE,
    live_eval_failure_max_chars,
    live_eval_pass_output_enabled,
    live_eval_pass_threshold,
    live_eval_show_posterior,
    live_eval_target_rate,
    live_eval_verbose,
    make_eval_runs_fixture,
    pytest_addoption,
    pytest_configure,
    record_live_eval_posterior,
)
from binom_eval.suite import bind_eval_runs_fixture, register_live_eval_tests
from binom_eval.runner import (
    BACKENDS,
    DEFAULT_TIMEOUT_SECONDS,
    ISOLATION_IGNORE,
    NESTED_SESSION_MARKERS,
    ClaudeRunner,
    CursorRunner,
    Runner,
    isolated_workdir,
    resolve_runner,
    run_eval_batch,
    stripped_env,
)
from binom_eval.stream_json import (
    EvalRun,
    _assistant_content_blocks,
    _content_blocks_from_event,
    _is_assistant_event,
    _is_skill_hit,
    _message_from_event,
    _model_from_events,
    _skill_read_hit,
    _text_from_block,
    _try_parse_json,
    agent_invoked,
    parse_stream_json,
    skill_invoked_in_tools,
    skill_was_invoked,
    agent_or_skill_invoked,
    stream_error,
    tool_invoked,
)
from binom_eval.text_utils import (
    ARROW_FN_RE,
    BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION,
    BEFORE_AFTER_PROMPT_INSTRUCTION,
    BEGIN_AFTER_MARKER,
    BEGIN_BEFORE_MARKER,
    END_AFTER_MARKER,
    END_BEFORE_MARKER,
    NAMED_FN_RE,
    before_after_or_echo,
    before_after_snippets,
    code_blocks,
    comment_mark_re,
    comment_sections,
    contains,
    contains_all,
    fenced_blocks,
    first_line,
    has_code_blocks,
    marked_regions,
    missing_from,
    without_input_echo,
)

__all__ = [
    # text_utils
    "ARROW_FN_RE",
    "BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION",
    "BEFORE_AFTER_PROMPT_INSTRUCTION",
    "BEGIN_AFTER_MARKER",
    "BEGIN_BEFORE_MARKER",
    "END_AFTER_MARKER",
    "END_BEFORE_MARKER",
    "NAMED_FN_RE",
    "before_after_or_echo",
    "before_after_snippets",
    "code_blocks",
    "comment_mark_re",
    "comment_sections",
    "contains",
    "contains_all",
    "fenced_blocks",
    "first_line",
    "has_code_blocks",
    "marked_regions",
    "missing_from",
    "without_input_echo",
    # stream_json
    "EvalRun",
    "agent_invoked",
    "agent_or_skill_invoked",
    "parse_stream_json",
    "skill_invoked_in_tools",
    "skill_was_invoked",
    "stream_error",
    "tool_invoked",
    # runner
    "BACKENDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "ISOLATION_IGNORE",
    "NESTED_SESSION_MARKERS",
    "ClaudeRunner",
    "CursorRunner",
    "Runner",
    "isolated_workdir",
    "resolve_runner",
    "run_eval_batch",
    "stripped_env",
    # grading
    "AssertionFailure",
    "TrialFailure",
    "BATCH_MAX",
    "FAILURE_SECTION_MAX_CHARS",
    "FAIL_THRESHOLD",
    "MAX_TRIALS_CAP",
    "PASS_THRESHOLD",
    "PRIOR_ALPHA",
    "PRIOR_BETA",
    "TrialPlan",
    "adaptive_outcome_masses",
    "adaptive_power",
    "implied_delta",
    "assert_check",
    "assert_handler_coverage",
    "eval_passed",
    "evaluate_check",
    "expand_eval_item",
    "expand_evals",
    "failing_assertions",
    "format_posterior_summary",
    "graded_runs",
    "graded_runs_verbose_message",
    "k_min",
    "load_evals",
    "max_target_at_pass_threshold",
    "max_trials",
    "min_trials",
    "next_batch_size",
    "posterior_pass_prob",
    "resolve_trial_bounds",
    "run_eval_adaptive",
    "trial_outcomes",
    "trial_outcomes_failure_message",
    "trial_outcomes_passed",
    "trial_outcomes_posterior_summary",
    "trial_outcomes_verbose_message",
    "trigger_pass_counts",
    # plugin
    "DEFAULT_CONCURRENCY",
    "DEFAULT_DELTA",
    "DEFAULT_TARGET_RATE",
    "live_eval_failure_max_chars",
    "live_eval_pass_output_enabled",
    "live_eval_pass_threshold",
    "live_eval_show_posterior",
    "live_eval_target_rate",
    "live_eval_verbose",
    "make_eval_runs_fixture",
    "pytest_addoption",
    "pytest_configure",
    "record_live_eval_posterior",
    # suite
    "bind_eval_runs_fixture",
    "register_live_eval_tests",
]
