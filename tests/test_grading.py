"""Unit tests for `binom_eval.grading` (Bayesian verdict + rollups).

Covers the Beta-binomial core (`_betainc`, `posterior_pass_prob`,
`_verdict`, `eval_passed`), the adaptive trial driver (`next_batch_size`,
`run_eval_adaptive` and the checks feeding them), and the rollups per-skill
suites grade with (`trial_outcomes`, `trial_outcomes_passed`,
`trial_outcomes_failure_message`, `failing_assertions`, `trigger_pass_counts`). `binom_eval` is
skill-independent, so this logic is tested once here rather than duplicated
per skill.

Expected numbers below pin the mechanics against a fixed representative
`TARGET` of 2/3 (deliberately independent of the shipped default, so a
default retune cannot break these unit tests), with the band (e^-2, 1 - e^-2),
the prior Beta(1, 1), and `BATCH_MAX` of 3.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest

import binom_eval
from binom_eval import (
    BATCH_MAX,
    FAILURE_SECTION_MAX_CHARS,
    FAIL_THRESHOLD,
    PASS_THRESHOLD,
    AssertionFailure,
    BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION,
    BEFORE_AFTER_PROMPT_INSTRUCTION,
    EvalRun,
    TrialFailure,
    _check_failures,
    _eval_checks,
    _no_other_skill_check,
    _trigger_check,
    assert_check,
    assert_handler_coverage,
    eval_passed,
    evaluate_check,
    expand_eval_item,
    expand_evals,
    failing_assertions,
    graded_runs,
    load_evals,
    max_target_at_pass_threshold,
    next_batch_size,
    posterior_pass_prob,
    trial_outcomes,
    trial_outcomes_failure_message,
    trial_outcomes_passed,
    trial_outcomes_posterior_summary,
    trial_outcomes_verbose_message,
    trigger_pass_counts,
)
from binom_eval.driver import (
    _fail_is_fixed,
    _passes_per_check,
    _stop_batch,
    _undetermined_shortfalls,
)
from binom_eval.grading import Verdict, _betainc, _resolve_shortfall, _verdict
from binom_eval.posterior import pass_unreachable

TARGET = 2.0 / 3.0


def _runs(*passed: bool) -> list[EvalRun]:
    """Trials whose `skill_invoked` flag stands in for pass/fail."""
    return [
        EvalRun(eval_id="t", prompt="", skill_invoked=p, assistant_text="")
        for p in passed
    ]


def _errored_run() -> EvalRun:
    """A trial that never produced a gradable result (see EvalRun.errored)."""
    return EvalRun(
        eval_id="t",
        prompt="",
        skill_invoked=False,
        assistant_text="",
        errored=True,
        error="API Error: 500",
    )


def _skill_check(run: EvalRun) -> None:
    if not run.skill_invoked:
        raise AssertionFailure("miss")


class TestBetainc:
    """The regularized incomplete beta -- the Beta CDF underneath everything."""

    # Beta(1, 1) is uniform, so its CDF at x is x.
    @pytest.mark.parametrize("x", [0.0, 0.3, 0.5, 0.864, 1.0])
    def test_uniform_cdf_is_identity(self, x: float) -> None:
        assert _betainc(x, 1.0, 1.0) == pytest.approx(x, abs=1e-9)

    def test_clamps_outside_unit_interval(self) -> None:
        assert _betainc(-0.1, 2.0, 3.0) == 0.0
        assert _betainc(1.5, 2.0, 3.0) == 1.0

    def test_matches_closed_form_for_small_beta(self) -> None:
        # For Beta(1, b), P(θ ≤ x) = 1 - (1 - x)**b.
        assert _betainc(0.5, 1.0, 3.0) == pytest.approx(1 - 0.5**3, abs=1e-9)


class TestPosteriorPassProb:
    """p_good = P(θ ≥ target) under the Beta(1,1) posterior."""

    def test_no_trials_is_prior_mass_above_target(self) -> None:
        # Beta(1, 1): P(θ ≥ t) = 1 - t.
        assert posterior_pass_prob(0, 0, TARGET) == pytest.approx(
            1 - TARGET, abs=1e-9
        )

    def test_rises_with_more_passes(self) -> None:
        assert (
            posterior_pass_prob(1, 1, TARGET)
            < posterior_pass_prob(3, 3, TARGET)
            < posterior_pass_prob(6, 6, TARGET)
        )

    def test_falls_with_more_failures(self) -> None:
        assert (
            posterior_pass_prob(0, 1, TARGET)
            > posterior_pass_prob(0, 3, TARGET)
            > posterior_pass_prob(0, 6, TARGET)
        )


class TestVerdict:
    """The band that drives early stopping."""

    def test_undetermined_before_any_trials(self) -> None:
        assert _verdict(0, 0, TARGET) == Verdict.UNDETERMINED

    def test_pass_once_above_high_edge(self) -> None:
        # 6 clean passes clears PASS_THRESHOLD at target 2/3.
        assert _verdict(6, 6, TARGET) == Verdict.PASS
        assert posterior_pass_prob(6, 6, TARGET) > PASS_THRESHOLD

    def test_fail_once_below_low_edge(self) -> None:
        # 2 clean failures drops below FAIL_THRESHOLD at target 2/3.
        assert _verdict(0, 2, TARGET) == Verdict.FAIL
        assert posterior_pass_prob(0, 2, TARGET) < FAIL_THRESHOLD

    def test_custom_pass_threshold_tightens_the_band(self) -> None:
        # At default threshold 6/6 is PASS; a tighter band keeps it open.
        tight = 0.99
        assert (
            _verdict(6, 6, TARGET, pass_threshold=tight)
            == Verdict.UNDETERMINED
        )


class TestEvalPassed:
    """The final grade: posterior must clear pass_threshold."""

    def test_passes_when_posterior_clears_pass_threshold(self) -> None:
        assert eval_passed(6, 6, TARGET) is True  # p_good ~0.94

    def test_fails_when_posterior_does_not_clear_pass_threshold(self) -> None:
        assert eval_passed(2, 3, TARGET) is False
        assert eval_passed(4, 6, TARGET) is False

    def test_custom_pass_threshold_tightens_the_grade(self) -> None:
        # 6/6 passes the default bar but not a much tighter one.
        assert eval_passed(6, 6, TARGET) is True
        assert eval_passed(6, 6, TARGET, pass_threshold=0.99) is False


class TestTriggerCheck:
    def test_passes_when_skill_invoked(self) -> None:
        _trigger_check(_runs(True)[0])  # should not raise

    def test_raises_when_skill_not_invoked(self) -> None:
        with pytest.raises(AssertionError, match="skill was not invoked"):
            _trigger_check(_runs(False)[0])


class TestTrialOutcomes:
    def test_records_pass_and_fail_per_trial(self) -> None:
        def check(run: EvalRun) -> None:
            if not run.skill_invoked:
                raise AssertionFailure("miss")

        outcomes = trial_outcomes(_runs(True, False), check)
        assert outcomes[0] == (0, None)
        assert outcomes[1][0] == 1
        assert outcomes[1][1] == TrialFailure("miss")

    def test_captures_assertion_failure_sections(self) -> None:
        def check(run: EvalRun) -> None:
            raise AssertionFailure(
                "structured miss",
                sections=(("Input", "before"), ("Output", run.assistant_text)),
            )

        outcomes = trial_outcomes(
            [EvalRun(eval_id="t", prompt="", skill_invoked=True, assistant_text="after")],
            check,
        )
        assert outcomes[0][1] == TrialFailure(
            "structured miss",
            sections=(("Input", "before"), ("Output", "after")),
        )


class TestErroredRunExclusion:
    """Errored trials never count in a posterior, for or against the skill."""

    def test_graded_runs_drops_errored(self) -> None:
        runs = _runs(True, False) + [_errored_run()]
        graded = graded_runs(runs)
        assert len(graded) == 2
        assert all(not r.errored for r in graded)

    def test_trial_outcomes_skips_errored_with_original_indices(self) -> None:
        runs = [_runs(True)[0], _errored_run(), _runs(False)[0]]
        outcomes = trial_outcomes(runs, _skill_check)
        assert [idx for idx, _ in outcomes] == [0, 2]
        assert outcomes[0][1] is None
        assert outcomes[1][1] == TrialFailure("miss")

    def test_errored_trials_do_not_fail_lock_the_verdict(self) -> None:
        # Three errored trials would previously read as three behavioral
        # failures and FAIL-lock the eval; now they carry no evidence, so
        # the verdict is still open and the opening batch (1: a single
        # behavioral failure could settle it) fires.
        runs = [_errored_run(), _errored_run(), _errored_run()]
        assert next_batch_size(runs, [_skill_check], 21, TARGET) == 1

    def test_errored_trials_do_not_count_as_passes(self) -> None:
        # 4/5 graded passes plus two errored trials must grade exactly like
        # the 4/5 alone (shortfall 4, uncapped), not like 6/7 passes.
        runs = _runs(True, True, True, True, False) + [
            _errored_run(),
            _errored_run(),
        ]
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, batch_max=99) == 4
        )

    def test_errored_trials_still_spend_the_budget(self) -> None:
        # 4/5 graded with budget 9: 4 trials remain and PASS is reachable.
        # An errored sixth trial spends one, leaving 3 -- too few to reach PASS.
        graded = _runs(True, True, True, True, False)
        assert next_batch_size(graded, [_skill_check], 9, TARGET, batch_max=99) == 4
        runs = graded + [_errored_run()]
        assert next_batch_size(runs, [_skill_check], 9, TARGET) == 0

    def test_failing_assertions_counts_only_graded_trials(self) -> None:
        # 6/6 graded passes clears the bar; the errored trials must not be
        # read as failures that drag p_good below pass_threshold.
        runs = _runs(*([True] * 6)) + [_errored_run(), _errored_run()]
        handlers = {"skill": _skill_check}
        assertions = [{"id": "skill"}]
        assert failing_assertions(runs, assertions, handlers, TARGET) == []

    def test_trigger_pass_counts_excludes_errored(self) -> None:
        runs = {"a": _runs(True, False, True) + [_errored_run()]}
        evals = [{"id": "a", "should_trigger": True}]
        assert trigger_pass_counts(runs, evals) == [("a", 2, 3)]

    def test_failure_message_notes_when_every_trial_errored(self) -> None:
        outcomes = trial_outcomes(
            [_errored_run(), _errored_run()], _skill_check
        )
        assert outcomes == []
        message = trial_outcomes_failure_message(outcomes, TARGET, "x")
        assert "0/0 trials passed" in message
        assert "every trial errored" in message


class TestTrialOutcomesGrading:
    def test_passes_when_posterior_clears_bar(self) -> None:
        # 6 of 6 passes -> p_good ~0.94, clears PASS_THRESHOLD.
        outcomes = [(i, None) for i in range(6)]
        assert trial_outcomes_passed(outcomes, TARGET), (
            trial_outcomes_failure_message(outcomes, TARGET, "x")
        )

    def test_fails_when_posterior_below_bar(self) -> None:
        outcomes = [
            (0, None),
            (1, TrialFailure("bad")),
            (2, TrialFailure("bad")),
        ]
        with pytest.raises(AssertionError, match=r"1/3 trials passed"):
            assert trial_outcomes_passed(outcomes, TARGET), (
                trial_outcomes_failure_message(outcomes, TARGET, "x")
            )

    def test_failure_message_reports_p_good(self) -> None:
        outcomes = [(0, TrialFailure("bad")), (1, TrialFailure("bad"))]
        with pytest.raises(
            AssertionError, match=r"P\(θ ≥ 0\.667 \| k=0, n=2\)"
        ):
            assert trial_outcomes_passed(outcomes, TARGET), (
                trial_outcomes_failure_message(outcomes, TARGET, "x")
            )

    def test_failure_message_reports_custom_pass_threshold(self) -> None:
        outcomes = [(0, TrialFailure("bad")), (1, TrialFailure("bad"))]
        message = trial_outcomes_failure_message(
            outcomes, TARGET, "x", pass_threshold=0.5
        )
        assert "(need p_good > 0.500)" in message

    def test_posterior_summary_reports_rate_and_counts(self) -> None:
        outcomes = [(0, None), (1, None), (2, None)]
        summary = trial_outcomes_posterior_summary(
            outcomes, TARGET, "demo::check"
        )
        assert summary.startswith(
            "demo::check: 3/3 trials passed; "
            "P(θ ≥ 0.667 | k=3, n=3) = "
        )
        p_part = summary.split("; ", maxsplit=1)[1]
        p_good = float(p_part.split("; ", maxsplit=1)[0].rsplit("= ", 1)[-1])
        assert p_good == pytest.approx(
            posterior_pass_prob(3, 3, TARGET), abs=1e-3
        )
        assert "max θ₀ (pass@τ=" in summary
        assert "implied δ" not in summary  # shown in the per-eval k/n bar

    def test_posterior_summary_counts_only_clean_trials(self) -> None:
        outcomes = [
            (0, None),
            (1, TrialFailure("bad")),
            (2, None),
        ]
        summary = trial_outcomes_posterior_summary(
            outcomes, TARGET, "demo::check"
        )
        assert summary.startswith(
            "demo::check: 2/3 trials passed; "
            "P(θ ≥ 0.667 | k=2, n=3) = "
        )

    def test_posterior_summary_handles_no_trials(self) -> None:
        summary = trial_outcomes_posterior_summary([], TARGET, "empty")
        assert summary.startswith(
            "empty: 0/0 trials passed; P(θ ≥ 0.667 | k=0, n=0) = "
        )
        assert "max θ₀ (pass@τ=" in summary

    def test_max_target_at_pass_threshold_matches_verdict_edge(self) -> None:
        # 6/6 at target 2/3 clears the default PASS edge; max θ₀ should
        # sit at or above that target.
        max_target = max_target_at_pass_threshold(6, 6, PASS_THRESHOLD)
        assert max_target >= TARGET
        assert (
            posterior_pass_prob(6, 6, max_target)
            > PASS_THRESHOLD
        )
        assert posterior_pass_prob(6, 6, max_target + 1e-6) <= PASS_THRESHOLD

    def test_max_target_shrinks_with_all_fail_streak(self) -> None:
        clean = max_target_at_pass_threshold(3, 3, PASS_THRESHOLD)
        failed = max_target_at_pass_threshold(0, 6, PASS_THRESHOLD)
        assert clean > failed
        assert posterior_pass_prob(0, 6, failed) > PASS_THRESHOLD
        assert posterior_pass_prob(0, 6, failed + 1e-6) <= PASS_THRESHOLD

    def test_failure_message_renders_structured_sections(self) -> None:
        outcomes = [
            (
                0,
                TrialFailure(
                    "isCacheStale not in output",
                    sections=(
                        ("Input", "export function isCacheStale() {}"),
                        ("Output", "export function hasCacheExpired() {}"),
                    ),
                ),
            )
        ]
        message = trial_outcomes_failure_message(outcomes, TARGET, "demo::check")
        assert "trial 0: isCacheStale not in output" in message
        assert "Input:" in message
        assert "export function isCacheStale() {}" in message
        assert "Output:" in message
        assert "export function hasCacheExpired() {}" in message

    @staticmethod
    def _long_body_outcomes(body: str) -> list[tuple[int, TrialFailure]]:
        return [(0, TrialFailure("miss", sections=(("Output", body),)))]

    def test_failure_message_truncates_long_sections_by_default(self) -> None:
        body = "x" * (FAILURE_SECTION_MAX_CHARS + 500)
        message = trial_outcomes_failure_message(
            self._long_body_outcomes(body), TARGET, "demo::check"
        )
        assert "... (500 chars truncated)" in message
        assert body not in message

    def test_failure_message_honors_max_chars_override(self) -> None:
        body = "x" * (FAILURE_SECTION_MAX_CHARS + 500)
        message = trial_outcomes_failure_message(
            self._long_body_outcomes(body),
            TARGET,
            "demo::check",
            max_chars=len(body),
        )
        assert body in message
        assert "chars truncated" not in message

    def test_failure_message_zero_max_chars_disables_truncation(self) -> None:
        body = "x" * (FAILURE_SECTION_MAX_CHARS + 500)
        message = trial_outcomes_failure_message(
            self._long_body_outcomes(body), TARGET, "demo::check", max_chars=0
        )
        assert body in message
        assert "chars truncated" not in message


class TestTrialOutcomesVerboseMessage:
    def test_lists_every_trial_with_assert_check_sections(self) -> None:
        runs = [
            EvalRun(
                eval_id="t",
                prompt="",
                skill_invoked=True,
                assistant_text="```\nexample-marker\n```",
            ),
        ]

        def check(run: EvalRun) -> None:
            blocks = [run.assistant_text]
            sections = (
                ("Expected marker", "example-marker"),
                ("Code blocks", blocks[0]),
            )
            assert_check(True, "missing marker", sections=sections)

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs,
            outcomes,
            check,
            TARGET,
            "demo::check",
            pass_threshold=PASS_THRESHOLD,
        )
        assert "Trials:" in message
        assert "trial 0: passed" in message
        assert "Expected marker:" in message
        assert "example-marker" in message
        assert "Code blocks:" in message
        assert "need >= 0.5" not in message
        assert "Failing trials:" not in message
        assert "max θ₀ (pass@τ=" in message

    def test_renders_failing_trials_like_failure_message(self) -> None:
        runs = _runs(True, False)

        def check(run: EvalRun) -> None:
            assert_check(run.skill_invoked, "miss")

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check"
        )
        assert "trial 1: miss" in message

    def test_notes_when_every_trial_errored(self) -> None:
        runs = [_errored_run(), _errored_run()]

        def check(run: EvalRun) -> None:
            assert_check(run.skill_invoked, "miss")

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check"
        )
        assert "0/0 trials passed" in message
        assert "(no gradable trials: every trial errored)" in message

    def test_skips_errored_trials_but_keeps_original_indices(self) -> None:
        runs = [_runs(True)[0], _errored_run(), _runs(False)[0]]

        def check(run: EvalRun) -> None:
            assert_check(run.skill_invoked, "miss")

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check"
        )
        assert "trial 0: passed" in message
        assert "trial 2: miss" in message
        assert "trial 1:" not in message

    def test_passing_trial_without_handler_sections_shows_reply_and_tools(
        self,
    ) -> None:
        runs = [
            EvalRun(
                eval_id="t",
                prompt="",
                skill_invoked=True,
                assistant_text="hello",
                tool_uses=[{"name": "Read"}],
            ),
        ]

        def check(run: EvalRun) -> None:
            return None

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check"
        )
        assert "Assistant reply:" in message
        assert "Tool uses:" in message

    def test_passing_trial_without_tool_uses_omits_tool_section(self) -> None:
        runs = [
            EvalRun(
                eval_id="t",
                prompt="",
                skill_invoked=True,
                assistant_text="hello",
            ),
        ]

        def check(run: EvalRun) -> None:
            return None

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check"
        )
        assert "Assistant reply:" in message
        assert "Tool uses:" not in message

    def test_truncates_long_section_bodies(self) -> None:
        runs = _runs(True)

        def check(run: EvalRun) -> None:
            assert_check(True, "nope", sections=(("Body", "x" * 2000),))

        outcomes = trial_outcomes(runs, check)
        message = trial_outcomes_verbose_message(
            runs, outcomes, check, TARGET, "demo::check", max_chars=10
        )
        assert "chars truncated" in message


class TestAssertCheck:
    def test_evaluate_check_returns_handler_sections_on_pass(self) -> None:
        run = EvalRun(
            eval_id="t",
            prompt="",
            skill_invoked=True,
            assistant_text="before and after",
        )

        def check(r: EvalRun) -> None:
            assert_check(
                True,
                "nope",
                sections=(
                    ("Input", "before"),
                    ("Output", r.assistant_text),
                ),
            )

        passed, detail = evaluate_check(run, check)
        assert passed is True
        assert detail.summary == "passed"
        assert detail.sections == (
            ("Input", "before"),
            ("Output", "before and after"),
        )


class TestFailingAssertions:
    """Per-eval rollup of which assertions failed the posterior bar."""

    @staticmethod
    def _skill(run: EvalRun) -> None:
        if not run.skill_invoked:
            raise AssertionFailure("skill")

    @staticmethod
    def _text(run: EvalRun) -> None:
        if not run.assistant_text:
            raise AssertionFailure("text")

    def _handlers(self) -> dict:
        return {"a": self._skill, "b": self._text}

    def test_empty_when_all_clear_bar(self) -> None:
        runs = _runs(*([True] * 6))  # 6/6 -> p_good ~0.94
        assertions = [{"id": "a"}]
        assert (
            failing_assertions(runs, assertions, self._handlers(), TARGET)
            == []
        )

    def test_custom_pass_threshold_changes_which_assertions_fail(self) -> None:
        # 3/3 invocations: p_good(3, 3, TARGET) ~= 0.8025 at TARGET = 2/3,
        # below the default PASS_THRESHOLD (~0.8647) but above a looser 0.7.
        runs = _runs(True, True, True)
        assertions = [{"id": "a"}]
        handlers = self._handlers()
        assert failing_assertions(runs, assertions, handlers, TARGET) != []
        assert (
            failing_assertions(
                runs, assertions, handlers, TARGET, pass_threshold=0.7
            )
            == []
        )

    def test_reports_id_counts_and_p_good_below_bar(self) -> None:
        runs = _runs(True, False, False)  # 1/3 invoked the skill
        assertions = [{"id": "a"}]
        result = failing_assertions(runs, assertions, self._handlers(), TARGET)
        assert len(result) == 1
        aid, passes, trials, p_good = result[0]
        assert (aid, passes, trials) == ("a", 1, 3)
        assert p_good < 0.5

    def test_raises_on_assertion_without_a_handler(self) -> None:
        # Coverage is validated at load time; reaching grading with a
        # handlerless assertion is a bug, so it hard-fails rather than skips.
        runs = _runs(False, False)
        assertions = [{"id": "missing"}, {"id": "a"}]
        with pytest.raises(KeyError, match="missing"):
            failing_assertions(runs, assertions, self._handlers(), TARGET)

    def test_collects_every_failing_assertion(self) -> None:
        # All runs miss skill (a) and have empty text (b): both fail the bar.
        runs = _runs(False, False)
        assertions = [{"id": "a"}, {"id": "b"}]
        result = failing_assertions(runs, assertions, self._handlers(), TARGET)
        assert [aid for aid, *_ in result] == ["a", "b"]


class TestAssertHandlerCoverage:
    """Load-time guard that every assertion has a registered handler."""

    @staticmethod
    def _handlers() -> dict:
        return {"a": lambda _r: None, "b": lambda _r: None}

    def test_passes_when_every_assertion_is_handled(self) -> None:
        evals = [{"id": "e1", "assertions": [{"id": "a"}, {"id": "b"}]}]
        assert_handler_coverage(evals, self._handlers())  # no raise

    def test_tolerates_eval_without_assertions(self) -> None:
        evals = [{"id": "e1", "should_trigger": True}]
        assert_handler_coverage(evals, self._handlers())  # no raise

    def test_raises_listing_every_gap(self) -> None:
        evals = [
            {"id": "e1", "assertions": [{"id": "a"}, {"id": "x"}]},
            {"id": "e2", "assertions": [{"id": "y"}]},
        ]
        with pytest.raises(KeyError) as exc:
            assert_handler_coverage(evals, self._handlers())
        message = str(exc.value)
        assert "e1::x" in message
        assert "e2::y" in message
        assert "e1::a" not in message


class TestLoadEvals:
    """Reading an evals.json, with an optional load-time coverage check."""

    @staticmethod
    def _write(tmp_path: Path, payload: dict) -> Path:
        path = tmp_path / "evals.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_returns_evals_without_checking_handlers_when_omitted(
        self, tmp_path: Path
    ) -> None:
        # With no handlers passed, the unhandled assertion is not validated.
        path = self._write(
            tmp_path, {"evals": [{"id": "e1", "assertions": [{"id": "a"}]}]}
        )
        assert load_evals(path) == [
            {"id": "e1", "assertions": [{"id": "a"}]}
        ]

    def test_returns_evals_when_handlers_cover_every_assertion(
        self, tmp_path: Path
    ) -> None:
        path = self._write(
            tmp_path, {"evals": [{"id": "e1", "assertions": [{"id": "a"}]}]}
        )
        evals = load_evals(path, {"a": lambda _r: None})
        assert [ev["id"] for ev in evals] == ["e1"]

    def test_raises_when_an_assertion_lacks_a_handler(
        self, tmp_path: Path
    ) -> None:
        path = self._write(
            tmp_path,
            {"evals": [{"id": "e1", "assertions": [{"id": "missing"}]}]},
        )
        with pytest.raises(KeyError, match="e1::missing"):
            load_evals(path, {"a": lambda _r: None})


class TestEvalChecks:
    def test_collects_assertion_handlers(self) -> None:
        handlers = {"a": lambda _r: None, "b": lambda _r: None}
        item = {"assertions": [{"id": "a"}, {"id": "b"}]}
        assert _eval_checks(item, handlers) == [handlers["a"], handlers["b"]]

    def test_appends_trigger_check_when_should_trigger(self) -> None:
        item = {"assertions": [], "should_trigger": True}
        assert len(_eval_checks(item, {})) == 1

    def test_skips_unregistered_assertion_ids(self) -> None:
        item = {"assertions": [{"id": "missing"}]}
        assert _eval_checks(item, {}) == []

    def test_appends_no_other_skill_check_when_skill_name_given(self) -> None:
        item = {"assertions": [], "should_trigger": True}
        checks = _eval_checks(item, {}, skill_name="my-skill")
        assert len(checks) == 2  # trigger + no-other-skill

    def test_no_other_skill_check_omitted_when_skill_name_absent(self) -> None:
        item = {"assertions": [], "should_trigger": True}
        assert len(_eval_checks(item, {})) == 1  # trigger only, no skill_name



class TestNoOtherSkillCheck:
    """_no_other_skill_check raises when any other skill fires."""

    @staticmethod
    def _run(tool_uses: list) -> EvalRun:
        return EvalRun(
            eval_id="t", prompt="", skill_invoked=True,
            assistant_text="", tool_uses=tool_uses,
        )

    def test_passes_when_no_tool_uses(self) -> None:
        _no_other_skill_check("my-skill")(self._run([]))

    def test_passes_when_only_target_skill_tool_used(self) -> None:
        block = {"type": "tool_use", "name": "Skill", "input": {"skill": "my-skill"}}
        _no_other_skill_check("my-skill")(self._run([block]))

    def test_fails_when_other_skill_tool_used(self) -> None:
        block = {"type": "tool_use", "name": "Skill", "input": {"skill": "other-skill"}}
        with pytest.raises(AssertionFailure, match="other-skill"):
            _no_other_skill_check("my-skill")(self._run([block]))

    def test_fails_when_other_skill_read_via_skill_md(self) -> None:
        block = {
            "type": "tool_use",
            "name": "Read",
            "input": {"path": "/repo/other-skill/SKILL.md"},
        }
        with pytest.raises(AssertionFailure, match="other-skill"):
            _no_other_skill_check("my-skill")(self._run([block]))

    def test_passes_when_target_skill_read_via_skill_md(self) -> None:
        block = {
            "type": "tool_use",
            "name": "Read",
            "input": {"path": "/repo/my-skill/SKILL.md"},
        }
        _no_other_skill_check("my-skill")(self._run([block]))

    def test_passes_when_read_targets_unrelated_file(self) -> None:
        block = {
            "type": "tool_use",
            "name": "Read",
            "input": {"path": "/repo/my-skill/README.md"},
        }
        _no_other_skill_check("my-skill")(self._run([block]))

    def test_failure_message_names_the_other_skill(self) -> None:
        block = {"type": "tool_use", "name": "Skill", "input": {"skill": "intruder"}}
        with pytest.raises(AssertionFailure) as exc_info:
            _no_other_skill_check("my-skill")(self._run([block]))
        assert "intruder" in str(exc_info.value)

    def test_failure_includes_tool_uses_section(self) -> None:
        block = {"type": "tool_use", "name": "Skill", "input": {"skill": "intruder"}}
        with pytest.raises(AssertionFailure) as exc_info:
            _no_other_skill_check("my-skill")(self._run([block]))
        labels = [label for label, _ in exc_info.value.sections]
        assert "Tool uses" in labels


class TestCheckFailures:
    def test_counts_failing_runs(self) -> None:
        assert _check_failures(_runs(True, False, False), _skill_check) == 2

    def test_counts_zero_when_all_pass(self) -> None:
        assert _check_failures(_runs(True, True), _skill_check) == 0


class TestResolveShortfall:
    """The per-check optimistic shortfall that feeds `next_batch_size`.

    Returns the fewest further trials that could settle one undetermined
    check -- the shorter of a clean all-pass streak (clears PASS_THRESHOLD)
    and a clean all-fail streak (drops below FAIL_THRESHOLD) -- falling back
    to the remaining budget when neither resolves in time. Target 2/3.
    """

    def test_takes_pass_route_when_a_passing_streak_settles_sooner(self) -> None:
        # From 5/6, a 3-pass streak clears the bar before any fail streak
        # (which would need 4) could, so the pass route drives the result.
        assert _resolve_shortfall(5, 6, TARGET, 16) == 3

    def test_takes_fail_route_when_a_failing_streak_settles_sooner(self) -> None:
        # From 2/4, a single further failure already drops below the floor,
        # while an all-pass streak would need far more; the fail route wins.
        assert _resolve_shortfall(2, 4, TARGET, 16) == 1

    def test_falls_back_to_remaining_when_neither_streak_settles(self) -> None:
        # From 3/5 with only 2 trials left, neither a 2-pass nor a 2-fail
        # streak clears the band, so it yields the whole remaining budget.
        assert _resolve_shortfall(3, 5, TARGET, 2) == 2


class TestNextBatchSize:
    """The adaptive batch sizing that drives `run_eval_adaptive`.

    A run "passes" `_skill_check` when `skill_invoked` is True. The result is
    0 once the eval verdict is fixed (every check PASS-locked, or any check
    FAIL-locked, or the budget spent), else the optimistic batch -- the
    largest per-undetermined-check shortfall, capped at `batch_max` (default
    `BATCH_MAX`, no floor) and by the remaining budget. Numbers assume target 2/3.
    """

    def test_first_batch_is_the_shortfall_not_a_floor(self) -> None:
        # From scratch a single failure could FAIL-lock, so the optimistic
        # shortfall is 1 and no floor inflates it.
        assert next_batch_size([], [_skill_check], 21, TARGET) == 1

    def test_zero_once_pass_locked(self) -> None:
        runs = _runs(*([True] * 6))  # p_good > PASS_THRESHOLD
        assert next_batch_size(runs, [_skill_check], 21, TARGET) == 0

    def test_zero_once_fail_locked(self) -> None:
        runs = _runs(False, False, False)  # p_good < FAIL_THRESHOLD
        assert next_batch_size(runs, [_skill_check], 21, TARGET) == 0

    def test_zero_when_budget_exhausted(self) -> None:
        runs = _runs(*([True] * 13 + [False] * 8))  # 21 runs, still undetermined
        assert next_batch_size(runs, [_skill_check], 21, TARGET) == 0

    def test_no_checks_runs_nothing(self) -> None:
        assert next_batch_size(_runs(False, False), [], 21, TARGET) == 0

    def test_caps_large_shortfall_at_batch_max(self) -> None:
        # 4 of 5 passes: undetermined, optimistic shortfall is 4 (> cap of 3).
        runs = _runs(True, True, True, True, False)
        assert next_batch_size(runs, [_skill_check], 21, TARGET) == BATCH_MAX

    def test_custom_batch_max_below_default(self) -> None:
        assert next_batch_size([], [_skill_check], 21, TARGET, batch_max=1) == 1

    def test_custom_batch_max_above_default_allows_full_shortfall(self) -> None:
        runs = _runs(True, True, True, True, False)  # shortfall 4
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, batch_max=5) == 4
        )

    def test_small_shortfall_is_not_floored(self) -> None:
        # Find a state whose shortfall is < BATCH_MAX and check it is returned.
        for passes in range(0, 20):
            for fails in range(0, 20 - passes):
                runs = _runs(*([True] * passes + [False] * fails))
                if len(runs) >= 21 or not runs:
                    continue
                size = next_batch_size(runs, [_skill_check], 21, TARGET)
                if 0 < size < BATCH_MAX and 21 - len(runs) > size:
                    # Uncapped, it asks for exactly this many.
                    assert next_batch_size(
                        runs, [_skill_check], 21, TARGET, batch_max=99
                    ) == size
                    return
        raise AssertionError("no state with a sub-cap shortfall found")

    def test_caps_batch_at_remaining_budget(self) -> None:
        # 4/5 is undetermined; the optimistic shortfall (4) is exactly the
        # remaining budget, so the uncapped batch equals it.
        runs = _runs(True, True, True, True, False)
        assert next_batch_size(runs, [_skill_check], 9, TARGET, batch_max=99) == 4

    def test_takes_largest_shortfall_across_checks(self) -> None:
        def check_text(run: EvalRun) -> None:
            if not run.assistant_text:
                raise AssertionFailure("text")

        # skill_invoked: 4/5 (shortfall 4); assistant_text: 3/5 (shortfall 2).
        # Both undetermined; the larger shortfall drives the batch.
        runs = [
            EvalRun(eval_id="t", prompt="", skill_invoked=inv, assistant_text=t)
            for inv, t in zip(
                [True, True, True, True, False], ["x", "x", "x", "", ""]
            )
        ]
        assert (
            next_batch_size(
                runs, [_skill_check, check_text], 21, TARGET, batch_max=99
            )
            == 4
        )

    def test_keeps_running_until_min_trials_even_when_pass_locked(self) -> None:
        runs = _runs(*([True] * 6))  # p_good > PASS_THRESHOLD
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, min_trials=10)
            == 4
        )

    def test_keeps_running_until_min_trials_even_when_fail_locked(self) -> None:
        runs = _runs(False, False, False)  # p_good < FAIL_THRESHOLD
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, min_trials=5)
            == 2
        )

    def test_min_trials_caps_at_remaining_budget(self) -> None:
        runs = _runs(*([True] * 19))
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, min_trials=25)
            == 2
        )

    def test_min_trials_zero_preserves_pass_locked_stop(self) -> None:
        runs = _runs(*([True] * 6))
        assert (
            next_batch_size(runs, [_skill_check], 21, TARGET, min_trials=0)
            == 0
        )

    def test_small_min_trials_does_not_shrink_the_opening_batch(self) -> None:
        unconstrained = next_batch_size([], [_skill_check], 21, TARGET)
        assert (
            next_batch_size([], [_skill_check], 21, TARGET, min_trials=1)
            == unconstrained
        )

    def test_fail_locked_check_short_circuits_others(self) -> None:
        def check_text(run: EvalRun) -> None:
            if not run.assistant_text:
                raise AssertionFailure("text")

        # skill_invoked 4/5 (undetermined) but assistant_text 0/5 (FAIL-locked):
        # the eval already fails, so no further trials are run.
        runs = [
            EvalRun(eval_id="t", prompt="", skill_invoked=inv, assistant_text="")
            for inv in [True, True, True, True, False]
        ]
        assert next_batch_size(runs, [_skill_check, check_text], 21, TARGET) == 0


class TestStopBatch:
    """The batch size that stands in for "stop" while the floor is unmet."""

    def test_runs_up_to_the_floor_when_below_it(self) -> None:
        assert _stop_batch(4, 10, 20) == 6

    def test_stops_when_exactly_at_the_floor(self) -> None:
        assert _stop_batch(10, 10, 20) == 0

    def test_runs_one_trial_when_one_below_the_floor(self) -> None:
        assert _stop_batch(9, 10, 20) == 1

    def test_stops_when_above_the_floor(self) -> None:
        assert _stop_batch(11, 10, 20) == 0

    def test_caps_the_catch_up_at_the_remaining_budget(self) -> None:
        assert _stop_batch(4, 10, 2) == 2

    def test_does_not_cap_the_catch_up_when_budget_covers_it(self) -> None:
        assert _stop_batch(4, 10, 6) == 6

    def test_zero_floor_never_postpones_the_stop(self) -> None:
        assert _stop_batch(0, 0, 20) == 0


class TestFailIsFixed:
    """A check fixes the eval as FAIL by a locked posterior or unreachable PASS.

    Target 2/3, default PASS_THRESHOLD unless stated.
    """

    def test_fixed_when_posterior_is_fail_locked_with_pass_still_reachable(
        self,
    ) -> None:
        # 0/3 is FAIL-locked, yet 18 more trials could still reach PASS.
        assert _verdict(0, 3, TARGET) is Verdict.FAIL
        assert not pass_unreachable(0, 3, 18, TARGET)
        assert _fail_is_fixed(0, 3, TARGET, 18, PASS_THRESHOLD)

    def test_fixed_when_pass_is_unreachable_with_posterior_undetermined(
        self,
    ) -> None:
        # 2/4 is inside the band, but 4 more trials cannot clear PASS.
        assert _verdict(2, 4, TARGET) is Verdict.UNDETERMINED
        assert _fail_is_fixed(2, 4, TARGET, 4, PASS_THRESHOLD)

    def test_not_fixed_when_undetermined_and_pass_still_reachable(self) -> None:
        # Same 2/4 history, but 14 more trials leave room to recover.
        assert not _fail_is_fixed(2, 4, TARGET, 14, PASS_THRESHOLD)

    def test_not_fixed_when_pass_locked(self) -> None:
        assert _verdict(6, 6, TARGET) is Verdict.PASS
        assert not _fail_is_fixed(6, 6, TARGET, 15, PASS_THRESHOLD)


class TestPassesPerCheck:
    """Passing-trial count per check over the graded runs."""

    def test_counts_passes_for_each_check_separately(self) -> None:
        def check_text(run: EvalRun) -> None:
            if not run.assistant_text:
                raise AssertionFailure("text")

        runs = [
            EvalRun(eval_id="t", prompt="", skill_invoked=inv, assistant_text=t)
            for inv, t in zip([True, True, True, False], ["x", "", "", ""])
        ]
        assert _passes_per_check(runs, [_skill_check, check_text]) == [3, 1]

    def test_no_checks_yields_no_counts(self) -> None:
        assert _passes_per_check(_runs(True, False), []) == []

    def test_no_runs_yields_zero_passes(self) -> None:
        assert _passes_per_check([], [_skill_check]) == [0]

    def test_errored_runs_are_excluded_from_the_graded_total(self) -> None:
        # An errored run left in the list would be graded as a failure, so
        # the count over the graded runs must stay 3.
        graded = graded_runs(_runs(True, True, True) + [_errored_run()])
        assert _passes_per_check(graded, [_skill_check]) == [3]


class TestUndeterminedShortfalls:
    """Shortfalls are reported only for checks whose verdict is undetermined.

    Target 2/3; `trials` is passed directly with a remaining budget of 16.
    """

    def test_includes_an_undetermined_check(self) -> None:
        assert _undetermined_shortfalls([4], 5, TARGET, 16, PASS_THRESHOLD) == [4]

    def test_excludes_a_pass_locked_check(self) -> None:
        assert _verdict(6, 6, TARGET) is Verdict.PASS
        assert _undetermined_shortfalls([6], 6, TARGET, 15, PASS_THRESHOLD) == []

    def test_excludes_a_fail_locked_check(self) -> None:
        assert _verdict(0, 3, TARGET) is Verdict.FAIL
        assert _undetermined_shortfalls([0], 3, TARGET, 18, PASS_THRESHOLD) == []

    def test_keeps_only_undetermined_checks_among_mixed_verdicts(self) -> None:
        # trials=5: 5/5 PASS-locked, 0/5 FAIL-locked, 4/5 and 3/5 undetermined.
        assert _verdict(5, 5, TARGET) is Verdict.PASS
        assert _verdict(0, 5, TARGET) is Verdict.FAIL
        assert _undetermined_shortfalls(
            [5, 4, 0, 3], 5, TARGET, 16, PASS_THRESHOLD
        ) == [
            _resolve_shortfall(4, 5, TARGET, 16),
            _resolve_shortfall(3, 5, TARGET, 16),
        ]

    def test_no_checks_yields_no_shortfalls(self) -> None:
        assert _undetermined_shortfalls([], 5, TARGET, 16, PASS_THRESHOLD) == []


class TestPassUnreachableStop:
    """`next_batch_size` stops once PASS cannot be reached in the budget."""

    # F,P,P,F at target 2/3: p_good ~0.21 is inside the band (not FAIL-locked)
    # yet even all-pass for the remaining trials stays <= PASS_THRESHOLD.
    HISTORY = (False, True, True, False)

    def test_history_is_undetermined_not_fail_locked(self) -> None:
        assert _verdict(2, 4, TARGET) is Verdict.UNDETERMINED

    def test_stops_when_pass_unreachable_within_budget(self) -> None:
        runs = _runs(*self.HISTORY)
        assert next_batch_size(runs, [_skill_check], 8, TARGET) == 0

    def test_keeps_going_when_pass_still_reachable(self) -> None:
        runs = _runs(*self.HISTORY)
        assert next_batch_size(runs, [_skill_check], 40, TARGET) > 0

    def test_min_trials_floor_postpones_the_stop(self) -> None:
        runs = _runs(*self.HISTORY)
        assert (
            next_batch_size(runs, [_skill_check], 8, TARGET, min_trials=6) == 2
        )

    def test_one_unreachable_check_stops_the_eval(self) -> None:
        def check_text(run: EvalRun) -> None:
            if not run.assistant_text:
                raise AssertionFailure("text")

        # assistant_text is 3/4 (PASS reachable in 5 more trials); skill_invoked
        # is F,P,P,F (2/4: not reachable in 5).
        runs = [
            EvalRun(eval_id="t", prompt="", skill_invoked=inv, assistant_text=t)
            for inv, t in zip(self.HISTORY, ["x", "x", "x", ""])
        ]
        assert next_batch_size(runs, [check_text], 9, TARGET) > 0
        assert next_batch_size(runs, [_skill_check], 9, TARGET) == 0
        assert next_batch_size(runs, [check_text, _skill_check], 9, TARGET) == 0

    def test_errored_trials_do_not_count_toward_the_posterior(self) -> None:
        # Two errored trials spend budget (remaining 8 - 6 = 2) but add no
        # evidence: the posterior stays 2/4, unreachable with 2 left.
        runs = _runs(*self.HISTORY) + [_errored_run(), _errored_run()]
        assert next_batch_size(runs, [_skill_check], 8, TARGET) == 0
        # Without them the same graded history still has budget to recover.
        assert next_batch_size(_runs(*self.HISTORY), [_skill_check], 14, TARGET) > 0

    def test_errored_trials_are_not_read_as_failures(self) -> None:
        # 4/5 graded with an errored trial: the error must not be read as a
        # failure, so PASS stays reachable (budget 10 - 6 = 4 remain, shortfall 3).
        runs = _runs(True, True, True, True, False) + [_errored_run()]
        assert next_batch_size(runs, [_skill_check], 10, TARGET) == 3

    def test_verdicts_unchanged_versus_old_rule_exhaustively(self) -> None:
        max_n = 9
        for outcomes in itertools.product([True, False], repeat=max_n):
            old = self._simulate_final_grade(outcomes, max_n, stop_unreachable=False)
            new = self._simulate_final_grade(outcomes, max_n, stop_unreachable=True)
            assert new[0] == old[0], outcomes
            assert new[1] <= old[1], outcomes

    def test_unreachable_stop_saves_a_trial_on_a_known_history(self) -> None:
        # PASS becomes unreachable after 8 of 9 trials without any FAIL lock.
        outcomes = (True, True, True, False, True, True, True, False, True)
        old = self._simulate_final_grade(outcomes, 9, stop_unreachable=False)
        new = self._simulate_final_grade(outcomes, 9, stop_unreachable=True)
        assert (new[1], old[1]) == (8, 9)
        assert new[0] == old[0]

    @staticmethod
    def _simulate_final_grade(
        outcomes: tuple[bool, ...], max_n: int, *, stop_unreachable: bool
    ) -> tuple[bool, int]:
        """(passed, trials run) for one-trial-at-a-time driving."""
        k = n = 0
        while n < max_n:
            verdict = _verdict(k, n, TARGET)
            if verdict is not Verdict.UNDETERMINED and n > 0:
                break
            if stop_unreachable and pass_unreachable(k, n, max_n - n, TARGET):
                break
            k += outcomes[n]
            n += 1
        return eval_passed(k, n, TARGET), n


class TestPassUnreachable:
    """`pass_unreachable` compares the all-pass best case with the threshold."""

    def test_boundary_exactly_at_threshold_is_unreachable(self) -> None:
        best = posterior_pass_prob(2 + 4, 4 + 4, TARGET)
        assert pass_unreachable(2, 4, 4, TARGET, pass_threshold=best)

    def test_boundary_just_below_threshold_is_reachable(self) -> None:
        best = posterior_pass_prob(2 + 4, 4 + 4, TARGET)
        just_below = math.nextafter(best, 0.0)
        assert not pass_unreachable(2, 4, 4, TARGET, pass_threshold=just_below)

    def test_more_remaining_budget_makes_pass_reachable(self) -> None:
        assert pass_unreachable(2, 4, 4, TARGET)
        assert not pass_unreachable(2, 4, 36, TARGET)

    def test_no_budget_left_and_below_threshold_is_unreachable(self) -> None:
        assert pass_unreachable(2, 4, 0, TARGET)

    def test_no_budget_left_but_already_above_threshold_is_reachable(self) -> None:
        assert not pass_unreachable(12, 12, 0, TARGET)


class TestRunEvalAdaptive:
    """The batch loop accumulates runs until `next_batch_size` returns 0."""

    def test_stops_once_pass_locked(self) -> None:
        # Every scripted trial passes: the opening floor of 3 runs, then a
        # second batch tips the posterior over PASS_THRESHOLD and it stops.
        scripted = [True] * 21
        state = {"i": 0}

        def fake_batch(
            item: dict,
            repo_root: Path,
            skill_name: str,
            count: int,
            *,
            gate: object = None,
            isolate: bool = False,
            isolate_skill: tuple[Path, ...] | None = None,
            model: str,
            runner: object = None,
            timeout: int = 300,
        ) -> list[EvalRun]:
            chunk = scripted[state["i"] : state["i"] + count]
            state["i"] += count
            return _runs(*chunk)

        runs = binom_eval.run_eval_adaptive(
            {"id": "t", "prompt": "p"},
            Path("."),
            "demo",
            max_trials=21,
            target=TARGET,
            checks=[_skill_check],
            model="m",
            runner=binom_eval.ClaudeRunner(),
            batch_runner=fake_batch,
        )
        # First batch is the cap (3); a clean streak then PASS-locks, so it
        # stops well short of the 21-trial budget.
        assert BATCH_MAX <= len(runs) < 21
        assert all(run.skill_invoked for run in runs)

    def test_isolate_skill_forwarded_to_batch_runner_only_when_set(self) -> None:
        # A `batch_runner` written before `isolate_skill` existed has no such
        # parameter, so it is forwarded only when set.
        seen: list[dict[str, object]] = []

        def fake_batch(
            item: dict,
            repo_root: Path,
            skill_name: str,
            count: int,
            **kwargs: object,
        ) -> list[EvalRun]:
            seen.append(kwargs)
            return _runs(*([False] * count))

        def drive(**extra: object) -> None:
            binom_eval.run_eval_adaptive(
                {"id": "t", "prompt": "p"},
                Path("."),
                "demo",
                max_trials=21,
                target=TARGET,
                checks=[_skill_check],
                model="m",
                runner=binom_eval.ClaudeRunner(),
                batch_runner=fake_batch,
                **extra,
            )

        keep = (Path("skills/demo"),)
        drive()
        assert "isolate_skill" not in seen[-1]
        drive(isolate=True, isolate_skill=keep)
        assert seen[-1]["isolate_skill"] == keep

    def test_batch_runner_without_isolate_skill_parameter_still_works(self) -> None:
        def legacy_batch(
            item: dict,
            repo_root: Path,
            skill_name: str,
            count: int,
            *,
            gate: object = None,
            isolate: bool = False,
            model: str,
            runner: object = None,
            timeout: int = 300,
        ) -> list[EvalRun]:
            return _runs(*([False] * count))

        runs = binom_eval.run_eval_adaptive(
            {"id": "t", "prompt": "p"},
            Path("."),
            "demo",
            max_trials=21,
            target=TARGET,
            checks=[_skill_check],
            model="m",
            runner=binom_eval.ClaudeRunner(),
            batch_runner=legacy_batch,
        )
        assert len(runs) == 1

    def test_stops_fast_when_failing(self) -> None:
        # A skill that always misses: the 1-trial opening batch FAIL-locks it.
        def fake_batch(
            item: dict,
            repo_root: Path,
            skill_name: str,
            count: int,
            *,
            gate: object = None,
            isolate: bool = False,
            isolate_skill: tuple[Path, ...] | None = None,
            model: str,
            runner: object = None,
            timeout: int = 300,
        ) -> list[EvalRun]:
            return _runs(*([False] * count))

        runs = binom_eval.run_eval_adaptive(
            {"id": "t", "prompt": "p"},
            Path("."),
            "demo",
            max_trials=21,
            target=TARGET,
            checks=[_skill_check],
            model="m",
            runner=binom_eval.ClaudeRunner(),
            batch_runner=fake_batch,
        )
        assert len(runs) == 1

    def test_runs_at_least_min_trials_before_stopping_on_pass(self) -> None:
        scripted = [True] * 21
        state = {"i": 0}

        def fake_batch(
            item: dict,
            repo_root: Path,
            skill_name: str,
            count: int,
            *,
            gate: object = None,
            isolate: bool = False,
            isolate_skill: tuple[Path, ...] | None = None,
            model: str,
            runner: object = None,
            timeout: int = 300,
        ) -> list[EvalRun]:
            chunk = scripted[state["i"] : state["i"] + count]
            state["i"] += count
            return _runs(*chunk)

        runs = binom_eval.run_eval_adaptive(
            {"id": "t", "prompt": "p"},
            Path("."),
            "demo",
            max_trials=21,
            target=TARGET,
            checks=[_skill_check],
            min_trials=8,
            model="m",
            runner=binom_eval.ClaudeRunner(),
            batch_runner=fake_batch,
        )
        assert len(runs) == 8


class TestTriggerPassCounts:
    def test_counts_invoked_trials(self) -> None:
        runs = {"a": _runs(True, False, True)}
        evals = [{"id": "a", "should_trigger": True}]
        assert trigger_pass_counts(runs, evals) == [("a", 2, 3)]

    def test_ignores_non_should_trigger_evals(self) -> None:
        runs = {"a": _runs(False)}
        evals = [{"id": "a", "should_trigger": False}]
        assert trigger_pass_counts(runs, evals) == []

    def test_returns_empty_when_no_evals(self) -> None:
        assert trigger_pass_counts({}, []) == []


class TestExpandEvals:
    def test_expands_prompt_template_and_fixture(self, tmp_path: Path) -> None:
        fixture_dir = tmp_path / "fixtures"
        fixture_dir.mkdir()
        (fixture_dir / "sample.ts").write_text("export const x = 1;\n")
        evals_path = tmp_path / "evals.json"
        evals_path.write_text(
            json.dumps(
                {
                    "evals": [
                        {
                            "id": "demo",
                            "prompt_template": "Refactor:\n```\n{fixture}\n```\n",
                            "fixture": "fixtures/sample.ts",
                            "assertions": [],
                        }
                    ]
                }
            )
        )
        evals = expand_evals(evals_path)
        assert evals[0]["prompt"] == (
            "Refactor:\n```\nexport const x = 1;\n\n```\n"
            "\n\n" + BEFORE_AFTER_PROMPT_INSTRUCTION
        )
        assert evals[0]["prompt_input"] == "export const x = 1;\n"

    def test_load_evals_passes_through_literal_prompt(self, tmp_path: Path) -> None:
        evals_path = tmp_path / "evals.json"
        evals_path.write_text(
            json.dumps({"evals": [{"id": "plain", "prompt": "hello", "assertions": []}]})
        )
        assert load_evals(evals_path)[0]["prompt"] == "hello"

    def test_returns_item_unchanged_without_template_or_fixture(
        self, tmp_path: Path
    ) -> None:
        # A finished prompt gets NO framework additions -- not even the
        # before/after marker instruction.
        item = {"id": "plain", "prompt": "hello", "assertions": []}
        assert expand_eval_item(item, tmp_path) == item

    def test_raises_when_only_fixture_is_provided(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="needs both prompt_template and fixture"):
            expand_eval_item(
                {"id": "broken", "fixture": "missing-template.txt", "assertions": []},
                tmp_path,
            )

    def test_raises_when_only_template_is_provided(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"eval 'broken' needs both"):
            expand_eval_item(
                {
                    "id": "broken",
                    "prompt_template": "Use:\n{fixture}",
                    "assertions": [],
                },
                tmp_path,
            )

    def test_expansion_removes_template_and_fixture_keys(self, tmp_path: Path) -> None:
        fixture = tmp_path / "sample.txt"
        fixture.write_text("fixture body\n")
        result = expand_eval_item(
            {
                "id": "demo",
                "prompt_template": "Content:\n{fixture}",
                "fixture": "sample.txt",
                "assertions": [],
            },
            tmp_path,
        )
        assert "prompt_template" not in result
        assert "fixture" not in result
        assert result["prompt"] == (
            "Content:\nfixture body\n\n\n"
            + BEFORE_AFTER_PROMPT_INSTRUCTION
        )

    def test_appends_skill_constraint_for_should_trigger_evals(
        self, tmp_path: Path
    ) -> None:
        # Simulate the real layout: {skill}/evals/{lang}/  so that
        # eval_dir.parents[1].name yields the skill name.
        skill_dir = tmp_path / "my-skill" / "evals" / "typescript"
        skill_dir.mkdir(parents=True)
        fixture = skill_dir / "sample.ts"
        fixture.write_text("const x = 1;\n")
        result = expand_eval_item(
            {
                "id": "demo",
                "prompt_template": "Refactor:\n{fixture}",
                "fixture": "sample.ts",
                "should_trigger": True,
                "assertions": [],
            },
            skill_dir,
        )
        assert "Use only the `my-skill` skill." in result["prompt"]
        assert "Do not invoke any other skill." in result["prompt"]

    def test_no_skill_constraint_without_should_trigger(
        self, tmp_path: Path
    ) -> None:
        skill_dir = tmp_path / "my-skill" / "evals" / "typescript"
        skill_dir.mkdir(parents=True)
        fixture = skill_dir / "sample.ts"
        fixture.write_text("const x = 1;\n")
        result = expand_eval_item(
            {
                "id": "demo",
                "prompt_template": "Refactor:\n{fixture}",
                "fixture": "sample.ts",
                "assertions": [],
            },
            skill_dir,
        )
        assert "Use only" not in result["prompt"]

    def test_marker_instruction_appended_for_should_trigger_eval(
        self, tmp_path: Path
    ) -> None:
        skill_dir = tmp_path / "my-skill" / "evals" / "typescript"
        skill_dir.mkdir(parents=True)
        (skill_dir / "sample.ts").write_text("const x = 1;\n")
        result = expand_eval_item(
            {
                "id": "demo",
                "prompt_template": "Refactor:\n{fixture}",
                "fixture": "sample.ts",
                "should_trigger": True,
                "assertions": [],
            },
            skill_dir,
        )
        assert result["prompt"].endswith(BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION)

    def test_marker_instruction_appended_without_should_trigger(
        self, tmp_path: Path
    ) -> None:
        skill_dir = tmp_path / "my-skill" / "evals" / "typescript"
        skill_dir.mkdir(parents=True)
        (skill_dir / "sample.ts").write_text("const x = 1;\n")
        result = expand_eval_item(
            {
                "id": "demo",
                "prompt_template": "Refactor:\n{fixture}",
                "fixture": "sample.ts",
                "assertions": [],
            },
            skill_dir,
        )
        assert result["prompt"].endswith(BEFORE_AFTER_PROMPT_INSTRUCTION)


class TestKNBar:
    def test_header_states_theta_and_tau(self):
        from binom_eval.grading import format_k_n_header

        header = format_k_n_header(0.6, 0.8647)
        assert "θ₀ 0.600" in header and "τ = 0.8647" in header

    def test_passing_bar_shows_k_n_grade_and_implied_delta(self):
        from binom_eval.grading import format_k_n_bar

        row = format_k_n_bar("e1", 43, 63, 0.6, PASS_THRESHOLD)
        assert "e1" in row and "43/63" in row and "0.683" in row
        assert "PASS" in row and "δ=0.136" in row

    def test_failing_bar_marks_theta_past_the_fill(self):
        from binom_eval.grading import format_k_n_bar

        row = format_k_n_bar("e2", 20, 63, 0.6, PASS_THRESHOLD)
        assert "FAIL" in row and "|" in row and "▐" not in row

    def test_theta_marker_overlays_fill_when_k_n_exceeds_theta(self):
        from binom_eval.grading import format_k_n_bar

        row = format_k_n_bar("x", 3, 3, 0.6, width=10)
        assert "▐" in row and "░" not in row

    def test_zero_trials_does_not_divide_by_zero(self):
        from binom_eval.grading import format_k_n_bar

        assert "0/0" in format_k_n_bar("x", 0, 0, 0.6)

    def test_unresolvable_n_shows_na(self):
        from binom_eval.grading import format_k_n_bar

        assert "δ=n/a" in format_k_n_bar("x", 1, 1, 0.2, PASS_THRESHOLD)


    def test_errored_note_when_bar_has_errors_only(self):
        from binom_eval.grading import PASS_THRESHOLD, format_k_n_bar

        clean = format_k_n_bar("e", 8, 9, 0.6, PASS_THRESHOLD)
        assert "errored" not in clean
        row = format_k_n_bar(
            "e", 8, 9, 0.6, PASS_THRESHOLD, errored=3, total_runs=12
        )
        assert row == clean + "  [3 errored of 12 run]"
        assert format_k_n_bar(
            "e", 8, 9, 0.6, PASS_THRESHOLD, errored=3
        ).endswith("[3 errored of 12 run]")


class TestKNSummary:
    def test_empty(self):
        from binom_eval.grading import format_k_n_summary

        assert format_k_n_summary([], 0.6) == []

    def test_aggregates_k_n_theta_delta_tau(self):
        from binom_eval.grading import format_k_n_summary

        text = "\n".join(
            format_k_n_summary(
                [("e1", 43, 63), ("e2", 20, 63)],
                0.6,
                PASS_THRESHOLD,
                planned_delta=0.125,
            )
        )
        assert "evals: 1/2 PASS" in text
        assert "pooled" not in text
        assert "graded trials passed 63 of 126" in text
        assert "θ₀ = 0.600" in text and "planned δ = 0.125" in text
        assert "implied δ: min 0.136, mean 0.136, max 0.136" in text

    def test_omits_delta_stats_when_no_n_resolves(self):
        from binom_eval.grading import format_k_n_summary

        lines = format_k_n_summary([("x", 1, 1)], 0.2, PASS_THRESHOLD)
        assert len(lines) == 1 and "planned δ" not in lines[0]


class TestWeakestKN:
    def test_lowest_rate_assertion_represents_eval(self):
        from binom_eval.grading import weakest_k_n

        assert weakest_k_n([(60, 63), (40, 63), (55, 63)]) == (40, 63)

    def test_single_assertion(self):
        from binom_eval.grading import weakest_k_n

        assert weakest_k_n([(5, 7)]) == (5, 7)


class TestFormatTrialsHistogram:
    def test_empty(self):
        from binom_eval.grading import format_trials_histogram

        assert format_trials_histogram([]) == []

    def test_one_row_per_distinct_n_with_counts_and_stats(self):
        from binom_eval.grading import format_trials_histogram

        lines = format_trials_histogram([3, 3, 3, 63], width=6)
        assert lines[1] == "  n= 3  ██████ 3"
        assert lines[2] == "  n=63  ██ 1"
        assert lines[0] == (
            "trials per eval (graded trials; errored trials excluded):"
        )
        assert lines[3] == (
            "  evals: 4;  graded trials min 3, median 3, max 63, total 72"
        )

    def test_single_errored_eval_annotates_its_row_and_footer(self):
        from binom_eval.grading import format_trials_histogram

        lines = format_trials_histogram(
            [3, 9], errored=[0, 3], total_runs=[3, 12], width=6
        )
        assert lines[1] == "  n=3  ██████ 1"
        assert lines[2].endswith(
            " 1  (1 eval with errored trials: 12 run, 3 errored)"
        )
        assert lines[3].endswith("total 12;  errored 3")

    def test_several_errored_evals_in_bucket_are_summed(self):
        from binom_eval.grading import format_trials_histogram

        lines = format_trials_histogram(
            [9, 9, 9], errored=[3, 2, 0], total_runs=[12, 11, 9]
        )
        assert lines[1].endswith(
            " 3  (2 evals with errored trials: 5 errored total)"
        )
        assert lines[2].endswith(";  errored 5")

    def test_groups_into_ranges_when_many_distinct_values(self):
        from binom_eval.grading import format_trials_histogram

        lines = format_trials_histogram(list(range(1, 41)), max_rows=4)
        assert len(lines) == 6  # title + 4 ranges + stats
        assert lines[1].startswith("  n= 1-10")
        assert lines[4].startswith("  n=31-40")
        assert lines[1].endswith(" 10")
