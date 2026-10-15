# Use DeepEval with dopeval

[DeepEval](https://deepeval.com/) can supply LLM-as-a-judge metrics and prompt
improvement tools for a dopeval suite. The projects are complementary:

- **dopeval** owns imperative tests, eval/holdout membership, repeated runs,
  regression gates, artifacts, and committed baseline review;
- **DeepEval** can evaluate the recorded outputs and explain its verdicts.

dopeval does not depend on DeepEval or bundle an official DeepEval integration.
The adapter below belongs in the consuming project, alongside its provider
configuration and credentials.

## Install the optional evaluator

Add both tools to the project that owns the suite:

```bash
uv add --dev dopeval deepeval
```

The example below uses DeepEval's default model configuration, which currently
requires `OPENAI_API_KEY`. Configure another supported DeepEval model if your
project uses a different provider. Keep credentials in the environment, never in
the suite or its artifacts.

## Adapt G-Eval as a batch metric

Put this code in a suite module such as `suites/my_suite/judges.py`. It follows
the current DeepEval single-turn API: construct named `LLMTestCase` values, call
`evaluate()` once for the batch, and read the returned test results and their
single metric verdict.

```python
from dataclasses import dataclass

import dopeval
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dopeval.gates import RegressionLimit
from dopeval.metrics import Outcome


@dataclass(frozen=True)
class CorrectnessRequest:
    test_id: str
    question: str
    answer: str
    expected: str


def evaluate_correctness(
    requests: list[CorrectnessRequest],
) -> list[Outcome[bool]]:
    if not requests:
        return []

    request_ids = [request.test_id for request in requests]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("correctness request ids must be unique")

    metric = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output correctly answers the input "
            "according to the expected output."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.5,
    )
    results = evaluate(
        test_cases=[
            LLMTestCase(
                name=request.test_id,
                input=request.question,
                actual_output=request.answer,
                expected_output=request.expected,
            )
            for request in requests
        ],
        metrics=[metric],
    ).test_results

    raw_result_ids = [result.name for result in results]
    if not all(isinstance(test_id, str) for test_id in raw_result_ids):
        raise ValueError("DeepEval returned a result without a test name")
    result_ids = [test_id for test_id in raw_result_ids if isinstance(test_id, str)]
    if len(set(result_ids)) != len(result_ids):
        raise ValueError("DeepEval returned duplicate test results")
    missing = sorted(set(request_ids) - set(result_ids))
    unknown = sorted(set(result_ids) - set(request_ids))
    if missing or unknown:
        raise ValueError(
            f"DeepEval result identities differ: missing={missing}, unknown={unknown}"
        )

    outcomes: dict[str, Outcome[bool]] = {}
    for test_id, result in zip(result_ids, results, strict=True):
        verdicts = result.metrics_data or []
        if len(verdicts) != 1:
            raise ValueError(
                f"DeepEval returned {len(verdicts)} verdicts for {test_id!r}"
            )
        verdict = verdicts[0]
        if not isinstance(verdict.success, bool):
            detail = getattr(verdict, "error", None) or "missing pass/fail verdict"
            raise ValueError(f"DeepEval failed for {test_id!r}: {detail}")
        outcomes[test_id] = Outcome(
            value=verdict.success,
            reason=verdict.reason or None,
        )

    return [outcomes[test_id] for test_id in request_ids]


@dopeval.batch_metric(
    evaluate=evaluate_correctness,
    gates=(RegressionLimit(max_regressions=0),),
)
def semantic_correctness(
    result: str,
    *,
    test_id: str,
    question: str,
    expected: str,
) -> CorrectnessRequest:
    return CorrectnessRequest(
        test_id=test_id,
        question=question,
        answer=result,
        expected=expected,
    )
```

Call `semantic_correctness(...)` after the suite's one execution in each test.
dopeval queues every request, invokes `evaluate_correctness` once per run, and
persists DeepEval's explanation through `Outcome.reason`. The adapter validates
identities and restores request order because batch evaluators must return
exactly one outcome per request in invocation order.

See DeepEval's official [evaluation overview](https://deepeval.com/docs/evaluation-introduction)
and [single-turn end-to-end guide](https://deepeval.com/docs/evaluation-end-to-end-single-turn)
for model configuration, concurrency, caching, and other metrics.

## Two guarded improvement loops

### Coding-agent (vibe-coding) iteration

DeepEval's official [vibe-coding workflow](https://deepeval.com/docs/vibe-coding)
has a coding agent run evaluations, inspect metric scores and reasons, and edit
the application before rerunning evaluation. With dopeval, keep that loop on the
visible eval split:

1. run `uv run dopeval suites/my_suite eval`;
2. inspect failed gate results and DeepEval reasons in the run artifacts;
3. ask the coding agent to revise only the prompt or application behavior;
4. rerun the complete eval split until selecting one candidate;
5. run `uv run dopeval suites/my_suite holdout` once as the independent check.

### `PromptOptimizer` candidate generation

DeepEval's [`PromptOptimizer`](https://deepeval.com/docs/prompt-optimization-introduction)
is a programmatic search tool: it receives a prompt template, goldens, metrics,
and a model callback, then proposes an optimized prompt and report. This differs
from vibe coding—the optimizer changes prompt candidates directly rather than a
coding agent interpreting failures and editing the wider application.

Use only eval examples as optimizer feedback. Treat the returned prompt as an
untrusted candidate, install it without changing the suite's quality policy,
run the complete dopeval eval split, and select a candidate before exposing it
to holdout. The official DeepEval guide documents the current `Prompt`, `Golden`,
`PromptOptimizer`, and `optimize(...)` APIs; keep optimizer-specific setup in the
consumer project rather than coupling it to dopeval.

## Non-negotiable optimization guardrails

Whether a coding agent or `PromptOptimizer` proposes the candidate:

- it may change prompts or application behavior;
- it must never change tests, metrics, gates, expectations, holdout membership,
  or the committed `baseline.json` to improve a score;
- evaluation feedback comes only from the eval split during iteration;
- holdout runs only after candidate selection and is not optimization feedback;
- a failed holdout is investigated or explicitly rejected, not hidden by suite
  edits;
- baseline generation happens after acceptance, and replacing the committed
  baseline is always a manual, human-reviewed action.

These boundaries keep measurements fixed while the thing being measured changes.
