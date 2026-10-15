# dopeval

**Ship prompt and agent changes with evidence, not vibes.**

dopeval is a typed, imperative evaluation framework that runs your system against
an explicit eval/holdout suite and gates changes against committed baseline
evidence. Suites are ordinary Python, evaluators are yours to choose, and baseline
replacement always remains a review decision.

[![PyPI](https://img.shields.io/pypi/v/dopeval)](https://pypi.org/project/dopeval/)
[![Python](https://img.shields.io/pypi/pyversions/dopeval)](https://pypi.org/project/dopeval/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-typed-blue.svg)](https://typing.python.org/)

> **Project status:** Alpha. The documented API and artifact compatibility matter,
> but the project may still evolve before 1.0.

## Try it offline

Clone the repository, install its locked development environment, and run the
credential-free example:

```bash
uv sync --group dev
uv run dopeval example inspect --tests
uv run dopeval example eval
```

The eval output is intentionally more interesting than an all-green demo:

```text
running france ...
running japan ...
running australia ...

test                             result   failed metrics
france                           PASS
japan                            PASS
australia                        FAIL     population_accuracy, answer_is_complete

2/3 tests passed every measured metric

=== eval gate ===
gate: OK
```

A known failure can still satisfy a baseline regression gate. The example's
committed baseline already records Australia's missing population, while its
gates prevent previously passing checks from regressing. dopeval distinguishes
"this test has a failing metric" from "this change violates the accepted quality
policy."

## Add dopeval to your project

Install dopeval in the project that owns the suite, so application and evaluator
imports are available in the same environment:

```bash
uv add --dev dopeval
uv run dopeval suites/my_suite inspect --tests
uv run dopeval suites/my_suite eval
```

A compact `suites/my_suite/suite.py` looks like this:

```python
import dopeval
from dopeval.gates import RegressionLimit


@dopeval.execution
def answer(*, question: str) -> str:
    return your_application(question)


@dopeval.metric(gates=(RegressionLimit(max_regressions=0),))
def exact_match(result: str, *, expected: str) -> bool:
    return result == expected


@dopeval.test
def visible_example() -> None:
    exact_match(answer(question="2 + 2?"), expected="4")


@dopeval.test
def held_back_example() -> None:
    exact_match(answer(question="3 + 3?"), expected="6")


SPLITS = dopeval.TestSplits(
    eval=(visible_example,),
    holdout=(held_back_example,),
)


def fingerprint() -> list[str]:
    return [SYSTEM_PROMPT]
```

Each test performs one recorded execution, then measures its result. Keep the
eval split small and visible for iteration; run holdout only after selecting a
candidate. Create a candidate baseline with `uv run dopeval suites/my_suite
baseline`, review its semantic diff, and manually copy it into the suite when the
evidence is acceptable.

## Workflow and capabilities

1. **Inspect** the current manifest and committed evidence without running the
   system.
2. **Eval** every visible test while iterating, with declared thresholds and
   baseline-aware regression gates.
3. **Holdout** the selected candidate against an independent split.
4. **Baseline** repeated eval and holdout runs into a reviewable candidate;
   dopeval never replaces committed evidence itself.
5. **Replay** recorded executions to remeasure changed metrics without calling
   the system again.

Suites support ordinary and deferred batch metrics, custom result codecs,
run-level fixtures, deterministic fingerprints, JSON artifacts, semantic
baseline diffs, timing data, and legacy pre-timing artifact reads. Both
`dopeval ...` and `python -m dopeval ...` are supported; project-local
`uv run dopeval` is the recommended form.

The supported Python surface is:

```python
import dopeval  # test, execution, metric, batch_metric, TestSplits
from dopeval.codecs import ResultCodec
from dopeval.gates import BaselineFloor, GateScope, RegressionLimit, Threshold
from dopeval.metrics import Outcome
from dopeval.suites import RunEnvironment
```

## Guides

- [Author a suite](docs/suite-authoring.md) — build or materially change a suite.
- [Run a suite](docs/suite-workflow.md) — evaluate a change, run the independent
  check, review a candidate baseline, and replay artifacts.
- [Reference](docs/dopeval-reference.md) — commands, APIs, gates, artifacts, and
  runtime behavior.
- [Use DeepEval](docs/deepeval.md) — add an optional LLM judge and use evaluation
  feedback for guarded prompt iteration.

The checked-in [`example/`](example/) is the complete offline suite behind the
quickstart.

## DeepEval

[DeepEval](https://deepeval.com/) is an optional, complementary evaluator and
prompt-improvement toolkit. It is not a dopeval dependency, and dopeval does not
bundle an official DeepEval integration. A suite can adapt DeepEval metrics into
a dopeval batch metric while dopeval continues to own split selection,
regression gates, artifacts, and baseline review. See the [executable adapter and
safe improvement loops](docs/deepeval.md).

## Project information

- **Contributing:** Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and
  public commit rules.
- **Security:** Report vulnerabilities privately as described in
  [SECURITY.md](SECURITY.md); do not open a public issue.
- **License:** [MIT](LICENSE), copyright dope.security.
