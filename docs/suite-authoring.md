# Author a dopeval suite

Create a dopeval suite when you want to measure how a prompt or agent behaves
across a repeatable set of tests. Each test runs the system and measures the
parts of its response that matter, such as correctness, tool use, or response
quality.

This guide walks you through building a suite from the included offline example.
Install dopeval in the project that owns the suite so its application and evaluator
dependencies share one environment:

```bash
uv add --dev dopeval
```

If you already have a suite and want to evaluate a change, see
[Run a dopeval suite](suite-workflow.md). For detailed API and command
documentation, see the [dopeval reference](dopeval-reference.md). For an optional
LLM-as-a-judge metric, see [Use DeepEval with dopeval](deepeval.md).

## Start from the complete example

[`../example/suite.py`](../example/suite.py) is the complete offline
country-capital suite. Copy its directory, remove the copied baseline, and adapt
it:

```bash
cp -R example path/to/<suite>
rm path/to/<suite>/baseline.json
```

The suite starts with one required file and gains a second after its first
reviewed baseline:

- `suite.py` contains the manifest and imports the tests, metrics, fixtures, and
  helpers the suite uses;
- optional `baseline.json` contains the suite's committed historical evidence.
  Before it exists, `inspect` reports the manifest with empty baseline evidence.

Other files are normal suite-owned Python modules, so organize them to suit the
suite. dopeval loads `suite.py` as the sole entry point; it does not scan other
filenames or globally register decorated functions.

Here is the complete example code:

```python
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import dopeval
from dopeval.gates import BaselineFloor, GateScope, RegressionLimit, Threshold


@dataclass(frozen=True)
class CountryFacts:
    capital: str | None
    population: int | None


MOCK_LLM_RESPONSES = {
    "france": CountryFacts(capital="Paris", population=68_000_000),
    "japan": CountryFacts(capital="Tokyo", population=124_000_000),
    # The missing population gives the example independent metric outcomes.
    "australia": CountryFacts(capital="Canberra", population=None),
    "italy": CountryFacts(capital="Rome", population=59_000_000),
    "spain": CountryFacts(capital="Madrid", population=49_000_000),
    "canada": CountryFacts(capital="Ottawa", population=41_000_000),
}


@contextmanager
def run_fixture():
    # Put setup shared by every selected test in one run here.
    try:
        yield
    finally:
        # Put teardown for those shared resources here so failures cannot skip it.
        pass


@dopeval.execution
def ask_mock_llm_for_country_facts(*, country: str) -> CountryFacts:
    return MOCK_LLM_RESPONSES.get(
        country.lower(), CountryFacts(capital=None, population=None)
    )


@dopeval.metric(
    gates=(
        Threshold(minimum=0.5, scope=GateScope.BASELINE_PINS),
        RegressionLimit(max_regressions=0),
    )
)
def capital_city_matches(result: CountryFacts, *, expected: str) -> bool:
    return result.capital == expected


@dopeval.metric(gates=(BaselineFloor(tolerance=0.05),), threshold=0.9)
def population_accuracy(result: CountryFacts, *, expected: int) -> float:
    if result.population is None:
        return 0.0
    return max(0.0, 1 - abs(result.population - expected) / expected)


@dopeval.metric(gates=(RegressionLimit(max_regressions=0),))
def answer_is_complete(result: CountryFacts) -> bool:
    return result.capital is not None and result.population is not None


@dopeval.test
def france() -> None:
    result = ask_mock_llm_for_country_facts(country="France")

    capital_city_matches(result, expected="Paris")
    population_accuracy(result, expected=68_000_000)
    answer_is_complete(result)


@dopeval.test
def japan() -> None:
    result = ask_mock_llm_for_country_facts(country="Japan")

    capital_city_matches(result, expected="Tokyo")
    population_accuracy(result, expected=124_000_000)
    answer_is_complete(result)


@dopeval.test
def australia() -> None:
    result = ask_mock_llm_for_country_facts(country="Australia")

    capital_city_matches(result, expected="Canberra")
    population_accuracy(result, expected=27_000_000)
    answer_is_complete(result)


@dopeval.test
def italy() -> None:
    result = ask_mock_llm_for_country_facts(country="Italy")

    capital_city_matches(result, expected="Rome")
    population_accuracy(result, expected=59_000_000)
    answer_is_complete(result)


@dopeval.test
def spain() -> None:
    result = ask_mock_llm_for_country_facts(country="Spain")

    capital_city_matches(result, expected="Madrid")
    population_accuracy(result, expected=49_000_000)
    answer_is_complete(result)


@dopeval.test
def canada() -> None:
    result = ask_mock_llm_for_country_facts(country="Canada")

    capital_city_matches(result, expected="Ottawa")
    population_accuracy(result, expected=41_000_000)
    answer_is_complete(result)


SPLITS = dopeval.TestSplits(
    eval=(france, japan, australia),
    holdout=(italy, spain, canada),
)


def fingerprint() -> list[str]:
    responses = {
        country: asdict(facts) for country, facts in MOCK_LLM_RESPONSES.items()
    }
    return [json.dumps(responses, sort_keys=True, separators=(",", ":"))]
```

## Apply the pattern

1. Wrap the system interaction with `@dopeval.execution` so dopeval can record
   it. The execution can represent one operation or a complete multi-turn
   conversation, but it must return one serializable result containing
   everything the metrics need.
2. Define the response measurements you want to reuse with `@dopeval.metric` or
   `@dopeval.batch_metric`. Make `result` the first argument and define
   test-specific expectations as keyword-only arguments.
3. Write each `@dopeval.test` to call the execution exactly once, then call every
   applicable metric. Call metrics regardless of result quality so a bad result
   cannot suppress the measurement intended to detect it.
4. Assign every test to a split with `dopeval.TestSplits`. dopeval always runs
   the complete eval split, so keep this visible iteration corpus deliberately
   small. Reserve the holdout split for the independent final check. Put a
   known test in `inactive` to keep it visible in `inspect` while deliberately
   excluding it from eval, holdout, and baseline runs; inactive tests require
   no baseline evidence.
5. Return material from `fingerprint()` that identifies the system described by
   the baseline, such as a prompt or lookup table. Serialize structured values
   into JSON-native data with stable key ordering, as the example does with
   `asdict`, so equivalent mappings fingerprint alike.

Decorated executions, ordinary metrics, and tests behave as ordinary callables
outside a framework run, so their implementations can be unit-tested directly.
Function names are persisted IDs by default; renaming one changes its identity
in artifacts and baselines. Use the decorators' `id=` compatibility mechanism
only when an established persisted ID cannot be a valid Python name.

Return `bool` or `float` when the value is enough. For example,
`return result == expected` records a boolean pass or failure. Return
`Outcome(value=..., reason=...)` when artifacts should explain it:

```python
from dopeval.metrics import Outcome


@dopeval.metric(gates=(RegressionLimit(max_regressions=0),))
def exact_match_with_reason(result: str, *, expected: str) -> Outcome[bool]:
    matched = result == expected
    return Outcome(
        value=matched,
        reason=None if matched else f"expected {expected!r}, got {result!r}",
    )
```

Score metrics return `float` or `Outcome[float]` and require `threshold=`.

## Share setup and teardown

Use the suite's single optional `run_fixture()` hook for run-level setup and
teardown. It is not a pytest-style fixture system: dopeval does not discover
other context managers or inject values yielded by `run_fixture()` into tests.

The country-capital example's hook is deliberately rudimentary: it shows the
required context manager and `try`/`finally` shape without changing test
behaviour. One fixture surrounds one complete selected run, not each test.
Repeated holdout and baseline runs each enter a new fixture and may run in
separate spawned processes, so process globals cannot share resources between
runs. A real suite can expose resources through suite-local accessors,
`ContextVar` state, or durable environment configuration. Keep acquisition and
release in the fixture itself, with release in `finally`. See the reference's
exact [suite lifecycle contract](dopeval-reference.md#suite-contract) for the
setup, environment, test, and teardown order.

## Establish the baseline

From inside the new suite directory, run every eval and holdout test to create
a candidate and review its semantic diff:

```bash
uv run dopeval . baseline
```

The baseline command writes candidate evidence separately, prints its path, and
prints an exact `cp` command. Review the semantic diff before you run that
command; dopeval never changes the committed baseline itself. Then inspect the
accepted evidence:

```bash
uv run dopeval . inspect --tests
```

Commit the manually replaced `baseline.json` with the suite so its Git diff
receives normal PR review. Run artifacts remain local in the conventional
`runs/<suite-name>/` directory beside the suite (or beside its `suites/` parent). See the [dopeval reference](dopeval-reference.md) for replay,
batch metrics, gates, manual baseline replacement, inspect reports, and
validation.
