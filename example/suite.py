"""Minimal imperative evaluation suite: a country-to-capital lookup.

Run from this directory after installing dopeval:
    python -m dopeval . eval
    python -m dopeval . holdout
    python -m dopeval . baseline
    cp ../runs/example/<session>/baseline.json baseline.json
"""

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
