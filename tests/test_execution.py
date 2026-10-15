from __future__ import annotations

import inspect
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import dopeval
from dopeval.context import EvaluationContext, ExecutionRecord, evaluation_context


@dataclass(frozen=True)
class Capital:
    city: str
    confidence: float


@dataclass(frozen=True)
class NestedCapital:
    capital: Capital


class CapitalModel(BaseModel):
    city: str
    confidence: float


class Opaque:
    def __init__(self, value: str):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, Opaque) and self.value == other.value


class OpaqueCodec:
    def encode(self, value: Opaque):
        return {"opaque": value.value}

    def decode(self, value):
        return Opaque(value["opaque"])


class BrokenCodec(OpaqueCodec):
    def decode(self, value):
        return Opaque("different")


def _context():
    return EvaluationContext(test=SimpleNamespace(id="capital-test"))


def test_execution_preserves_metadata_signature_and_direct_call_behavior():
    def original(*, country: str) -> str:
        """Look up a capital."""
        return country.upper()

    decorated = dopeval.execution(original)

    assert decorated(country="France") == "FRANCE"
    assert decorated.__name__ == "original"
    assert decorated.__doc__ == "Look up a capital."
    assert decorated.__wrapped__ is original
    assert inspect.signature(decorated) == inspect.signature(original)
    assert decorated.id == "original"


def test_execution_records_canonical_arguments_and_json_result():
    @dopeval.execution(id="capital-lookup")
    def lookup(*, country: str, aliases: list[str] | None = None) -> dict[str, str]:
        return {"country": country}

    context = _context()
    with evaluation_context(context):
        result = lookup(country="France")

    assert result == {"country": "France"}
    assert context.execution == ExecutionRecord(
        name="capital-lookup",
        arguments={"aliases": None, "country": "France"},
        result={"country": "France"},
    )


@pytest.mark.parametrize(
    ("return_type", "value"),
    [
        (Capital, Capital("Paris", 0.9)),
        (CapitalModel, CapitalModel(city="Paris", confidence=0.9)),
    ],
    ids=["dataclass", "pydantic"],
)
def test_execution_uses_structured_builtin_codecs(return_type, value):
    def implementation(*, country: str):
        return value

    implementation.__annotations__ = {"country": str, "return": return_type}
    decorated = dopeval.execution(implementation)
    context = _context()

    with evaluation_context(context):
        actual = decorated(country="France")

    assert actual == value
    assert context.execution.result == {"city": "Paris", "confidence": 0.9}


def test_execution_replays_pydantic_result_without_calling_implementation():
    calls = []

    @dopeval.execution
    def lookup(*, country: str) -> CapitalModel:
        calls.append(country)
        return CapitalModel(city="wrong", confidence=0)

    context = EvaluationContext(
        test=SimpleNamespace(id="capital-test"),
        mode="replay",
        replay_execution=ExecutionRecord(
            "lookup",
            {"country": "France"},
            {"city": "Paris", "confidence": 0.9},
        ),
    )
    with evaluation_context(context):
        result = lookup(country="France")

    assert result == CapitalModel(city="Paris", confidence=0.9)
    assert calls == []


def test_execution_uses_custom_codec():
    @dopeval.execution(codec=OpaqueCodec())
    def lookup(*, country: str) -> Opaque:
        return Opaque(country)

    context = _context()
    with evaluation_context(context):
        result = lookup(country="France")

    assert result == Opaque("France")
    assert context.execution.result == {"opaque": "France"}


def test_execution_rejects_unsupported_result_without_custom_codec():
    def lookup(*, country: str) -> Opaque:
        return Opaque(country)

    with pytest.raises(TypeError, match="unsupported; provide an explicit codec"):
        dopeval.execution(lookup)


def test_execution_rejects_dataclass_that_cannot_round_trip():
    @dopeval.execution
    def lookup(*, country: str) -> NestedCapital:
        return NestedCapital(Capital(country, 1.0))

    with (
        evaluation_context(_context()),
        pytest.raises(TypeError, match="provide an explicit codec"),
    ):
        lookup(country="Paris")


def test_execution_rejects_failed_custom_round_trip():
    @dopeval.execution(codec=BrokenCodec())
    def lookup(*, country: str) -> Opaque:
        return Opaque(country)

    with evaluation_context(_context()), pytest.raises(TypeError, match="round-trip"):
        lookup(country="France")


def test_execution_rejects_non_serializable_json_result():
    @dopeval.execution
    def lookup(*, country: str) -> list[str]:
        return [{country}]  # type: ignore[list-item]

    with (
        evaluation_context(_context()),
        pytest.raises(TypeError, match="not JSON-serializable"),
    ):
        lookup(country="France")


@pytest.mark.parametrize(
    "function",
    [
        lambda country: country,
        lambda *countries: countries,
        lambda **countries: countries,
    ],
)
def test_execution_rejects_non_keyword_only_inputs(function):
    function.__annotations__["return"] = str
    with pytest.raises(TypeError, match="keyword-only"):
        dopeval.execution(function)


def test_execution_rejects_async_and_missing_return_annotation():
    async def asynchronous(*, country: str) -> str:
        return country

    def unannotated(*, country: str):
        return country

    with pytest.raises(TypeError, match="synchronous"):
        dopeval.execution(asynchronous)
    with pytest.raises(TypeError, match="return annotation"):
        dopeval.execution(unannotated)


def test_execution_rejects_a_second_call_in_one_context():
    @dopeval.execution
    def lookup(*, country: str) -> str:
        return country

    context = _context()
    with evaluation_context(context):
        lookup(country="France")
        with pytest.raises(RuntimeError, match="exactly one execution"):
            lookup(country="Japan")
