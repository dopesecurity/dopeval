from __future__ import annotations

import pytest

import dopeval
from dopeval.context import EvaluationContext, active_context, evaluation_context


def test_decorators_are_namespaced_callables():
    assert all(
        callable(decorator)
        for decorator in (
            dopeval.test,
            dopeval.execution,
            dopeval.metric,
            dopeval.batch_metric,
        )
    )


def test_test_supports_explicit_persisted_id_and_direct_calls():
    calls = []

    @dopeval.test(id="established-id")
    def renamed() -> None:
        calls.append("called")

    assert renamed() is None
    assert calls == ["called"]
    assert renamed.id == "established-id"


async def _async_test() -> None:
    pass


@pytest.mark.parametrize(
    "function",
    [
        lambda value: None,
        pytest.param(_async_test, id="async"),
    ],
)
def test_test_rejects_invalid_functions(function):
    with pytest.raises(TypeError):
        dopeval.test(function)


def test_test_requires_none_return_annotation():
    def value_test() -> str:
        return "value"

    with pytest.raises(TypeError, match="annotated to return None"):
        dopeval.test(value_test)


def test_nested_tests_are_rejected():
    @dopeval.test
    def inner() -> None:
        pass

    @dopeval.test
    def outer() -> None:
        inner()

    context = EvaluationContext(test=outer)
    with evaluation_context(context), pytest.raises(RuntimeError, match="cannot run"):
        outer()


def test_context_is_cleaned_up_after_test_failure():
    @dopeval.test
    def failing() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        with evaluation_context(EvaluationContext(test=failing)):
            failing()

    assert active_context() is None
