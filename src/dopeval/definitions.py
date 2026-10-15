from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import update_wrapper
from types import NoneType
from typing import (
    Any,
    Generic,
    ParamSpec,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from dopeval.codecs import ResultCodec, canonical_arguments, codec_for
from dopeval.context import (
    DeferredMetric,
    ExecutionRecord,
    MeasurementCall,
    active_context,
)
from dopeval.gates import RegressionLimit
from dopeval.metrics import (
    MetricDefinition as ObservationMetricDefinition,
)
from dopeval.metrics import (
    MetricValueType,
    Outcome,
    _error,
    _outcome,
)

Parameters = ParamSpec("Parameters")
Result = TypeVar("Result")
OutcomeValue = TypeVar("OutcomeValue", bool, float)
Request = TypeVar("Request")


def _persisted_id(function: Callable[..., Any], persisted_id: str | None) -> str:
    value = function.__name__ if persisted_id is None else persisted_id
    if not value.strip():
        raise ValueError("persisted id must not be empty")
    return value


def _synchronous(function: Callable[..., Any], kind: str) -> None:
    if inspect.iscoroutinefunction(function) or inspect.isasyncgenfunction(function):
        raise TypeError(f"{kind} {function.__name__!r} must be synchronous")


def _return_annotation(function: Callable[..., Any]) -> Any:
    try:
        return get_type_hints(function).get("return")
    except (NameError, TypeError) as error:
        raise TypeError(
            f"could not resolve return annotation for {function.__name__!r}: {error}"
        ) from error


class TestDefinition(Generic[Result]):
    """A zero-argument imperative evaluation test."""

    def __init__(self, function: Callable[[], Result], *, id: str | None = None):
        _synchronous(function, "test")
        if inspect.signature(function).parameters:
            raise TypeError(f"test {function.__name__!r} must take no arguments")
        annotation = _return_annotation(function)
        if annotation not in (None, NoneType):
            raise TypeError(
                f"test {function.__name__!r} must be annotated to return None"
            )
        self.id = _persisted_id(function, id)
        self.function = function
        update_wrapper(self, function)

    def __call__(self) -> Result:
        context = active_context()
        if context is None:
            return self.function()
        if context.test is not self or context.test_started:
            raise RuntimeError(
                f"test {self.id!r} cannot run while test {context.test.id!r} is active"
            )
        context.test_started = True
        returned = self.function()
        if returned is not None:
            raise TypeError(f"test {self.id!r} must return None")
        return cast(Result, returned)


class ExecutionDefinition(Generic[Parameters, Result]):
    """A callable execution boundary with artifact result encoding."""

    def __init__(
        self,
        function: Callable[Parameters, Result],
        *,
        id: str | None = None,
        codec: ResultCodec[Result] | None = None,
    ):
        _synchronous(function, "execution")
        signature = inspect.signature(function)
        if any(
            parameter.kind is not inspect.Parameter.KEYWORD_ONLY
            for parameter in signature.parameters.values()
        ):
            raise TypeError(
                f"execution {function.__name__!r} must take keyword-only inputs"
            )
        annotation = _return_annotation(function)
        if annotation is None:
            raise TypeError(
                f"execution {function.__name__!r} must have a return annotation"
            )
        self.id = _persisted_id(function, id)
        self.function = function
        self.signature = signature
        self.codec = codec_for(annotation, codec)
        update_wrapper(self, function)

    def __call__(self, *args: Parameters.args, **kwargs: Parameters.kwargs) -> Result:
        context = active_context()
        if context is None:
            return self.function(*args, **kwargs)
        if context.execution is not None:
            raise RuntimeError(
                f"test {context.test.id!r} must call exactly one execution"
            )
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = canonical_arguments(bound.arguments)
        if context.mode == "replay":
            recorded = context.replay_execution
            if recorded is None:
                raise RuntimeError(f"test {context.test.id!r} has no replay execution")
            if recorded.name != self.id or recorded.arguments != arguments:
                raise ValueError(
                    f"recorded execution is incompatible with test {context.test.id!r}"
                )
            result = self.codec.decode(recorded.result)
            context.execution = recorded
            return result
        result = self.function(*args, **kwargs)
        encoded = self.codec.encode(result)
        # Validate replay before accepting a live result into an artifact.
        decoded = self.codec.decode(encoded)
        if type(decoded) is not type(result) or decoded != result:
            raise TypeError(
                f"execution {self.id!r} result does not round-trip through its codec"
            )
        context.execution = ExecutionRecord(self.id, arguments, encoded)
        return result


def _measurement_arguments(
    *, context: Any, metric_id: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    for name, value in arguments.items():
        try:
            canonical_arguments({name: value})
        except TypeError as error:
            raise TypeError(
                f"test {context.test.id!r} metric {metric_id!r} argument "
                f"{name!r} is not JSON-serializable: {error}"
            ) from error
    return canonical_arguments(arguments)


class MetricDefinition(Generic[Parameters, OutcomeValue]):
    """A directly callable ordinary metric definition."""

    def __init__(
        self,
        function: Callable[Parameters, OutcomeValue | Outcome[OutcomeValue]],
        *,
        id: str | None,
        gates: tuple[Any, ...],
        threshold: float | None,
        value_type: MetricValueType,
    ):
        self.id = _persisted_id(function, id)
        self.function: Callable[
            Parameters, OutcomeValue | Outcome[OutcomeValue]
        ] = function
        self.threshold = threshold
        self.definition = ObservationMetricDefinition(
            name=self.id, value_type=value_type, gates=gates
        )
        update_wrapper(self, function)

    def __call__(
        self, *args: Parameters.args, **kwargs: Parameters.kwargs
    ) -> OutcomeValue | Outcome[OutcomeValue] | None:
        context = active_context()
        if context is None:
            return self.function(*args, **kwargs)
        if context.execution is None:
            raise RuntimeError(
                f"test {context.test.id!r} must execute before metric {self.id!r}"
            )
        if self.id in context.seen_metric_ids:
            raise RuntimeError(
                f"test {context.test.id!r} calls metric {self.id!r} more than once"
            )
        bound = inspect.signature(self.function).bind(*args, **kwargs)
        bound.apply_defaults()
        measurement_arguments = _measurement_arguments(
            context=context,
            metric_id=self.id,
            arguments={
                name: value
                for name, value in bound.arguments.items()
                if name != "result"
            },
        )
        context.seen_metric_ids.add(self.id)
        context.metric_definitions[self.id] = self
        context.measurements.append(MeasurementCall(self.id, measurement_arguments))
        try:
            value = self.function(*args, **kwargs)
        except Exception as error:
            observation = _error(self.definition, error)
        else:
            observation = _outcome(self.definition, self.threshold, value)
        context.observations.append(observation)
        return None


class BatchMetricDefinition(Generic[Parameters, Request, OutcomeValue]):
    """A request builder for one deferred batch metric."""

    def __init__(
        self,
        function: Callable[Parameters, Request],
        *,
        evaluate: Callable[
            [list[Request]],
            list[OutcomeValue]
            | list[Outcome[OutcomeValue]]
            | list[OutcomeValue | Outcome[OutcomeValue]],
        ],
        id: str | None,
        gates: tuple[Any, ...],
        threshold: float | None,
        value_type: MetricValueType,
    ):
        self.id = _persisted_id(function, id)
        self.function: Callable[Parameters, Request] = function
        self.evaluate: Callable[
            [list[Request]],
            list[OutcomeValue]
            | list[Outcome[OutcomeValue]]
            | list[OutcomeValue | Outcome[OutcomeValue]],
        ] = evaluate
        self.threshold = threshold
        self.definition = ObservationMetricDefinition(
            name=self.id, value_type=value_type, gates=gates
        )
        update_wrapper(self, function)

    def __call__(
        self, *args: Parameters.args, **kwargs: Parameters.kwargs
    ) -> Request | None:
        context = active_context()
        if context is None:
            return self.function(*args, **kwargs)
        if context.execution is None:
            raise RuntimeError(
                f"test {context.test.id!r} must execute before metric {self.id!r}"
            )
        if self.id in context.seen_metric_ids:
            raise RuntimeError(
                f"test {context.test.id!r} calls metric {self.id!r} more than once"
            )
        bound = inspect.signature(self.function).bind(*args, **kwargs)
        bound.apply_defaults()
        measurement_arguments = _measurement_arguments(
            context=context,
            metric_id=self.id,
            arguments={
                name: value
                for name, value in bound.arguments.items()
                if name != "result"
            },
        )
        context.seen_metric_ids.add(self.id)
        context.metric_definitions[self.id] = self
        context.measurements.append(MeasurementCall(self.id, measurement_arguments))
        try:
            request = self.function(*args, **kwargs)
        except Exception as error:
            context.observations.append(_error(self.definition, error))
            return None
        context.batch_queues.setdefault(self, []).append(
            DeferredMetric(context.test.id, self, request)
        )
        return None


@overload
def test(
    function: Callable[[], Result], *, id: str | None = None
) -> TestDefinition[Result]: ...


@overload
def test(
    function: None = None, *, id: str | None = None
) -> Callable[[Callable[[], Result]], TestDefinition[Result]]: ...


def test(
    function: Callable[[], Result] | None = None, *, id: str | None = None
) -> TestDefinition[Result] | Callable[[Callable[[], Result]], TestDefinition[Result]]:
    """Decorate a zero-argument imperative evaluation test."""

    def decorate(candidate: Callable[[], Result]) -> TestDefinition[Result]:
        return TestDefinition(candidate, id=id)

    return decorate(function) if function is not None else decorate


@overload
def execution(
    function: Callable[Parameters, Result],
    *,
    id: str | None = None,
    codec: ResultCodec[Result] | None = None,
) -> ExecutionDefinition[Parameters, Result]: ...


@overload
def execution(
    function: None = None,
    *,
    id: str | None = None,
    codec: ResultCodec[Result] | None = None,
) -> Callable[
    [Callable[Parameters, Result]], ExecutionDefinition[Parameters, Result]
]: ...


def execution(
    function: Callable[Parameters, Result] | None = None,
    *,
    id: str | None = None,
    codec: ResultCodec[Result] | None = None,
) -> (
    ExecutionDefinition[Parameters, Result]
    | Callable[[Callable[Parameters, Result]], ExecutionDefinition[Parameters, Result]]
):
    """Decorate a synchronous keyword-only recorded execution."""

    def decorate(
        candidate: Callable[Parameters, Result]
    ) -> ExecutionDefinition[Parameters, Result]:
        return ExecutionDefinition(candidate, id=id, codec=codec)

    return decorate(function) if function is not None else decorate


def _metric_signature(function: Callable[..., Any], kind: str) -> None:
    _synchronous(function, kind)
    parameters = tuple(inspect.signature(function).parameters.values())
    if (
        not parameters
        or parameters[0].name != "result"
        or parameters[0].kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
    ):
        raise TypeError(f"{kind} {function.__name__!r} must take result first")
    if any(
        parameter.kind is not inspect.Parameter.KEYWORD_ONLY
        for parameter in parameters[1:]
    ):
        raise TypeError(
            f"{kind} {function.__name__!r} inputs after result must be keyword-only"
        )


def _metric_value_type(
    annotation: Any, function: Callable[..., Any]
) -> MetricValueType:
    inner = get_args(annotation)[0] if get_origin(annotation) is Outcome else annotation
    value_type = {bool: MetricValueType.BOOLEAN, float: MetricValueType.SCORE}.get(
        inner
    )
    if value_type is None:
        raise TypeError(
            f"{function.__name__!r} must be annotated to return bool, float, "
            "Outcome[bool] or Outcome[float]"
        )
    return value_type


def _validate_threshold(
    function: Callable[..., Any], value_type: MetricValueType, threshold: float | None
) -> None:
    if (threshold is None) is (value_type is MetricValueType.SCORE):
        raise ValueError(
            f"{function.__name__!r}: score metrics need a threshold and boolean "
            "metrics must not have one"
        )


def _validate_gates(
    function: Callable[..., Any], value_type: MetricValueType, gates: tuple[Any, ...]
) -> None:
    if value_type is MetricValueType.SCORE and any(
        isinstance(gate, RegressionLimit) for gate in gates
    ):
        raise ValueError(
            f"{function.__name__!r}: RegressionLimit is only valid for boolean metrics"
        )


def metric(
    *,
    gates: tuple[Any, ...] = (),
    id: str | None = None,
    threshold: float | None = None,
) -> Callable[
    [Callable[Parameters, OutcomeValue | Outcome[OutcomeValue]]],
    MetricDefinition[Parameters, OutcomeValue],
]:
    """Decorate a directly callable ordinary metric."""

    def decorate(
        function: Callable[Parameters, OutcomeValue | Outcome[OutcomeValue]],
    ) -> MetricDefinition[Parameters, OutcomeValue]:
        _metric_signature(function, "metric")
        value_type = _metric_value_type(_return_annotation(function), function)
        _validate_threshold(function, value_type, threshold)
        _validate_gates(function, value_type, gates)
        return MetricDefinition(
            function,
            id=id,
            gates=gates,
            threshold=threshold,
            value_type=value_type,
        )

    return decorate


def batch_metric(
    *,
    evaluate: Callable[
        [list[Request]],
        list[OutcomeValue]
        | list[Outcome[OutcomeValue]]
        | list[OutcomeValue | Outcome[OutcomeValue]],
    ],
    gates: tuple[Any, ...] = (),
    id: str | None = None,
    threshold: float | None = None,
) -> Callable[
    [Callable[Parameters, Request]],
    BatchMetricDefinition[Parameters, Request, OutcomeValue],
]:
    """Decorate a directly callable builder for one deferred batch metric."""

    _synchronous(evaluate, "batch evaluator")
    evaluator_parameters = tuple(inspect.signature(evaluate).parameters.values())
    if len(evaluator_parameters) != 1 or evaluator_parameters[0].kind in (
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        raise TypeError("batch evaluator must take one request list")
    returned = _return_annotation(evaluate)
    if get_origin(returned) is not list or len(get_args(returned)) != 1:
        raise TypeError(
            "batch evaluator must be annotated to return a list of outcomes"
        )
    value_type = _metric_value_type(get_args(returned)[0], evaluate)
    _validate_threshold(evaluate, value_type, threshold)

    def decorate(
        function: Callable[Parameters, Request],
    ) -> BatchMetricDefinition[Parameters, Request, OutcomeValue]:
        _metric_signature(function, "batch metric")
        if _return_annotation(function) is None:
            raise TypeError(
                f"batch metric {function.__name__!r} must have a request return annotation"
            )
        _validate_gates(function, value_type, gates)
        return BatchMetricDefinition(
            function,
            evaluate=evaluate,
            id=id,
            gates=gates,
            threshold=threshold,
            value_type=value_type,
        )

    return decorate
