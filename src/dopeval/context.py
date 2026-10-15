from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Literal

from dopeval.metrics import MetricObservation


@dataclass(frozen=True)
class ExecutionRecord:
    """The encoded execution performed by one imperative test."""

    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass(frozen=True)
class MeasurementCall:
    """One metric invocation in an imperative test."""

    metric: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class DeferredMetric:
    """A request queued for a batch metric by one test."""

    test_id: str
    metric: Any
    request: Any


@dataclass
class EvaluationContext:
    """Task-local mutable state for one imperative test invocation."""

    test: Any
    mode: Literal["live", "replay"] = "live"
    replay_execution: ExecutionRecord | None = None
    execution: ExecutionRecord | None = None
    observations: list[MetricObservation] = field(default_factory=list)
    measurements: list[MeasurementCall] = field(default_factory=list)
    seen_metric_ids: set[str] = field(default_factory=set)
    metric_definitions: dict[str, Any] = field(default_factory=dict)
    batch_queues: dict[Any, list[DeferredMetric]] = field(default_factory=dict)
    test_started: bool = False


_ACTIVE_CONTEXT: ContextVar[EvaluationContext | None] = ContextVar(
    "dopeval_evaluation_context", default=None
)


def active_context() -> EvaluationContext | None:
    """Return the active evaluation context, if this task is evaluating a test."""

    return _ACTIVE_CONTEXT.get()


def set_context(context: EvaluationContext) -> Token[EvaluationContext | None]:
    """Install ``context`` and return the token needed to reset it."""

    return _ACTIVE_CONTEXT.set(context)


def reset_context(token: Token[EvaluationContext | None]) -> None:
    """Restore the context state represented by ``token``."""

    _ACTIVE_CONTEXT.reset(token)


@contextmanager
def evaluation_context(
    context: EvaluationContext,
) -> Iterator[EvaluationContext]:
    """Install an evaluation context and always restore the previous state."""

    token = set_context(context)
    try:
        yield context
    finally:
        reset_context(token)
