from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, Union, cast, get_args, get_origin

from pydantic import BaseModel, TypeAdapter

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

__all__ = ("ResultCodec",)

Result = TypeVar("Result")


class ResultCodec(Protocol[Result]):
    """Encode execution results into artifacts and reconstruct them for replay."""

    def encode(self, value: Result) -> Any: ...

    def decode(self, value: Any) -> Result: ...


def _json_annotation(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if annotation in (str, int, float, bool, NoneType):
        return True
    if origin in (Union, UnionType):
        return all(_json_annotation(member) for member in get_args(annotation))
    if origin is list:
        return len(get_args(annotation)) == 1 and _json_annotation(
            get_args(annotation)[0]
        )
    if origin is dict:
        key, value = get_args(annotation)
        return key is str and _json_annotation(value)
    return False


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise TypeError(f"value is not JSON-serializable: {error}") from error


class JsonResultCodec:
    def __init__(self, annotation: Any):
        self._adapter = TypeAdapter(annotation)

    def encode(self, value: Any) -> Any:
        encoded = _json_copy(value)
        decoded = self.decode(encoded)
        if type(decoded) is not type(value) or decoded != value:
            raise TypeError("JSON result does not round-trip to the original value")
        return encoded

    def decode(self, value: Any) -> Any:
        return self._adapter.validate_python(_json_copy(value))


class DataclassResultCodec:
    def __init__(self, result_type: type[Any]):
        self._result_type = result_type

    def encode(self, value: Any) -> Any:
        if type(value) is not self._result_type or not is_dataclass(value):
            raise TypeError(f"expected {self._result_type.__name__} result")
        encoded = _json_copy(asdict(cast("DataclassInstance", value)))
        if self.decode(encoded) != value:
            raise TypeError(
                f"{self._result_type.__name__} cannot be reconstructed from its "
                "encoded fields; provide an explicit codec"
            )
        return encoded

    def decode(self, value: Any) -> Any:
        if not isinstance(value, dict):
            raise TypeError(f"encoded {self._result_type.__name__} must be an object")
        try:
            return self._result_type(**value)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"could not decode {self._result_type.__name__}: {error}"
            ) from error


class PydanticResultCodec:
    def __init__(self, result_type: type[BaseModel]):
        self._result_type = result_type

    def encode(self, value: BaseModel) -> Any:
        if type(value) is not self._result_type:
            raise TypeError(f"expected {self._result_type.__name__} result")
        encoded = _json_copy(value.model_dump(mode="json"))
        if self.decode(encoded) != value:
            raise TypeError("Pydantic result does not round-trip to the original value")
        return encoded

    def decode(self, value: Any) -> BaseModel:
        return self._result_type.model_validate(value)


def codec_for(
    annotation: Any, codec: ResultCodec[Result] | None
) -> ResultCodec[Result]:
    """Resolve an explicit or built-in codec for an execution return annotation."""

    if codec is not None:
        if not callable(getattr(codec, "encode", None)) or not callable(
            getattr(codec, "decode", None)
        ):
            raise TypeError("execution codec must define encode() and decode()")
        return codec
    if _json_annotation(annotation):
        return cast(ResultCodec[Result], JsonResultCodec(annotation))
    if isinstance(annotation, type) and is_dataclass(annotation):
        return cast(ResultCodec[Result], DataclassResultCodec(annotation))
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return cast(ResultCodec[Result], PydanticResultCodec(annotation))
    raise TypeError(
        "execution return annotation is unsupported; provide an explicit codec"
    )


def canonical_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-native canonical copy of callable arguments."""

    encoded = _json_copy(dict(arguments))
    if not isinstance(encoded, dict):  # pragma: no cover - dict always remains a dict
        raise TypeError("arguments must encode to an object")
    return encoded
