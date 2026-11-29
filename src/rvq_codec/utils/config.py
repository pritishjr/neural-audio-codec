from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml


def _unwrap_optional(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin in (Union, UnionType):
        non_none = [arg for arg in get_args(tp) if arg is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return tp


def from_dict[T](data: Mapping[str, Any], schema: type[T]) -> T:
    """Build a dataclass instance from a mapping, rejecting unknown or missing keys."""
    if not is_dataclass(schema):
        raise TypeError(f"Config schema must be a dataclass, got {schema!r}")
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected a mapping for {schema.__name__}, got {type(data).__name__}")

    schema_fields = {f.name: f for f in fields(schema)}
    unknown = sorted(set(data) - set(schema_fields))
    if unknown:
        raise ValueError(f"Unknown config key(s) for {schema.__name__}: {', '.join(unknown)}")

    type_hints = get_type_hints(schema)
    missing: list[str] = []
    kwargs: dict[str, Any] = {}

    for name, field in schema_fields.items():
        if name not in data:
            if field.default is MISSING and field.default_factory is MISSING:
                missing.append(name)
            continue

        value = data[name]
        target_type = _unwrap_optional(type_hints.get(name, Any))
        if value is not None:
            if isinstance(target_type, type) and is_dataclass(target_type):
                value = from_dict(value, target_type)
            elif get_origin(target_type) is tuple and isinstance(value, list):
                value = tuple(value)
        kwargs[name] = value

    if missing:
        raise ValueError(
            f"Missing required config key(s) for {schema.__name__}: {', '.join(missing)}"
        )

    return schema(**kwargs)


def load_config[T](path: str | Path, schema: type[T]) -> T:
    """Load a YAML file into a typed dataclass config, rejecting unknown keys."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected top-level YAML mapping in {path}, got {type(raw).__name__}")
    return from_dict(raw, schema)
