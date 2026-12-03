"""Pydantic v2 compatibility layer for Meridian BI.

Uses real ``pydantic`` v2 whenever installed in the runtime environment.
In hermetic stdlib-only containers (where third-party wheels are unavailable),
provides a strict Pydantic v2-compatible validation engine enforcing:
  - ``ConfigDict(extra="forbid" | "ignore" | "allow", frozen=bool)``
  - ``Field(default, default_factory, min_length, max_length, ge, le, gt, lt, pattern)``
  - ``Enum``, ``Literal``, ``Optional``/``Union``, ``list[T]``, ``tuple[...]``,
    ``dict[K, V]``, ``datetime`` ISO parsing, and nested ``BaseModel`` coercion
  - ``@field_validator(..., mode="before"|"after")``
  - ``@model_validator(mode="before"|"after")``
  - ``model_validate``, ``model_dump(mode="python"|"json")``, ``model_dump_json``,
    ``model_copy``, equality, and ``copy.deepcopy``
"""

from __future__ import annotations

import copy
import json
import re
import sys
import types
from collections.abc import Mapping
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

try:  # pragma: no cover - active when pydantic v2 is installed
    import pydantic as _pydantic

    if int(_pydantic.__version__.split(".", 1)[0]) < 2:
        raise ImportError("Pydantic v2+ is required")

    from pydantic import (
        BaseModel,
        ConfigDict,
        Field,
        ValidationError,
        field_validator,
        model_validator,
    )

    HAS_PYDANTIC = True
except Exception:  # pragma: no cover - active in hermetic stdlib-only environments
    HAS_PYDANTIC = False

    _MISSING = object()

    class ValidationError(ValueError):
        """Pydantic v2-compatible validation error."""

        def __init__(self, errors: list[dict[str, Any]], model_name: str = "Model") -> None:
            self._errors = errors
            self.model_name = model_name
            lines = [f"{len(errors)} validation error(s) for {model_name}"]
            for err in errors:
                loc = ".".join(str(p) for p in err.get("loc", ()))
                lines.append(f"  {loc}: {err.get('msg', 'invalid value')} ({err.get('type', 'value_error')})")
            super().__init__("\n".join(lines))

        def errors(self) -> list[dict[str, Any]]:
            return list(self._errors)

    def ConfigDict(**kwargs: Any) -> dict[str, Any]:
        cfg = {
            "extra": "ignore",
            "frozen": False,
            "populate_by_name": False,
            "use_enum_values": False,
        }
        cfg.update(kwargs)
        return cfg

    class FieldInfo:
        __slots__ = (
            "default",
            "default_factory",
            "min_length",
            "max_length",
            "ge",
            "le",
            "gt",
            "lt",
            "pattern",
            "description",
            "alias",
        )

        def __init__(
            self,
            default: Any = _MISSING,
            *,
            default_factory: Any = None,
            min_length: int | None = None,
            max_length: int | None = None,
            ge: int | float | None = None,
            le: int | float | None = None,
            gt: int | float | None = None,
            lt: int | float | None = None,
            pattern: str | None = None,
            description: str | None = None,
            alias: str | None = None,
        ) -> None:
            self.default = default
            self.default_factory = default_factory
            self.min_length = min_length
            self.max_length = max_length
            self.ge = ge
            self.le = le
            self.gt = gt
            self.lt = lt
            self.pattern = pattern
            self.description = description
            self.alias = alias

    def Field(
        default: Any = _MISSING,
        *,
        default_factory: Any = None,
        min_length: int | None = None,
        max_length: int | None = None,
        ge: int | float | None = None,
        le: int | float | None = None,
        gt: int | float | None = None,
        lt: int | float | None = None,
        pattern: str | None = None,
        description: str | None = None,
        alias: str | None = None,
        **_: Any,
    ) -> Any:
        return FieldInfo(
            default=default,
            default_factory=default_factory,
            min_length=min_length,
            max_length=max_length,
            ge=ge,
            le=le,
            gt=gt,
            lt=lt,
            pattern=pattern,
            description=description,
            alias=alias,
        )

    def field_validator(*fields: str, mode: Literal["before", "after"] = "after") -> Any:
        def decorator(fn: Any) -> Any:
            target = fn.__func__ if isinstance(fn, classmethod) else fn
            existing = list(getattr(target, "__meridian_field_validators__", ()))
            existing.append((fields, mode))
            setattr(target, "__meridian_field_validators__", tuple(existing))
            return fn

        return decorator

    def model_validator(*, mode: Literal["before", "after"] = "after") -> Any:
        def decorator(fn: Any) -> Any:
            target = fn.__func__ if isinstance(fn, classmethod) else fn
            setattr(target, "__meridian_model_validator__", mode)
            return fn

        return decorator

    def _is_none_type(tp: Any) -> bool:
        return tp is type(None)

    def _coerce_value(tp: Any, value: Any, loc: tuple[Any, ...]) -> Any:
        if tp is Any or tp is object:
            return value

        origin = get_origin(tp)
        args = get_args(tp)

        # Union / Optional / PEP 604 X | Y
        if origin is Union or origin is types.UnionType:
            if value is None and any(_is_none_type(a) for a in args):
                return None
            non_none = [a for a in args if not _is_none_type(a)]
            # First pass: exact type matches where applicable
            for branch in non_none:
                if isinstance(branch, type) and not issubclass(branch, bool):
                    if isinstance(value, branch) and not (branch in (int, float) and isinstance(value, bool)):
                        return value
            last_err: Exception | None = None
            for branch in non_none:
                try:
                    return _coerce_value(branch, value, loc)
                except (ValueError, TypeError, ValidationError) as exc:
                    last_err = exc
            raise ValueError(f"Value {value!r} does not match {tp}: {last_err}")

        if _is_none_type(tp):
            if value is None:
                return None
            raise ValueError(f"Expected None, got {type(value).__name__}")

        # Literal[...]
        if origin is Literal:
            for allowed in args:
                if type(value) is type(allowed) and value == allowed:
                    return value
                if isinstance(allowed, Enum) and value == allowed.value:
                    return allowed
            raise ValueError(f"Input should be one of {args!r}, got {value!r}")

        # list[T]
        if origin is list or tp is list:
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"Input should be a valid list, got {type(value).__name__}")
            item_tp = args[0] if args else Any
            return [_coerce_value(item_tp, item, (*loc, idx)) for idx, item in enumerate(value)]

        # tuple[...]
        if origin is tuple or tp is tuple:
            if not isinstance(value, (tuple, list)):
                raise ValueError(f"Input should be a valid tuple, got {type(value).__name__}")
            if not args:
                return tuple(value)
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(_coerce_value(args[0], item, (*loc, idx)) for idx, item in enumerate(value))
            if len(value) != len(args):
                raise ValueError(f"Tuple should have {len(args)} items, got {len(value)}")
            return tuple(_coerce_value(t, item, (*loc, idx)) for idx, (t, item) in enumerate(zip(args, value)))

        # dict[K, V]
        if origin is dict or tp is dict:
            if not isinstance(value, Mapping):
                raise ValueError(f"Input should be a valid dict, got {type(value).__name__}")
            key_tp = args[0] if len(args) >= 1 else Any
            val_tp = args[1] if len(args) >= 2 else Any
            out: dict[Any, Any] = {}
            for k, v in value.items():
                ck = _coerce_value(key_tp, k, (*loc, k))
                cv = _coerce_value(val_tp, v, (*loc, ck))
                out[ck] = cv
            return out

        # set[T] / frozenset[T]
        if origin in (set, frozenset) or tp in (set, frozenset):
            if not isinstance(value, (set, frozenset, list, tuple)):
                raise ValueError(f"Input should be a valid set, got {type(value).__name__}")
            item_tp = args[0] if args else Any
            target = set if (origin is set or tp is set) else frozenset
            return target(_coerce_value(item_tp, item, loc) for item in value)

        # Nested BaseModel
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            if isinstance(value, tp):
                return value
            if isinstance(value, Mapping):
                return tp.model_validate(dict(value))
            raise ValueError(f"Input should be a valid {tp.__name__} or dict")

        # Enum
        if isinstance(tp, type) and issubclass(tp, Enum):
            if isinstance(value, tp):
                return value
            try:
                return tp(value)
            except Exception as exc:
                raise ValueError(f"Input should be a valid {tp.__name__}: {exc}") from exc

        # datetime
        if tp is datetime:
            if isinstance(value, datetime):
                return value
            if isinstance(value, str):
                try:
                    return datetime.fromisoformat(value.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise ValueError(f"Invalid ISO datetime string: {value!r}") from exc
            raise ValueError(f"Input should be a valid datetime, got {type(value).__name__}")

        # bool (must check before int)
        if tp is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in {"true", "false"}:
                return value.lower() == "true"
            raise ValueError(f"Input should be a valid boolean, got {value!r}")

        # int
        if tp is int:
            if isinstance(value, bool):
                raise ValueError("Input should be a valid integer, not bool")
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
                return int(value.strip())
            raise ValueError(f"Input should be a valid integer, got {value!r}")

        # float
        if tp is float:
            if isinstance(value, bool):
                raise ValueError("Input should be a valid float, not bool")
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value.strip())
                except ValueError:
                    pass
            raise ValueError(f"Input should be a valid float, got {value!r}")

        # str
        if tp is str:
            if isinstance(value, str):
                return value
            raise ValueError(f"Input should be a valid string, got {type(value).__name__}")

        if isinstance(tp, type) and isinstance(value, tp):
            return value

        return value

    def _check_field_constraints(name: str, value: Any, finfo: FieldInfo) -> None:
        if value is None:
            return
        if finfo.min_length is not None and len(value) < finfo.min_length:
            raise ValueError(
                f"{name} should have at least {finfo.min_length} item(s)/char(s), got {len(value)}"
            )
        if finfo.max_length is not None and len(value) > finfo.max_length:
            raise ValueError(
                f"{name} should have at most {finfo.max_length} item(s)/char(s), got {len(value)}"
            )
        if finfo.ge is not None and value < finfo.ge:
            raise ValueError(f"{name} should be >= {finfo.ge}, got {value}")
        if finfo.le is not None and value > finfo.le:
            raise ValueError(f"{name} should be <= {finfo.le}, got {value}")
        if finfo.gt is not None and value <= finfo.gt:
            raise ValueError(f"{name} should be > {finfo.gt}, got {value}")
        if finfo.lt is not None and value >= finfo.lt:
            raise ValueError(f"{name} should be < {finfo.lt}, got {value}")
        if finfo.pattern is not None:
            if not isinstance(value, str) or re.search(finfo.pattern, value) is None:
                raise ValueError(f"{name} should match pattern {finfo.pattern!r}, got {value!r}")

    def _serialize_value(value: Any, mode: str) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode=mode)
        if isinstance(value, Enum):
            return value.value if mode == "json" else value
        if isinstance(value, datetime):
            return value.isoformat() if mode == "json" else value
        if isinstance(value, list):
            return [_serialize_value(v, mode) for v in value]
        if isinstance(value, tuple):
            items = [_serialize_value(v, mode) for v in value]
            return items if mode == "json" else tuple(items)
        if isinstance(value, dict):
            return {k: _serialize_value(v, mode) for k, v in value.items()}
        if isinstance(value, (set, frozenset)):
            items = [_serialize_value(v, mode) for v in value]
            return items if mode == "json" else type(value)(items)
        return value

    class _BaseModelMeta(type):
        def __new__(mcls, name: str, bases: tuple[type, ...], namespace: dict[str, Any]) -> type:
            cls = super().__new__(mcls, name, bases, namespace)

            # Merge model_config along MRO
            merged_config = ConfigDict()
            for base in reversed(cls.__mro__):
                cfg = getattr(base, "model_config", None)
                if isinstance(cfg, Mapping):
                    merged_config.update(cfg)
            cls.model_config = merged_config

            # Collect field declarations & defaults along MRO
            fields: dict[str, FieldInfo] = {}
            for base in reversed(cls.__mro__):
                base_ann = base.__dict__.get("__annotations__", {})
                for fname in base_ann:
                    if fname.startswith("_") or fname == "model_config":
                        continue
                    if fname in base.__dict__:
                        raw = base.__dict__[fname]
                        if isinstance(raw, FieldInfo):
                            fields[fname] = raw
                        else:
                            fields[fname] = FieldInfo(default=raw)
                    elif fname not in fields:
                        fields[fname] = FieldInfo(default=_MISSING)
            cls.__meridian_fields__ = fields
            cls.__meridian_resolved_hints__ = None

            # Collect field and model validators along MRO
            before_field_vals: dict[str, list[Any]] = {}
            after_field_vals: dict[str, list[Any]] = {}
            before_model_vals: list[Any] = []
            after_model_vals: list[Any] = []
            seen_funcs: set[int] = set()
            for base in reversed(cls.__mro__):
                for attr_name, raw_attr in base.__dict__.items():
                    func = raw_attr.__func__ if isinstance(raw_attr, classmethod) else raw_attr
                    if not callable(func) or id(func) in seen_funcs:
                        continue
                    fvals = getattr(func, "__meridian_field_validators__", None)
                    if fvals:
                        seen_funcs.add(id(func))
                        for target_fields, mode in fvals:
                            bucket = before_field_vals if mode == "before" else after_field_vals
                            for tf in target_fields:
                                bucket.setdefault(tf, []).append((raw_attr, func))
                    mval = getattr(func, "__meridian_model_validator__", None)
                    if mval:
                        seen_funcs.add(id(func))
                        if mval == "before":
                            before_model_vals.append((raw_attr, func))
                        else:
                            after_model_vals.append((raw_attr, func))

            cls.__meridian_before_field_validators__ = before_field_vals
            cls.__meridian_after_field_validators__ = after_field_vals
            cls.__meridian_before_model_validators__ = before_model_vals
            cls.__meridian_after_model_validators__ = after_model_vals
            return cls

    class BaseModel(metaclass=_BaseModelMeta):
        """Strict Pydantic v2-compatible BaseModel fallback."""

        model_config = ConfigDict()

        @classmethod
        def _get_resolved_hints(cls) -> dict[str, Any]:
            if cls.__meridian_resolved_hints__ is not None:
                return cls.__meridian_resolved_hints__
            hints: dict[str, Any] = {}
            for base in reversed(cls.__mro__):
                if base is object or base is BaseModel:
                    continue
                mod = sys.modules.get(base.__module__)
                globalns: dict[str, Any] = {"Any": Any, "Literal": Literal, "Union": Union}
                if mod is not None:
                    globalns.update(mod.__dict__)
                raw_anns = base.__dict__.get("__annotations__", {})
                for fname, ann in raw_anns.items():
                    if fname not in cls.__meridian_fields__:
                        continue
                    if isinstance(ann, str):
                        try:
                            hints[fname] = eval(ann, globalns)  # noqa: S307 - resolving PEP 563 type annotations
                        except Exception:
                            hints[fname] = Any
                    else:
                        hints[fname] = ann
            cls.__meridian_resolved_hints__ = hints
            return hints

        def __init__(self, **data: Any) -> None:
            cls = self.__class__
            raw_data: Any = dict(data)

            # 1. Model-level before validators
            for raw_attr, func in cls.__meridian_before_model_validators__:
                try:
                    raw_data = func(cls, raw_data)
                except ValidationError:
                    raise
                except Exception as exc:
                    raise ValidationError(
                        [{"loc": (), "msg": str(exc), "type": "value_error"}],
                        cls.__name__,
                    ) from exc

            if not isinstance(raw_data, Mapping):
                raise ValidationError(
                    [{"loc": (), "msg": "Input must be a mapping", "type": "model_type"}],
                    cls.__name__,
                )

            errors: list[dict[str, Any]] = []
            fields = cls.__meridian_fields__
            hints = cls._get_resolved_hints()
            extra_mode = cls.model_config.get("extra", "ignore")

            # Resolve aliases
            alias_map: dict[str, str] = {}
            for fname, finfo in fields.items():
                if finfo.alias:
                    alias_map[finfo.alias] = fname

            normalized_input: dict[str, Any] = {}
            extra_values: dict[str, Any] = {}
            for key, val in raw_data.items():
                if key in fields:
                    normalized_input[key] = val
                elif key in alias_map:
                    normalized_input[alias_map[key]] = val
                else:
                    if extra_mode == "forbid":
                        errors.append(
                            {
                                "loc": (key,),
                                "msg": f"Extra inputs are not permitted: {key!r}",
                                "type": "extra_forbidden",
                            }
                        )
                    elif extra_mode == "allow":
                        extra_values[key] = val

            resolved_values: dict[str, Any] = {}
            for fname, finfo in fields.items():
                if fname in normalized_input:
                    val = normalized_input[fname]
                elif finfo.default_factory is not None:
                    val = finfo.default_factory()
                elif finfo.default is not _MISSING:
                    val = copy.deepcopy(finfo.default)
                else:
                    errors.append(
                        {
                            "loc": (fname,),
                            "msg": "Field required",
                            "type": "missing",
                        }
                    )
                    continue

                # Field-level before validators
                field_failed = False
                for _, func in cls.__meridian_before_field_validators__.get(fname, ()):
                    try:
                        val = func(cls, val)
                    except Exception as exc:
                        errors.append({"loc": (fname,), "msg": str(exc), "type": "value_error"})
                        field_failed = True
                        break
                if field_failed:
                    continue

                # Type coercion & validation
                tp = hints.get(fname, Any)
                try:
                    val = _coerce_value(tp, val, (fname,))
                except ValidationError as exc:
                    for sub in exc.errors():
                        errors.append(
                            {
                                "loc": (fname, *sub.get("loc", ())),
                                "msg": sub.get("msg", "invalid value"),
                                "type": sub.get("type", "value_error"),
                            }
                        )
                    continue
                except Exception as exc:
                    errors.append({"loc": (fname,), "msg": str(exc), "type": "value_error"})
                    continue

                # Numeric / length / regex Field constraints
                try:
                    _check_field_constraints(fname, val, finfo)
                except Exception as exc:
                    errors.append({"loc": (fname,), "msg": str(exc), "type": "value_error"})
                    continue

                # Field-level after validators
                for _, func in cls.__meridian_after_field_validators__.get(fname, ()):
                    try:
                        val = func(cls, val)
                    except Exception as exc:
                        errors.append({"loc": (fname,), "msg": str(exc), "type": "value_error"})
                        field_failed = True
                        break
                if field_failed:
                    continue

                resolved_values[fname] = val

            if errors:
                raise ValidationError(errors, cls.__name__)

            object.__setattr__(self, "__meridian_initializing__", True)
            try:
                for fname, val in resolved_values.items():
                    object.__setattr__(self, fname, val)
                for ename, eval_ in extra_values.items():
                    object.__setattr__(self, ename, eval_)
                object.__setattr__(self, "__meridian_extra__", extra_values)

                # Model-level after validators
                for _, func in cls.__meridian_after_model_validators__:
                    try:
                        result = func(self)
                        if result is not None and result is not self:
                            # Copy over fields if validator returned a replacement instance
                            for fname in fields:
                                object.__setattr__(self, fname, getattr(result, fname))
                    except ValidationError:
                        raise
                    except Exception as exc:
                        raise ValidationError(
                            [{"loc": (), "msg": str(exc), "type": "value_error"}],
                            cls.__name__,
                        ) from exc
            finally:
                object.__setattr__(self, "__meridian_initializing__", False)

        def __setattr__(self, name: str, value: Any) -> None:
            if (
                self.model_config.get("frozen", False)
                and not self.__dict__.get("__meridian_initializing__", False)
            ):
                raise ValidationError(
                    [{"loc": (name,), "msg": "Instance is frozen", "type": "frozen_instance"}],
                    self.__class__.__name__,
                )
            object.__setattr__(self, name, value)

        def __delattr__(self, name: str) -> None:
            if self.model_config.get("frozen", False):
                raise ValidationError(
                    [{"loc": (name,), "msg": "Instance is frozen", "type": "frozen_instance"}],
                    self.__class__.__name__,
                )
            object.__delattr__(self, name)

        @classmethod
        def model_validate(cls, obj: Any) -> Any:
            if isinstance(obj, cls):
                return obj
            if isinstance(obj, Mapping):
                return cls(**dict(obj))
            raise ValidationError(
                [{"loc": (), "msg": f"Expected {cls.__name__} or mapping", "type": "model_type"}],
                cls.__name__,
            )

        def model_dump(
            self,
            *,
            mode: Literal["python", "json"] = "python",
            exclude_none: bool = False,
        ) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for fname in self.__class__.__meridian_fields__:
                val = getattr(self, fname)
                if exclude_none and val is None:
                    continue
                out[fname] = _serialize_value(val, mode)
            for ename, eval_ in self.__dict__.get("__meridian_extra__", {}).items():
                if exclude_none and eval_ is None:
                    continue
                out[ename] = _serialize_value(eval_, mode)
            return out

        def model_dump_json(self, *, exclude_none: bool = False) -> str:
            return json.dumps(self.model_dump(mode="json", exclude_none=exclude_none))

        def model_copy(
            self,
            *,
            update: Mapping[str, Any] | None = None,
            deep: bool = False,
        ) -> Any:
            cls = self.__class__
            data = {
                fname: (copy.deepcopy(getattr(self, fname)) if deep else getattr(self, fname))
                for fname in cls.__meridian_fields__
            }
            if update:
                data.update(update)
            new_obj = cls.__new__(cls)
            object.__setattr__(new_obj, "__meridian_initializing__", True)
            try:
                for fname, val in data.items():
                    object.__setattr__(new_obj, fname, val)
                extra = self.__dict__.get("__meridian_extra__", {})
                object.__setattr__(
                    new_obj,
                    "__meridian_extra__",
                    copy.deepcopy(extra) if deep else dict(extra),
                )
            finally:
                object.__setattr__(new_obj, "__meridian_initializing__", False)
            return new_obj

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            cls = self.__class__
            new_obj = cls.__new__(cls)
            memo[id(self)] = new_obj
            object.__setattr__(new_obj, "__meridian_initializing__", True)
            try:
                for fname in cls.__meridian_fields__:
                    object.__setattr__(new_obj, fname, copy.deepcopy(getattr(self, fname), memo))
                extra = copy.deepcopy(self.__dict__.get("__meridian_extra__", {}), memo)
                object.__setattr__(new_obj, "__meridian_extra__", extra)
                for ename, eval_ in extra.items():
                    object.__setattr__(new_obj, ename, eval_)
            finally:
                object.__setattr__(new_obj, "__meridian_initializing__", False)
            return new_obj

        def __eq__(self, other: object) -> bool:
            if type(self) is not type(other):
                return False
            return self.model_dump(mode="python") == other.model_dump(mode="python")

        def __repr__(self) -> str:
            parts = ", ".join(
                f"{fname}={getattr(self, fname)!r}"
                for fname in self.__class__.__meridian_fields__
            )
            return f"{self.__class__.__name__}({parts})"


__all__ = [
    "HAS_PYDANTIC",
    "BaseModel",
    "ConfigDict",
    "Field",
    "ValidationError",
    "field_validator",
    "model_validator",
]
