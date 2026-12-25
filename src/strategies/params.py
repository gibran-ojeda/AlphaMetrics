"""Declarative strategy parameters: ``ParamSpec`` + strict validation into ``Params``.

Policy (deliberate): values outside ``[min, max]``, unknown keys, wrong types
and unknown choices raise ``ValueError`` with a message in Spanish; nothing is
silently clipped. The frontend knows every bound from the catalog, so an
out-of-range value is a bug or a hand-edited URL, and clipping it would show
the user results for parameters they did not ask for.

Lenient coercion (for query strings): ``"20"`` / ``20.0`` -> ``20`` for ints,
``"1.5"`` -> ``1.5`` for floats, ``"true"/"false"/"1"/"0"/"si"/"no"`` for
bools. Missing keys take the default.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

ParamKind = Literal["int", "float", "bool", "choice"]
ParamValue = int | float | bool | str

MAX_VISIBLE_PARAMS = 9
"""Most non-advanced parameters a strategy may show in the form."""

_TRUE = {"true", "1", "yes", "si", "sí", "on"}
_FALSE = {"false", "0", "no", "off"}


@dataclass(frozen=True)
class ParamSpec:
    """Declaration of one strategy parameter (drives validation and the UI form).

    Attributes
    ----------
    name : str
        Key in the params dict (snake_case).
    label : str
        Short label in Spanish for the form.
    kind : {"int", "float", "bool", "choice"}
        Value type.
    default : int, float, bool or str
        Default value (must itself be valid).
    min, max : float, optional
        Inclusive bounds for ``int`` / ``float``.
    step : float, optional
        UI step hint (not enforced).
    choices : tuple of str
        Allowed values for ``choice``.
    choice_labels : tuple of str
        Spanish labels for ``choices`` (same length) or empty.
    description : str
        One or two sentences in Spanish shown as help.
    group : str
        Optional UI group ("Señal", "Filtros", "Gestión"...).
    advanced : bool
        Fine-tuning parameter: the form hides it behind "Avanzado" (it still
        validates and is applied like any other). Every strategy shows at
        most :data:`MAX_VISIBLE_PARAMS` non-advanced parameters.
    """

    name: str
    label: str
    kind: ParamKind
    default: ParamValue
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    choice_labels: tuple[str, ...] = ()
    description: str = ""
    group: str = ""
    advanced: bool = False

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"invalid parameter name {self.name!r}")
        if self.kind not in ("int", "float", "bool", "choice"):
            raise ValueError(f"parameter {self.name!r}: unknown kind {self.kind!r}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"parameter {self.name!r}: a choice needs choices")
        if self.choice_labels and len(self.choice_labels) != len(self.choices):
            raise ValueError(f"parameter {self.name!r}: choice_labels must match choices")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"parameter {self.name!r}: min > max")
        self.coerce(self.default)  # the default must be valid

    def coerce(self, raw: Any) -> ParamValue:
        """Validate and convert one raw value.

        Raises
        ------
        ValueError
            On a wrong type, an out-of-range number or an unknown choice.
        """
        if self.kind == "bool":
            return _to_bool(self.name, raw)
        if self.kind == "choice":
            value = str(raw) if not isinstance(raw, bool) else None
            if value not in self.choices:
                raise ValueError(
                    f"parámetro '{self.name}': valor {raw!r} no permitido; "
                    f"opciones: {list(self.choices)}"
                )
            return value
        number: int | float = (
            _to_int(self.name, raw) if self.kind == "int" else _to_float(self.name, raw)
        )
        if (self.min is not None and number < self.min) or (
            self.max is not None and number > self.max
        ):
            raise ValueError(
                f"parámetro '{self.name}' = {number} fuera de rango [{self.min}, {self.max}]"
            )
        return number

    def to_dict(self) -> dict[str, Any]:
        """JSON description for the strategy selector / form."""
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "default": self.default,
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "choices": list(self.choices) or None,
            "choice_labels": list(self.choice_labels) or None,
            "description": self.description,
            "group": self.group or None,
            "advanced": self.advanced,
        }


def _to_bool(name: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _TRUE:
            return True
        if key in _FALSE:
            return False
    raise ValueError(f"parámetro '{name}': se esperaba un booleano, llegó {raw!r}")


def _to_float(name: str, raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"parámetro '{name}': se esperaba un número, llegó {raw!r}")
    try:
        value = float(raw.strip()) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"parámetro '{name}': se esperaba un número, llegó {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"parámetro '{name}': el valor debe ser finito, llegó {raw!r}")
    return value


def _to_int(name: str, raw: Any) -> int:
    value = _to_float(name, raw)
    if value != int(value):
        raise ValueError(f"parámetro '{name}': se esperaba un entero, llegó {raw!r}")
    return int(value)


class Params(Mapping[str, ParamValue]):
    """Validated, immutable parameter set with typed getters.

    Behaves as a read-only ``Mapping``; use ``get_int`` / ``get_float`` /
    ``get_bool`` / ``get_str`` in strategy code so mypy sees concrete types.
    """

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, ParamValue]) -> None:
        self._values: dict[str, ParamValue] = dict(values)

    def __getitem__(self, key: str) -> ParamValue:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"Params({self._values!r})"

    def get_int(self, name: str) -> int:
        """Value of an ``int`` parameter."""
        return int(self._values[name])

    def get_float(self, name: str) -> float:
        """Value of a numeric parameter as float."""
        return float(self._values[name])

    def get_bool(self, name: str) -> bool:
        """Value of a ``bool`` parameter."""
        return bool(self._values[name])

    def get_str(self, name: str) -> str:
        """Value of a ``choice`` parameter."""
        return str(self._values[name])

    def to_dict(self) -> dict[str, ParamValue]:
        """Plain ``dict`` copy (JSON-safe)."""
        return dict(self._values)


def resolve_params(specs: tuple[ParamSpec, ...], raw: Mapping[str, Any] | None) -> Params:
    """Merge raw values with the defaults and validate them against ``specs``.

    Parameters
    ----------
    specs : tuple of ParamSpec
        The strategy's declaration.
    raw : mapping or None
        User values (JSON body or query string); missing keys take defaults.

    Returns
    -------
    Params

    Raises
    ------
    ValueError
        On unknown keys or any invalid value (see module docstring).
    """
    raw = raw or {}
    known = {s.name for s in specs}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"parámetros desconocidos: {unknown}; válidos: {sorted(known)}")
    values: dict[str, ParamValue] = {}
    for spec in specs:
        values[spec.name] = spec.coerce(raw[spec.name] if spec.name in raw else spec.default)
    return Params(values)


__all__ = ["MAX_VISIBLE_PARAMS", "ParamKind", "ParamSpec", "ParamValue", "Params", "resolve_params"]
