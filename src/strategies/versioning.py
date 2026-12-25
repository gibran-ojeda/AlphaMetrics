"""Short, deterministic version id of a strategy configuration (params + code revision).

``params_version`` hashes a canonical form of the EFFECTIVE parameters (defaults
merged with the validated overrides, i.e. what :meth:`Strategy.resolve` returns),
the strategy id and ``code_rev`` (bumped by hand when the logic of a strategy
changes in a way that alters its signals). Two runs with the same version are
expected to produce the same signals on the same candles.

Canonical form: JSON with sorted keys and no whitespace; every number (``int``
or ``float``, numpy scalars included, ``bool`` excluded) becomes a ``float`` so
``2`` and ``2.0`` hash the same, and ``-0.0`` becomes ``0.0``. Non-finite
numbers are rejected. The id is the first 12 hex digits of its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

VERSION_LENGTH = 12
"""Hex digits of the version id."""


def _canonical_value(name: str, value: Any) -> bool | float | str | None:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, numbers.Real):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"parámetro '{name}': valor no finito {value!r}")
        return x + 0.0  # -0.0 -> 0.0
    raise TypeError(f"parámetro '{name}': tipo no versionable {type(value).__name__}")


def canonical_params(params: Mapping[str, Any]) -> dict[str, bool | float | str | None]:
    """Normalised copy of ``params`` used by :func:`params_version` (numbers as float)."""
    return {str(k): _canonical_value(str(k), v) for k, v in params.items()}


def params_version(strategy_id: str, params: Mapping[str, Any], code_rev: int) -> str:
    """Version id (12 hex chars) of a strategy, its effective params and its code revision.

    Parameters
    ----------
    strategy_id : str
        Strategy slug.
    params : mapping
        EFFECTIVE parameters (defaults + validated overrides, e.g. a
        :class:`~strategies.params.Params`). Key order does not
        matter; ``2`` and ``2.0`` are the same value.
    code_rev : int
        Revision of the strategy code (``Strategy.code_rev``, >= 1).

    Returns
    -------
    str
        First 12 hex digits of the SHA-256 of the canonical JSON.

    Raises
    ------
    ValueError
        On a non-finite number or a ``code_rev`` that is not a positive int.
    TypeError
        On a value that is not a bool, number, string or ``None``.
    """
    if isinstance(code_rev, bool) or not isinstance(code_rev, int) or code_rev < 1:
        raise ValueError(f"code_rev debe ser un entero >= 1, llegó {code_rev!r}")
    payload = {
        "strategy": str(strategy_id),
        "code_rev": int(code_rev),
        "params": canonical_params(params),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:VERSION_LENGTH]


__all__ = ["VERSION_LENGTH", "canonical_params", "params_version"]
