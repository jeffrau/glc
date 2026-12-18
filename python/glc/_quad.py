"""Lossless JSON exchange for the optional native binary128 engine."""
from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Context, Decimal, localcontext
from fractions import Fraction

from . import _native


class _Number(float):
    """Keep the solver token alongside the ordinary Python numeric view."""
    __slots__ = ("token",)

    def __new__(cls, token):
        obj = super().__new__(cls, token)
        obj.token = token
        return obj

    def __reduce__(self):
        return type(self), (self.token,)


def requested(cfg):
    return (cfg.get("arithmetic") == "quad"
            or cfg.get("expansion", {}).get("arithmetic") == "quad")


def loads(text):
    return json.loads(text, parse_float=_Number)


def load_result(text):
    data = json.loads(text)
    if isinstance(data, dict) and requested(data):
        return loads(text)
    return data


def dumps(data):
    """Keep number tokens unquoted and never route saved data through float."""
    def encode(x):
        if isinstance(x, _Number):
            return x.token
        if isinstance(x, Mapping):
            return "{" + ",".join(json.dumps(str(k)) + ":" + encode(v)
                                  for k, v in x.items()) + "}"
        if isinstance(x, (list, tuple)):
            return "[" + ",".join(encode(v) for v in x) + "]"
        if isinstance(x, float):
            # A float supplied in a Python mapping is an existing binary64
            # number. Reinterpreting its short repr as a decimal would change
            # the Hamiltonian slightly when switching precision.
            return encode(Decimal.from_float(x))
        if isinstance(x, Fraction):
            with localcontext() as ctx:
                ctx.prec = 80
                return encode(Decimal(x.numerator) / Decimal(x.denominator))
        if isinstance(x, Decimal):
            if not x.is_finite():
                raise ValueError("expected a finite quad input")
            text = str(x)
            return text if "." in text or "E" in text else text + ".0"
        if isinstance(x, complex):
            return encode([x.real, x.imag])
        if hasattr(x, "tolist"):
            return encode(x.tolist())
        return json.dumps(x, allow_nan=False)
    return encode(data)


def call(operation, data, *, progress=None, **options):
    if not _native.has_quad:
        raise ValueError("quad arithmetic requires a build with -DGLC_WITH_QUAD=ON")
    text = data if isinstance(data, str) else dumps(data)
    return loads(_native.quad_json(operation, text, dumps(options), progress))


def save(data, *, indent=2):
    if requested(data):
        return dumps(data)
    return json.dumps(data, indent=indent, allow_nan=False)


def weighted_moments(entries, order, divisor):
    """Reduce saved binary128 complex pairs before the one Python complex cast."""
    def number(x):
        if isinstance(x, _Number):
            value = Decimal(x.token)
        elif type(x) in (float, int):
            value = Decimal.from_float(x)
        else:
            raise ValueError("expected a finite [real, imaginary] pair")
        if not value.is_finite():
            raise ValueError("expected a finite [real, imaginary] pair")
        return value

    # Keep enough digits for products of solver tokens and binary64 weights.
    with localcontext(Context(prec=80)):
        real = [Decimal(0)] * (order + 1)
        imag = real.copy()
        for row, weight in entries:
            a, b = number(weight.real), number(weight.imag)
            for k, pair in enumerate(row):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("expected a finite [real, imaginary] pair")
                x, y = map(number, pair)
                real[k] += a*x - b*y
                imag[k] += a*y + b*x
        return tuple(complex(x/divisor, y/divisor) for x, y in zip(real, imag))
