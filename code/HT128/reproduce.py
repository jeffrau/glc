"""Tucker, Eqs. (4), (7), (9). Longitudinal moments of a spin-half XXZ chain."""
import json
from fractions import Fraction
import glc
import numpy as np

spin = dict(x=np.array([[0, 1], [1, 0]]) / 2,
            y=np.array([[0, -1j], [1j, 0]]) / 2,
            z=np.diag([1, -1]) / 2)
# The label and probabilities identify the site, shared bond or independent bonds.
data = {}
for dilution, cp, cz in [
    ("site", 1, 1), ("site", Fraction(2, 3), 1), ("site", Fraction(1, 2), 1),
    ("bond", Fraction(1, 2), 1),
    ("split", Fraction(1, 2), Fraction(1, 2)),
    ("split", Fraction(1, 2), 1), ("split", 1, Fraction(1, 2)),
    ("split", Fraction(1, 3), Fraction(1, 2)),
    ("split", Fraction(1, 2), Fraction(1, 3)),
]:
    if dilution == "site":
        # Extra inert states realize the site occupation in the product trace.
        n = int(2 / cp)
        op = {k: np.pad(v, ((0, n-2), (0, n-2))) for k, v in spin.items()}
        left = op.copy()
    else:
        # Projectors on the outgoing bond. The shared model uses one variable.
        xy = np.diag([1] + [0] * (cp.denominator - 1))
        z = np.diag([1] + [0] * (cz.denominator - 1))
        if dilution == "bond":
            z = xy
        else:
            xy, z = np.kron(xy, np.eye(len(z))), np.kron(np.eye(len(xy)), z)
        op = {k: np.kron(np.eye(len(z)), v) for k, v in spin.items()}
        left = {k: np.kron(z if k == "z" else xy, v) for k, v in spin.items()}

    for g in (Fraction(1, 2), 1, 2):
        model = glc.model()
        operators = op | {"left"+k: v for k, v in left.items()}
        a = model.add_local(np.zeros_like(op["z"]), operators)
        for k in "xyz":
            model.add_product(a, "left"+k, a, k, [1], -float(g) if k == "z" else -1)
        calc = glc.frequency_moments(model, order=6)
        calc.add_observable("z", glc.operator(a, "z"))
        result = calc.run(threads=1)
        for q in (6, 4, 2):
            mu = result.frequency_moments("z", momentum=[1/q], per="cell")
            data[f"{dilution},{cp},{cz},{g},{q}"] = mu.real[6]

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
