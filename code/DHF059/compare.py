"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5e9f93503a0541d7de0692d4004c61d5a1235d58abc8b026ffcaf699ed96504e"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")

import sympy as sp

with open("result.json") as f:
    data = json.load(f)

def biased_roots(a, bias, p, q, r):
    # Keep the input decimals exact so nearby zeros remain distinguishable.
    x = sp.Symbol("x")
    f = sp.Poly.from_list([sp.Rational(str(c)) for c in reversed(a)], x)
    bias = sp.Rational(str(bias))
    # P f + Q f′ = R. Degrees 0 through r are absorbed by R.
    cols = [g*sp.Poly(x**i, x) for g, d in [(f, p), (f.diff(), q)] for i in range(d+1)]
    mat = sp.Matrix([[g.nth(i) for g in cols] for i in range(r+1, 8)])
    def split(v):
        return sp.Poly.from_list(v[:p+1][::-1], x), sp.Poly.from_list(v[p+1:][::-1], x)
    u, v = mat.nullspace()
    P, Q = split(u)
    U, V = split(v)
    # Enforce Q(z) = 0 and P(z) + bias Q′(z) = 0.
    det = (P + bias*Q.diff())*V - (U + bias*V.diff())*Q
    for (lo, hi), _ in det.intervals(inf=0, eps=sp.Rational("1e-36")):
        z = (lo+hi)/2
        if z <= 0:
            continue
        C, D = split(V.eval(z)*u - Q.eval(z)*v)
        R = C*f + D*f.diff()
        norm = sum(c*c for c in C.all_coeffs()+D.all_coeffs()) + sum(R.nth(i)**2 for i in range(r+1))
        slope = D.diff().eval(z)
        if not norm or D.eval(0)**2 < norm*sp.Rational("1e-20") or slope**2 < norm*sp.Rational("1e-18"):
            continue
        assert abs(-C.eval(z)/slope-bias) < sp.Rational("1e-16")
        # Divide out this zero before looking for an earlier singularity.
        other = D.div(sp.Poly(x-z, x))[0]
        if not other.count_roots(0, z):
            yield float(z)

target = float(rows[0]["source"])  # Approximate location only, no quoted uncertainty.
with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["channel", "bias", "P", "Q", "R", "paper", "root", "difference"])
    assert len(data["chi"]) == len(data["gap"]) == 9
    for name, bias in [("chi", -1.4), ("gap", 0.71)]:
        # R = −1 denotes a homogeneous equation.
        for deg in [(2, 3, 2), (3, 2, 2), (2, 2, 3), (3, 5, -1), (4, 4, -1), (5, 3, -1)]:
            roots = list(biased_roots(data[name], bias, *deg))
            for root in roots or [None]:
                out.writerow([name, bias, *deg, target, root, root-target if root is not None else None])
