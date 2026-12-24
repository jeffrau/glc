import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "figure-reference.csv": "bb277bc9e8e488919f664bab6a62f1775e9e4c02c6be26c25145f5bed0d1905a"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def local_weights(result):
    """Eq. (8) in the local Pauli sum rule convention."""
    def series(name):
        s = result["series"][name]
        if s["known_order"] != 7 or len(s["coefficients"]) != 8:
            raise ValueError(f"Missing DHF003 weights for {name}")
        return s["coefficients"]

    # Convert spin to Pauli, normalize the probe on A only, and undo the
    # per-site factor 1/2 for inelastic weights. lambda = 2 J / sqrt(3).
    m = series("observable_per_cell")
    coeff = {"I0": [4*math.fsum(m[j]*m[n-j] for j in range(n+1)) for n in range(8)]}
    for k, name in enumerate(("one", "two"), 1):
        q = [series(f"{name}_particle_weight_q{i}_probe0") for i in range(64)]
        coeff[f"I{k}"] = [8*math.fsum(v)/len(q) for v in zip(*q, strict=True)]
    return {k: [a*(2/math.sqrt(3))**n for n, a in enumerate(c)] for k, c in coeff.items()}



with open("result.json") as f:
    weights = local_weights(json.load(f)["kitaev_111"])
with open("figure-reference.csv") as f, open("figure-comparison.csv","w") as out:
    rows = csv.DictReader(f)
    w = csv.DictWriter(out, fieldnames=rows.fieldnames+["actual","residual","status"])
    w.writeheader()
    for r in rows:
        if r["figure"] != "4":
            continue
        x = float(r["J"])
        a = math.fsum(c*x**j for j,c in enumerate(weights[r["observable"]][:int(r["order"])+1]))
        diff = a - float(r["reference"])
        w.writerow(dict(r,actual=a,residual=diff,status="match" if abs(diff)<=float(r["tolerance"]) else "disputed"))
