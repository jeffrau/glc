"""Strong-field formulas on pp. 6 and 8. α = 3/4, χ = 1/2, bᵒ/bᵉ = 3."""
import csv
import json
import math
from fractions import Fraction

with open("result.json") as f:
    raw = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))

# Both sublattices have equal magnetization to this order. In Eq. (27)
# the square root for the parallel branch reduces to 1/4 - <Sz Sz>.
assert all(len(x) == 3 and all(map(math.isfinite, x)) for x in raw.values())
assert max(abs(x-y) for x,y in zip(raw["odd"], raw["even"])) < 1e-14
values = {}
for key in ("12","23","13","24"):
    pair, zz = raw["pair"+key], raw["zz"+key]
    assert pair[0] == 0 and zz[0] == .25 and zz[1] == 0
    if key in ("12","23"):
        assert pair[1] > 0
        values["C"+key,1] = 2*pair[1]
    else:
        assert pair[1] == 0 and pair[2] > -zz[2]
    values["C"+key,2] = 2*(pair[2]+zz[2])

# Eq. (30) fixes the site concurrence from the magnetization.
assert raw["odd"][:2] == [-.5,0]
values["M",2] = raw["odd"][2]
values["Csite",1] = 2*math.sqrt(values["M",2])

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,fieldnames=[*refs[0],"actual","residual","status"])
    out.writeheader()
    for row in refs:
        assert row["model"] == "chain" and row["tolerance"] == "2e-13"
        value = values.pop((row["observable"],int(row["power"])))
        delta = value - float(Fraction(row["source"]))
        status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
        out.writerow(dict(row,actual=value,residual=delta,status=status))
    assert not values
