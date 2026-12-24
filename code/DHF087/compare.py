"""Read Eqs. (9), (11), (12) as fractions. Odd powers of Eq. (9) omit √2."""
import csv
from fractions import Fraction
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
expected = {("tfim_diamond", "lower", n) for n in range(13)}
expected |= {("tfim_flux", b, n) for b in ("lower", "upper", "isolated")
             for n in range(15) if b != "isolated" or n % 2 == 0}
keys = [(r["model"], r["observable"], int(r["power"])) for r in rows]
if len(keys) != len(expected) or set(keys) != expected:
    raise ValueError("Incomplete or duplicate coefficient inventory")
bands = {}
for model, order in [("tfim_diamond", 12), ("tfim_flux", 14)]:
    result = glc.Result(data[model])
    if data[model]["computed_order"] != order:
        raise ValueError("Incorrect high-field order")
    points = [[0]] if model == "tfim_diamond" else [[0], [.125], [.25], [.5]]
    for point in result.band_branches(points):
        if point["known_order"] != order or len(point["branches"]) != 3:
            raise ValueError("Missing band or power")
        for name, band in zip(["lower", "isolated", "upper"], point["branches"]):
            series = band["energy"]
            base = bands.setdefault((model, name), series)
            if any(not math.isclose(x, y, rel_tol=2e-12, abs_tol=2e-12)
                   for x, y in zip(series, base, strict=True)):
                raise ValueError("Momentum dependence in a frustrated branch")
            if model == "tfim_flux" and name == "isolated" and max(map(abs, series[1::2])) > 2e-12:
                raise ValueError("Unexpected odd coefficient")
for row, (model, name, n) in zip(rows, keys):
    value = bands[model, name][n]
    if model == "tfim_diamond" and n % 2:
        value /= math.sqrt(2)
    residual = value - float(Fraction(row["source"]))
    if not math.isfinite(residual):
        raise ValueError("Invalid coefficient")
    row.update(actual=value, residual=residual,
               decision="inside" if abs(residual) <= float(row["tolerance"]) else "outside")
with open("comparison.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
