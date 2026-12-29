"""Mallayya et al., Figs. 1(a), 5(a,d,h) and 9.

The filling is n = 1/2 + <Sz>. The momentum distribution equals n plus
the cosine transform of the two directions of hopping at each distance.
Use the source intervals on the original vertical axes.
"""
import csv
import json
from math import cos, pi, fsum

with open("result.json") as f:
    states = json.load(f)
with open("reference.csv") as f:
    points = list(csv.DictReader(f))
for p in points:
    state = states[p["ensemble"]][p["g1"] or p["order"]]
    value = state["n"]
    if p["observable"] == "m":
        # Eqs. (50)–(51). The onsite term is n. Each K includes both directions.
        q = pi*float(p["k_over_pi"])
        value += fsum(K*cos(q*d) for d,K in enumerate(state["K"],1))
    difference = value - float(p["reference"])
    p["actual"] = value
    p["residual"] = difference
    p["decision"] = "inside" if abs(difference) <= float(p["half_width"]) else "outside"
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(points[0]))
    writer.writeheader()
    writer.writerows(points)
