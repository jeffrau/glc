"""Seventh-order heat capacity in J/(mol Ce K). Compare both transverse exchanges
with the one drawn curve. Euler start k retains the sum through k-1 and transforms
the signed increments k through 7. The isolated spin has index zero.
"""
import csv
import json
import glc

R = 8.31446261815324
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

rows = []
for label, values in data["increments"].items():
    for point in reference:
        if not point["source"]:
            continue
        i = data["T"].index(float(point["T"]))
        terms = [R * row[i] for row in values]
        row = dict(point, exchange=label, power=7)
        curves = {"bare": sum(terms)}
        for k in range(8):
            curves[f"Euler{k}"] = glc.euler(increments=terms, start=k)
        for name, value in curves.items():
            row[name] = value
            row[name + "_minus_paper"] = value - float(point["source"])
        rows.append(row)
    for name in curves:
        inside = sum(abs(r[name + "_minus_paper"]) <= float(r["allowance"])
                     for r in rows if r["exchange"] == label)
        print(label, name, inside, "inside the interval")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
