import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "aedd43541255faf22d837189239194526ff27ba92865a307b82320832bb7c6e2"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Check Eq. (3.5) in factorial units, with the later exact tables as independent controls."""
import json
from fractions import Fraction
from math import factorial


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
with open("chain.json", encoding="utf-8") as stream:
    table_data = json.load(stream)
references = read_csv("reference.csv")

free, field = data["free"], data["field"]
require(free["computed_order"] == 21 and field["computed_order"] == 12, "Unexpected order")
require(free["arithmetic"] == field["arithmetic"] == "rational", "Use exact arithmetic")
log_z = list(map(Fraction, coefficients(free, "log_partition")))
chi = list(map(Fraction, coefficients(field, "susceptibility")))
require(log_z[:13] == list(map(Fraction, coefficients(field, "log_partition"))), "Grid overlap")
with open("controls.json", encoding="utf-8") as stream:
    later = json.load(stream)
with open("source.json", encoding="utf-8") as stream:
    source = json.load(stream)
sequence = table_data["entries"]
values, rows = {}, []
for r in references:
    n = int(r["power"])
    obs = r["observable"]
    offset = 2 if obs == "log_partition" else 0
    require(source[obs][n-offset] == r["source"], f"Transcription at {obs} power {n}")
    if obs == "log_partition":
        x = log_z[n] * factorial(n)
        if n <= 20:
            require(x == int(sequence[str(n)]), f"A002164 disagreement at power {n}")
        # Table I gives the heat coefficient, n(n-1) times the log Z term.
        control = Fraction(later["C"][n], n*(n-1))
    else:
        # H couples to the Pauli spin. The h² coefficient is half the response.
        x = 2 * chi[n+1] * factorial(n)
        control = Fraction(later["chi"][n], 2*(n+1))
    require(x == control, f"Later table disagreement at {obs} power {n}")
    values[r["model"], obs, n] = x
    delta = x - Fraction(r["source"])
    rows.append(dict(observable=obs, power=n, original=r["source"], exact=x,
                     residual=delta, later=control,
                     A002164=sequence.get(str(n), "") if obs == "log_partition" else "",
                     tolerance=r["tolerance"],
                     within_tolerance=abs(delta) <= Fraction(r["tolerance"])))
write_csv("exact.csv", rows)

assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = Fraction(row["source"])
    residual = actual - source
    tolerance = Fraction(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
