import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "e91248c4e65f067473e703a0345fd85f0907068c4eada478442eeed38f1ec18a",
    "pyrochlore-reference.csv": "72485000470c5437988b195cf6a3d55ec7bfc7e92b058f0e8f1c0fee9aec9d88"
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


def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def series_value(result, observable, power):
    """Read a complete native per-spin series in its ordinary Taylor convention."""
    series = result['series'][observable + '_per_site']
    derivative = result['backend'] == 'high_temperature' and observable in ('energy', 'observable', 'susceptibility')
    order = result['computed_order'] - int(derivative)
    require(series['known_order'] == order, f'Wrong known order for {observable}')
    require(0 <= power <= order, f'Missing {observable} at order {power}')
    return vector(series['coefficients'], order, observable)[power]

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Heat capacity and susceptibility per spin on the chain and two square lattices."""
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    orders = {'heisenberg_chain': 15, 'heisenberg_square': 7, 'j1j2_square': 7}
    values = {}
    require(set(data) == set(orders), "Missing or unexpected model")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    for row in references:
        model, obs, n = row["model"], row["observable"], int(row["power"])
        values[model, obs, n] = series_value(data[model], obs, n)

    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_pyrochlore():
    """Appendix C, Eqs. (C1)–(C2). χ and C/kB per spin in powers of β, J = +1."""
    from fractions import Fraction
    import json



    def polynomial(row, r):
        # The signed denominator precedes the numerator coefficients starting at r².
        denominator, *numerator = row
        return sum(a*r**j for j, a in enumerate(numerator, 2)) / denominator


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["pyrochlore"]

    with open("pyrochlore-source.json", encoding="utf-8") as stream:
        table = json.load(stream)
    require(set(data) == set(table["spins"]), "Wrong spins")

    values, targets, rows = {}, {}, []
    for spin, result in data.items():
        require(result["computed_order"] == 9, "Wrong thermal order")
        s = Fraction(spin)
        r = s*(s+1)
        for obs, series in [("chi", "susceptibility_per_site"), ("C", "heat_capacity_over_kB_per_site")]:
            coefficients = result["series"][series]["coefficients"]
            require(len(coefficients) == 10 - int(obs == "chi"), series)
            printed = table["polynomials"][obs]
            expected = {n: polynomial(row, r) for n, row in enumerate(printed, table["first"])}
            if obs == "chi":
                expected[1] = r/3
            for n, ref in sorted(expected.items()):
                actual = Fraction(coefficients[n])
                if spin == "0.5":
                    require(actual == ref, f"Exact {obs} mismatch at {n}")
                k = "pyrochlore_S" + spin, obs, n
                values[k], targets[k] = actual if spin == "0.5" else float(actual), ref
                rows.append(dict(spin=spin, observable=obs, power=n, actual=coefficients[n],
                                 expected=str(ref), residual=float(actual-ref)))

    write_csv("orders.csv", rows)

    references = read_csv("pyrochlore-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        k = key(row)
        source = Fraction(row["source"])
        require(source == targets[k], f"Reference changed at {k}")
        actual = values[k]
        residual = actual - (source if isinstance(actual, Fraction) else float(source))
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("pyrochlore-comparison.csv", comparisons)


check_pyrochlore()
