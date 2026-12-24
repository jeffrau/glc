import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "947f7888fcd476cafb9675a3351fcbc9e3f0c04f10f1c5e87c514be560239c20",
    "plateau-reference.csv": "5223ede8bb0a35a745654ceeffa3828831d23b63fa56d2daddeb238ca10ffc96"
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


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r['hopping']:
        if h['a'] == h['b'] == flavor:
            d = h['delta'][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h['coefficients'][n]
                close(y, 0, 'imaginary hopping')
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def ladder_value(result, obs, n, *, per_cell=False, alternating=False):
    if obs == 'energy':
        return result['series']['energy_per_cell' if per_cell else 'energy_per_site']['coefficients'][n]
    if obs.startswith('dispersion '):
        return hopping_sum(result, n, harmonic=int(obs.split()[1]))
    require(obs in ('gap', 'boundary'), obs)
    return hopping_sum(result, n, staggered=(obs == 'gap') != alternating)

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

def check_base():
    """Eq. (3), in units of the rung exchange.
    Evaluate the ladder gap at π.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    with open("base-source.json", encoding="utf-8") as stream:
        metadata = json.load(stream)
    orders = metadata["orders"]
    require(set(data) == set(orders), "Missing or unexpected calculations")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
    values = {}
    for key in keys:
        model, obs, n = key
        values[key] = ladder_value(data["rung_y0_5"], obs, n)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = float(values[row["model"], row["observable"], int(row["power"])])
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_plateau():
    """Check both plateau edges and the exact saturation law for odd and even widths."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["plateau"]

    values, rows = {}, []
    require(len(data) == 7, "three open and four periodic calculations")
    for key in ["open_0.2", "open_1.3", "open_2.5", "tube_3", "tube_4", "tube_5", "tube_6"]:
        r = data[key]
        is_tube = key.startswith("tube")
        width = int(key[-1]) if is_tube else 3
        h = 2.5 if is_tube else float(key.split("_")[1])
        close(r["input"]["model"]["field"][2], h, key)
        flavors = 2 if is_tube and width % 2 else 1
        require(r["computed_order"] == 3 and len(r["excitation_flavors"]) == flavors, key)
        for hop in r["hopping"]:
            if hop["a"] != hop["b"]:
                for x, y in hop["coefficients"]:
                    close(math.hypot(x, y), 0, "no mixing between degenerate modes")
        obs = {0.2: "hc1", 1.3: "hc2", 2.5: "saturation"}[h]
        for n in range(4):
            gap = hopping_sum(r, n, staggered=True)
            for i in range(1, flavors):
                close(hopping_sum(r, n, staggered=True, flavor=i), gap, "degenerate minima")
            field = (h if n == 0 else 0) + (gap if obs == "hc2" else -gap)
            rows.append(dict(geometry=key, width=width, h=h, observable=obs, flavors=flavors,
                             power=n, excitation_pi=gap, critical_field=field))
            if obs == "saturation" and n > 1 or obs == "hc1" and n == 0:
                close(field, 0, (key, n))
            elif not is_tube:
                values["open3", obs, n] = field
            elif width in (4, 5):
                # Grade one example per parity. The other widths are independent controls.
                name = "saturation N=5" if width == 5 and n == 0 else "saturation"
                values["tube_even" if width == 4 else "tube_odd", name, n] = field
            else:
                close(field, 1.5 if width == 3 and n == 0 else 2, (key, n))
    write_csv("fields.csv", rows)

    references = read_csv("plateau-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("plateau-comparison.csv", comparisons)


check_plateau()
