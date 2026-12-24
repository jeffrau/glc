import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "moments-reference.csv": "58cb4734607946b4083568ff2c53b00ab1b15a3f659bdc45a48f3931e1773813",
    "xyz-reference.csv": "3c09eb7e11a00e3557a83b58123d671453d809e03598a97d6737eb820b570fd0",
    "xyz-sums.csv": "cb3179f86e7f3348c34039b52f559ac5e73bb8dc8dcdd419b63d0acc20e7d5cf"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_xyz():
    """Extract integer moments from the GLC samples before reading the journal coefficients."""
    import json
    import math
    from itertools import product



    def recover(samples, powers):
        """Eliminate on integer sample rows. Verify the complete grid after the fit."""
        pivots = {}
        for (x,y,z), value in samples.items():
            require(value.is_integer(), "Nonintegral grid value")
            rhs = int(value)
            if abs(value) >= 2**53:
                if abs(value) >= 2**54 or any(a%2 or b%2 for a,b,c in powers):
                    continue
                # At spacing two, recover the lost bit from a smaller GLC measurement.
                # Every exponent is even here, so reduce each squared coupling modulo four.
                small = (x%2, y%2, z%2)
                require(samples[small].is_integer() and abs(samples[small]) < 2**53, small)
                residue = int(samples[small])
                rhs, = [n for n in (rhs-1, rhs, rhs+1) if (n-residue)%4 == 0]
                require(float(rhs) == value, "Inconsistent binary64 rounding")
            row = [x**a*y**b*z**c for a,b,c in powers] + [rhs]
            for j in range(len(powers)):
                if not row[j]:
                    continue
                if j not in pivots:
                    pivots[j] = row
                    break
                basis = pivots[j]
                row = [basis[j]*u - row[j]*v for u,v in zip(row,basis)]
                factor = math.gcd(*row)
                if factor > 1:
                    row = [v//factor for v in row]
            if len(pivots) == len(powers):
                break

        require(len(pivots) == len(powers), "Exchange grid has insufficient rank")
        terms = [0]*len(powers)
        for j in reversed(range(len(terms))):
            row = pivots[j]
            rhs = row[-1] - sum(a*b for a,b in zip(row,terms))
            terms[j], remainder = divmod(rhs, row[j])
            require(remainder == 0, "Nonintegral exchange coefficient")

        polynomial = {p:t for p,t in zip(powers,terms) if t}
        for (x,y,z), value in samples.items():
            exact = sum(t*x**a*y**b*z**c for (a,b,c),t in polynomial.items())
            # Larger grid values are independent checks after conversion to binary64.
            require(value == float(exact), ("Grid reconstruction",x,y,z,value,exact))
        return polynomial


    with open("result.json") as f:
        data = {tuple(map(int,k.split(","))): rows for k,rows in json.load(f)["xyz"].items()}
    require(set(data) == {p for p in product(range(6), repeat=3) if math.gcd(*p)==1}, "Exchange grid")
    for rows in data.values():
        require(len(rows) == 9, "Expected eight bulk displacements and one end spin")
        for i, row in enumerate(rows):
            vector(row, 18 if i == 8 else 14, i)
            require(not any(row[1::2]) and row[0] == int(i in (0,8)), "Odd moments or normalization")
            if i != 8:
                require(not any(row[:2*i]), "Below minimum propagation order")

    values = {}
    totals = {}
    for i in range(9):
        label = "end" if i == 8 else f"bulk {i}"
        separation = 0 if i == 8 else i
        for k in range(max(1, separation), 10 if i == 8 else 8):
            # π rotations on alternating sites fix both transverse parities to separation mod 2.
            powers = [(a,b,2*k-a-b) for a in range(separation%2,2*k+1,2)
                      for b in range(separation%2,2*k-a+1,2)]
            samples = {xyz: rows[i][2*k] for xyz,rows in data.items()}
            terms = recover(samples, powers)
            totals[label,2*k] = sum(terms.values())
            for (a,b,c), t in terms.items():
                values[label, f"Jx{a} Jy{b} Jz{c}", 2*k] = t

    # The isotropic totals in the paper are dependent checks.
    sums = read_csv("xyz-sums.csv")
    require(len(sums) == len(totals) == 44, "Isotropic sums")
    for row in sums:
        key = row["model"], int(row["power"])
        require(totals.pop(key) == int(row["sum"]), key)

    references = read_csv("xyz-reference.csv")
    assert len(references)
    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        residual = actual - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("xyz-comparison.csv", comparisons)


check_xyz()

def check_moments():
    """Tables 3 and 4. The moment is the raw derivative with alternating sign removed."""
    import json

    with open("result.json") as f:
        data = json.load(f)["moments"]

    values = {}
    for label, last in [("z2",16), ("z3",14), ("e1",14), ("e2",14), ("e3",12)]:
        a = vector(data[label], 16, label)
        spin = label.startswith("z")
        require(a[0] == (1 if spin else 3) and not any(a[1::2]), label)
        for k in range(2 if spin else 0, last+1, 2):
            values["Table 3" if spin else "Table 4b", label, k] = a[k]

    bulk = data["bulk"]
    require(len(bulk) == 7, "Incomplete spatial grid")
    for j, a in enumerate(bulk):
        vector(a, 12, j)
        require(not any(a[1::2]) and not any(a[:2*j]), "Odd powers or range")
        for k in range(2*j, 13, 2):
            values["Table 4a", f"r{j}", k] = a[k]
    for k in range(2, 13, 2):
        # The sum over all bonds is proportional to H and is conserved.
        require(bulk[0][k] + 2*sum(a[k] for a in bulk[1:]) == 0, "Energy sum")

    references = read_csv("moments-reference.csv")
    assert len(references)
    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        residual = actual - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))
    write_csv("moments-comparison.csv", comparisons)


check_moments()
