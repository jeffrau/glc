import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "0005d6ba6b6d0b3f57c2dc1b3cef8b563a236b15cd31af9e2e53f39baede0dbf",
    "ising-pair-reference.csv": "a595dab861e2e30562b7fd0fe3a983b584d9cab0dda39986ff0d0438a41eb5c6",
    "ising-reference.csv": "204896506a575925f9983ff6cc8eedd07c466e5656b9669e4ecf7e41707e727f",
    "xxz-earlier.csv": "cc880b25a2a11da3d8a0b9e2983d94ac4a82c12d2d422b0c33fcf6f159f1949b",
    "xxz-pair-reference.csv": "1d7648b1e178f4233a77142158620c6210cc1afb251c03b7a6c3d2a8349c9040",
    "xxz-reference.csv": "c20a557c96639fa09edb3792555bcfe7581c9e72c363e936354e84893c497199"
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


def _bond_center_hoppings(data):
    """Index by bond orientation and twice the center-to-center displacement."""
    pair = data['pair_types']
    axes = {(1, 0, 0): 'h', (0, 1, 0): 'v'}
    offsets = [tuple(p['relative']) for p in pair]
    require(len(pair) == 2 and set(offsets) == set(axes), 'Nearest-neighbor pair labels')
    swap = str.maketrans('hv', 'vh')
    terms = {}
    for row in data['hamiltonian']:
        a, b = (offsets[row['row']], offsets[row['column']])
        i, j, k = [2 * r + y - x for r, x, y in zip(row['displacement'], a, b, strict=True)]
        key = (axes[a] + axes[b], i, j)
        require(not k and key not in terms, 'Repeated or nonplanar matrix element')
        real, imag = zip(*row['coefficients'], strict=True)
        for z in vector(imag, data['known_order'], 'imaginary part'):
            close(z, 0, 'Nonreal matrix element')
        terms[key] = vector(real, data['known_order'], 'pair hopping')
    for (kind, i, j), c in terms.items():
        for n, z in enumerate(c):
            if n % 2:
                close(z, 0, 'Odd power')
            if abs(z) > 2e-13:
                close(terms[kind[::-1], -i, -j][n], z, 'Hermiticity')
                close(terms[kind, -i, j][n], z, 'Reflection')
                close(terms[kind, i, -j][n], z, 'Reflection')
                close(terms[kind.translate(swap), j, i][n], z, 'Axis swap')
    return terms

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def square_hoppings(data, entries, order, *, omitted=()):
    """Check directed one-particle amplitudes and sum the printed square orbits at Γ."""
    gap = vector(data['gap'], order, 'Γ gap')
    orbits = {}
    for i, j, series in data['hopping']:
        key = tuple(sorted((abs(i), abs(j)), reverse=True))
        group = orbits.setdefault(key, {})
        require((i, j) not in group, 'Repeated offset')
        group[i, j] = vector(series, order, 'hopping')
    for (x, y), group in orbits.items():
        expected = {(s * i, t * j) for i, j in [(x, y), (y, x)] for s in [-1, 1] for t in [-1, 1]}
        require(set(group) == expected, f'Missing square image of {(x, y)}')
        for coeff in group.values():
            for n, c in enumerate(coeff):
                close(c, group[x, y][n], 'Symmetry')
                if n % 2:
                    close(c, 0, 'Odd power')
    values, printed = ({}, {})
    for row in entries:
        op, n = (row['observable'], int(row['power']))
        if op == 'gap':
            value = gap[n]
        elif op == 'energy':
            value = vector(data['energy_per_site'], 10, 'energy')[n] / 2
        else:
            x, y = map(int, op[2:-1].split(','))
            value = orbits[x, y][x, y][n]
            printed[x, y, n] = Fraction(row['source'])
        values[row['model'], op, n] = value
    checks = []
    for n in range(order + 1):
        close(math.fsum((g[x, y][n] * len(g) for (x, y), g in orbits.items())), gap[n], 'Γ sum', 2e-12)
        for (x, y), g in orbits.items():
            if (x, y, n) not in printed and (x, y, n) not in omitted:
                close(g[x, y][n], 0, 'Unlisted hopping')
        if n % 2:
            close(gap[n], 0, 'Odd gap power')
            continue
        source = next((Fraction(r['source']) for r in entries if r['observable'] == 'gap' and int(r['power']) == n))
        listed = sum((z * len(orbits[x, y]) for (x, y, k), z in printed.items() if k == n))
        delta = source - listed
        checks.append(dict(power=n, listed=str(listed), published_gap=str(source), gap_minus_listed=str(delta), glc=gap[n]))
    return (values, checks, orbits)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Eq. (27). Ground energy per spin in spin-½ units."""
    import json
    from fractions import Fraction as F



    def compare(result):
        references = read_csv("base-reference.csv")
        values = {}
        series = vector(result["energy"], 14, "energy")
        for n in range(0, 15, 2):
            values["tfim_square_ordered", "energy", n] = series[n]

        assert len(references)

        comparisons = []
        for row in references:
            actual = values[row["model"], row["observable"], int(row["power"])]
            source = float(F(row["source"]))
            residual = actual - source
            tolerance = float(row["tolerance"])
            status = "match" if abs(residual) <= tolerance else "mismatch"
            comparisons.append(dict(row, actual=actual, residual=residual, status=status))

        write_csv("base-comparison.csv", comparisons)


    with open("result.json", encoding="utf-8") as stream:
        result = json.load(stream)["base"]
    compare(result)


check_base()

def check_ising():
    """Transverse Ising magnon hopping and gap through order 12.
    Appendix A1 and Eq. (28).
    """
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["ising"]

    references = read_csv("ising-reference.csv")
    values, checks, _ = square_hoppings(data, references, 12)
    write_csv("gamma.csv", checks)
    require(all(Fraction(r["gap_minus_listed"]) == 0 for r in checks), "Published Γ sum")

    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("ising-comparison.csv", comparisons)


check_ising()

def check_ising_pair():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["ising-pair"]
    references = read_csv("ising-pair-reference.csv")
    values = {}
    def _bond_center_hoppings(data):
        """Index by bond orientation and twice the center-to-center displacement."""
        pair = data['pair_types']
        axes = {(1, 0, 0): 'h', (0, 1, 0): 'v'}
        offsets = [tuple(p['relative']) for p in pair]
        require(len(pair) == 2 and set(offsets) == set(axes), 'Nearest-neighbor pair labels')
        swap = str.maketrans('hv', 'vh')
        terms = {}
        for row in data['hamiltonian']:
            a, b = (offsets[row['row']], offsets[row['column']])
            i, j, k = [2 * r + y - x for r, x, y in zip(row['displacement'], a, b, strict=True)]
            key = (axes[a] + axes[b], i, j)
            require(not k and key not in terms, 'Repeated or nonplanar matrix element')
            real, imag = zip(*row['coefficients'], strict=True)
            for z in vector(imag, data['known_order'], 'imaginary part'):
                close(z, 0, 'Nonreal matrix element')
            terms[key] = vector(real, data['known_order'], 'pair hopping')
        for (kind, i, j), c in terms.items():
            for n, z in enumerate(c):
                if n % 2:
                    close(z, 0, 'Odd power')
                if abs(z) > 2e-13:
                    close(terms[kind[::-1], -i, -j][n], z, 'Hermiticity')
                    close(terms[kind, -i, j][n], z, 'Reflection')
                    close(terms[kind, i, -j][n], z, 'Reflection')
                    close(terms[kind.translate(swap), j, i][n], z, 'Axis swap')
        return terms
    hops=_bond_center_hoppings(data)
    point=data['momenta'][0]
    assert point['q']==[0,0]
    lo,hi=point['poles']
    assert lo['energy'][lo['splitting_order']]<hi['energy'][hi['splitting_order']]
    for row in references:
        name,n=row['observable'],int(row['power'])
        if name.startswith('pair_'):
            _,kind,x,y=name.split('_')
            a=hops[kind,int(2*F(x)),int(2*F(y))][n]
        else:a=(lo if name=='lower' else hi)['energy'][n]
        values[row['model'],name,n]=a

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("ising-pair-comparison.csv", comparisons)


check_ising_pair()

def check_xxz():
    """Compare every printed hopping, using square-lattice symmetry only for checks."""
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["xxz"]
    references = read_csv("xxz-reference.csv")

    missing = {(3, 1, n) for n in (4, 6, 8)}
    values, checks, orbits = square_hoppings(data, references, 8, omitted=missing)
    write_csv("gamma.csv", checks)

    # Appendix B1 skips (3,1). Eight such translations contribute at Γ.
    earlier = {int(r["power"]): r for r in read_csv("xxz-earlier.csv")}
    compare = []
    for row in checks:
        n = row["power"]
        inferred = Fraction(row["gap_minus_listed"])/8
        if n < 4:
            require(not inferred, "Unexpected earlier defect")
            continue
        hop = orbits[3, 1][3, 1][n]
        close(hop, float(inferred), "Gap reconstruction")
        # Four times the orbit sum in the earlier J=1 convention equals 16 times this J=2 hop.
        residual = 16*hop - float(earlier[n]["source"])
        require(abs(residual) <= float(earlier[n]["tolerance"]), "Earlier spin-wave result")
        compare.append(dict(power=n, inferred=str(inferred), glc=hop, earlier=earlier[n]["source"],
                            converted=16*hop, residual=residual))
    write_csv("omission.csv", compare)

    for z in data["energy_per_site"][1::2]:
        close(z, 0, "Odd energy power")

    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("xxz-comparison.csv", comparisons)


check_xxz()

def check_xxz_pair():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["xxz-pair"]
    references = read_csv("xxz-pair-reference.csv")
    values = {}
    def _bond_center_hoppings(data):
        """Index by bond orientation and twice the center-to-center displacement."""
        pair = data['pair_types']
        axes = {(1, 0, 0): 'h', (0, 1, 0): 'v'}
        offsets = [tuple(p['relative']) for p in pair]
        require(len(pair) == 2 and set(offsets) == set(axes), 'Nearest-neighbor pair labels')
        swap = str.maketrans('hv', 'vh')
        terms = {}
        for row in data['hamiltonian']:
            a, b = (offsets[row['row']], offsets[row['column']])
            i, j, k = [2 * r + y - x for r, x, y in zip(row['displacement'], a, b, strict=True)]
            key = (axes[a] + axes[b], i, j)
            require(not k and key not in terms, 'Repeated or nonplanar matrix element')
            real, imag = zip(*row['coefficients'], strict=True)
            for z in vector(imag, data['known_order'], 'imaginary part'):
                close(z, 0, 'Nonreal matrix element')
            terms[key] = vector(real, data['known_order'], 'pair hopping')
        for (kind, i, j), c in terms.items():
            for n, z in enumerate(c):
                if n % 2:
                    close(z, 0, 'Odd power')
                if abs(z) > 2e-13:
                    close(terms[kind[::-1], -i, -j][n], z, 'Hermiticity')
                    close(terms[kind, -i, j][n], z, 'Reflection')
                    close(terms[kind, i, -j][n], z, 'Reflection')
                    close(terms[kind.translate(swap), j, i][n], z, 'Axis swap')
        return terms
    hops=_bond_center_hoppings(data)
    point=data['momenta'][0]
    assert point['q']==[0,0]
    lo,hi=point['poles']
    assert lo['energy'][lo['splitting_order']]<hi['energy'][hi['splitting_order']]
    for row in references:
        name,n=row['observable'],int(row['power'])
        if name.startswith('pair_'):
            _,kind,x,y=name.split('_')
            a=hops[kind,int(2*F(x)),int(2*F(y))][n]
        else:a=(lo if name=='lower' else hi)['energy'][n]
        values[row['model'],name,n]=a

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("xxz-pair-comparison.csv", comparisons)


check_xxz_pair()
