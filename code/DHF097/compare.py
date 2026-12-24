import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "7fe19737102b28e36887179fcec76ca1847eee09364310b0cd3647b36c14c008",
    "continuum-reference.csv": "6f989e29659ea70579e92fe4d8e8d5c6c3fc2cedd55b282702032283a5f0e0af"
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def triplets(result, points):
    energies = []
    for b in branches(result, points):
        branch, = b['branches']
        require(branch['multiplicity'] == 3, 'Expected an isolated triplet')
        energies.append(vector(branch['energy'], b['known_order'], 'triplet'))
    return energies

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    import csv, json, glc, math
    from fractions import Fraction as F
    with open("result.json") as f:
        data = json.load(f)["base"]
    references = read_csv("base-reference.csv")
    values = {}
    def triplets(bands, points, order):
        out = []
        for band, q in zip(bands, points, strict=True):
            branch, = band["branches"]
            require(band["q"][:len(q)] == q and band["known_order"] == order
                    and branch["multiplicity"] == 3, f"Incomplete triplet at {q}")
            xs = vector(branch["energy"], order, f"Triplet at {q}")
            close(xs[0], 1, "Isolated triplet")
            out.append(xs)
        return out


    def edges(bands, disorder):
        """Two free triplets at symmetry-related stationary momenta in dimer-cell units."""
        size = len(bands)
        half, quarter = size//2, size//4

        def edge(total, i, sign, split):
            def pair(j):
                return [a+b for a, b in zip(bands[j], bands[(total-j) % size], strict=True)]
            xs = pair(i)
            # The first dispersing power must select this extremum on the entire mesh.
            grid = [pair(j) for j in range(size)]
            for n in range(split):
                for row in grid:
                    close(row[n], xs[n], "continuum below splitting")
            differences = [sign*(row[split]-xs[split]) for row in grid]
            if min(differences) < -1e-12 or max(differences) < 1e-6:
                raise ValueError("Continuum edge or splitting changed")
            return xs

        if disorder:
            return dict(Cl_0=edge(0, 0, 1, 2), Cl_half=edge(half, quarter, 1, 4))
        return dict(Cl=edge(half, 0, 1, 2), Cu=edge(half, quarter, -1, 2))


    def harmonics(nodes, values, n):
        """Change basis from powers of cos(q) to cos(jq) through j=3."""
        poly = monomials(nodes[:n+1], values[:n+1])
        for x, y in zip(nodes, values, strict=True):
            close(sum(c*x**k for k, c in enumerate(poly)), y, "dispersion interpolation")
        a, b, c, d = poly + [0]*(3-n)
        return tuple(map(float, (a+c/2, b+3*d/4, c/2, d/4)))


    def isolated(point, label, order):
        require(point["status"] == "resolved" and point["order"] == order, f"Unresolved {label}")
        shell, = point["shells"]
        mult = {"S": 1, "T": 3, "Q": 5}[label[0]]
        pole, = [p for p in shell["poles"] if p["multiplicity"] == mult]
        require(pole["status"] == ("antibound" if mult == 5 else "bound")
                and pole["splitting_order"] == int(label[1]) and pole["isolation"] > 0
                and 0 <= pole["cutoff_error"] < (1e-12 if order == 3 else 1e-10)
                and 0 <= pole["leakage"] < (1e-9 if order == 3 else 1e-10), f"Unstable {label}")
        vector(pole["energy"], order, label)
        return pole


    def table(run, disorder, mesh, records):
        values = {}
        radius = {64: 72, 96: 96}[mesh]
        for p in run["levels"]:
            if p["mesh"] != mesh:
                continue
            q, = p["q"]
            parity, sign = p["relative_parity"], p["flavor_exchange"]
            require((q, parity) in ([(0, -1)] if disorder else []) + [(0.5, 1), (0.5, 0)]
                    and sign in (1, -1), "Unexpected pair sector")
            require(p["cutoff"] == (2*radius if parity == 0 and not disorder else radius),
                    "Pair cutoff changed")
            suffix = ("_0" if q == 0 else "_half") if disorder else ""
            for spin in ("T" if sign < 0 else "S" if disorder else "SQ"):
                label = spin + ("2" if parity == 0 else "1") + suffix
                require(label not in values, f"Duplicate {label}")
                pole = isolated(p, label, 9)
                values[label] = pole["energy"]
                records.append(dict(branch=label, parity=parity, exchange=sign, mesh=mesh,
                                    cutoff=p["cutoff"], multiplicity=pole["multiplicity"],
                                    isolation=pole["isolation"], cutoff_error=pole["cutoff_error"],
                                    leakage=pole["leakage"]))
        if disorder:
            for n, x in enumerate(values.pop("S1_half")):
                close(x, (2, -1)[n] if n < 2 else 0, "Exact S₁ = 2 − λ")
        return values


    def dispersion(sample, cutoff):
        nodes = sample["cosines"]
        require(len(set(nodes)) == len(nodes) == 5, "Missing dispersion momentum")
        out = {}
        for name, sign in (("T1", -1), ("Q1", 1)):
            energies = []
            for x, point in zip(nodes, sample["levels"][name], strict=True):
                require(point["q"] == [math.acos(x)/math.tau] and point["cutoff"] == cutoff
                        and point["flavor_exchange"] == sign and point["mesh"] == 64, "Wrong Eq. (11) grid")
                energies.append(isolated(point, name, 3)["energy"])
            for n, y in enumerate(zip(*energies, strict=True)):
                for j, value in enumerate(harmonics(nodes, y, n)):
                    if j <= n:
                        out["chain_bound", f"{name}_cos{j}", n] = value
                    else:
                        close(value, 0, "Spurious harmonic")
        return out



    for idx,mesh in enumerate((64,96)):
        grid=dispersion(data['dispersion'][idx],(88,100)[idx])
        for name in ('alternating','disorder'):
            r=data[name]
            levels=table(r,name=='disorder',mesh,[])
            if name=='alternating':
                levels.update(edges(triplets(r['bands'][idx],[[j/mesh] for j in range(mesh)],9),False))
            for label,seq in levels.items():
                for n,x in enumerate(seq[:8] if label in ('S1','S2') else seq):
                    grid[name,label,n]=x
        if idx:
            assert set(grid)==set(values)
            for key in grid:close(values[key],grid[key],"mesh dependence",1e-8)
        values=grid

    comparisons=[]
    for row in references:
        key = row['model'], row['observable'], int(row['power'])
        a = values.pop(key)
        delta = float(a) - float(F(row['source']))
        status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
        comparisons.append(dict(row,actual=a,residual=delta,status=status))
    assert not values
    write_csv("base-comparison.csv", comparisons)


check_base()

def check_continuum():
    """Two independent free-triplet edge readings for Table II, in dimer-cell momenta."""
    import json
    import math



    def edges(result, size):
        bands = triplets(result, [[i/size] for i in range(size)])
        out = {}
        for obs, total, split in [("Cl_0", 0, 2), ("Cl_half", size//2, 4)]:
            # q = Q/2 is stationary by exchange. Check it is a minimum at first splitting.
            xs = [2*x for x in bands[total//2]]
            gap = []
            for i, a in enumerate(bands):
                b = bands[(total-i) % size]
                for n in range(split):
                    close(a[n]+b[n], xs[n], "flat before splitting")
                gap.append(a[split]+b[split]-xs[split])
            require(min(gap) >= -1e-12 and max(gap) > 1e-6, "edge selection changed")
            out[obs] = xs
        return out


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["continuum"]

    require(data["computed_order"] == 19, "Expected the full disorder-line series")
    for n, e in enumerate(vector(data["series"]["energy_per_site"]["coefficients"], 19, "energy")):
        close(e, 0 if n else -3/8, "exact dimer ground state")
    main, check = edges(data, 64), edges(data, 96)
    values, controls, sums = {}, {}, []
    for obs, xs in main.items():
        # At q=0 and q=1/4, the cosine transform uses only 0 and ±1.
        phase = (1,) if obs == "Cl_0" else (1, 0, -1, 0)
        for n, x in enumerate(xs):
            close(x, check[obs][n], "mesh refinement")
            for flavor in range(3):
                terms = []
                for h in data["hopping"]:
                    if h["a"] == h["b"] == flavor:
                        re, im = h["coefficients"][n]
                        close(im, 0, "imaginary hopping")
                        terms.append(2 * re * phase[h["delta"][0] % len(phase)])
                y = math.fsum(terms)
                close(x, y, "real-space sum")
                sums.append(dict(observable=obs, power=n, flavor=flavor, edge=x, direct=y,
                                 difference=x-y, absolute_sum=math.fsum(map(abs, terms))))
            key = ("disorder", obs, n)
            values[key], controls[key] = x, y
    write_csv("edge-checks.csv", sums)

    references = read_csv("continuum-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("continuum-comparison.csv", comparisons)


check_continuum()
