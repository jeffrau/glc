import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "3c640365e1d6ad07255a85ed369f05c618bc2d85a43a7d094798733d91f83d00"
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def hoppings(result, deltas):
    """Read the triplet hopping at each labeled displacement, checking all three copies."""
    order = result['computed_order']
    if result['excitation_flavors'] != [dict(index=i, site_index=0, local_level=i + 1) for i in range(3)]:
        raise ValueError('Changed triplet basis')
    by_delta = {}
    for hop in result['hopping']:
        a, b = (hop['a'], hop['b'])
        dx, dy, dz = hop['delta']
        xs = hop['coefficients']
        if dz or len(xs) != order + 1 or (not (0 <= a < 3 and 0 <= b < 3)) or any((not math.isfinite(x) or not math.isfinite(y) or abs(y) > 2e-13 for x, y in xs)):
            raise ValueError('Invalid hopping')
        if a != b:
            if any((abs(x) > 2e-13 for x, _ in xs)):
                raise ValueError('Unexpected triplet mixing')
            continue
        if (dx, dy, a) in by_delta:
            raise ValueError('Duplicate hopping')
        by_delta[dx, dy, a] = [x for x, _ in xs]
    zero = [0.0] * (order + 1)
    out = {}
    for label, (dx, dy) in deltas.items():
        xs = by_delta.get((dx, dy, 0), zero)
        for i in range(3):
            other = by_delta.get((dx, dy, i), zero)
            if any((abs(x - y) > 2e-13 for x, y in zip(xs, other, strict=True))):
                raise ValueError(f'Triplet copies differ for {label}')
        out[label] = xs
    return out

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

def tensor_fit(grid, axes):
    """Apply the suite's univariate interpolation along each axis of a tensor grid."""
    for dim, nodes in enumerate(axes):
        updated = {}
        for idx in grid:
            if idx[dim] != 0:
                continue
            line = [idx[:dim] + (i,) + idx[dim + 1:] for i in range(len(nodes))]
            updated.update(zip(line, monomials(nodes, [grid[k] for k in line]), strict=True))
        grid = updated
    return grid

def triplets(result, points):
    energies = []
    for b in branches(result, points):
        branch, = b['branches']
        require(branch['multiplicity'] == 3, 'Expected an isolated triplet')
        energies.append(vector(branch['energy'], b['known_order'], 'triplet'))
    return energies

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Eqs. (1)–(4) and Figs. 1–2.
Recover the CuGeO₃ coefficients on independent coupling grids.
"""
import json
import math
from itertools import combinations
from itertools import product


DELTAS = {
    "t0": (0, 0), "t10": (1, -1), "t11": (1, 0), "t20": (2, -2),
    "t21": (2, -1), "t22": (2, 0), "t23": (1, 1), "t30": (3, -3),
    "t31": (3, -2), "t32": (3, -1), "t33": (3, 0), "t34": (2, 1),
}
# Interpolate first at fixed lambda, then at fixed mu. Both sets are dyadic.
GRIDS = {
    "lambda": ((-1, -.5, .5, 1), (-1, 0, .5, 1)),
    "mu": ((-.75, -.25, .25, .75), (-.5, 0, .25, .75)),
}
# Independent full-basis points (lambda, mu, A, B, order).
CONTROLS = {"mixed": (1, .375, .75, -.25, 3), "dimer": (1, .375, 0, 0, 4)}
MODEL = "cugeo3"


def observable(key):
    label, l, m, a, b = key
    if label.startswith("chi"):
        return f"{label}_Jl{l}_Jm{m}_Ja{a}_Jb{b}", int(label[-1])
    return f"{label}_l{l}_m{m}_A{a}_B{b}", l+m


def hopping_terms(runs, fixed):
    ratios, nodes = GRIDS[fixed]
    grid = {(i, j, k): hoppings(runs[f"{fixed}_{i}{j}{k}"], DELTAS)
            for i, j, k in product(range(4), repeat=3)}
    pure = hoppings(runs[fixed + "_zero"], DELTAS)
    z = nodes.index(0)
    out = {}
    for label in DELTAS:
        for n in range(4):
            values = {idx: h[label][n] for idx, h in grid.items()}
            for (r, i, j), c in tensor_fit(values, (ratios, nodes, nodes)).items():
                l, m = (n-r, r) if fixed == "lambda" else (r, n-r)
                if i <= l and j <= m:
                    out[label, l, m, i, j] = float(c)
                elif abs(c) > 2e-13:
                    raise ValueError(f"Invalid polynomial degree for {label} at {n}")
        values = [grid[k, z, z][label][4] for k in range(4)] + [pure[label][4]]
        for r, c in enumerate(monomials((*ratios, 0), values)):
            l, m = (4-r, r) if fixed == "lambda" else (r, 4-r)
            out[label, l, m, 0, 0] = float(c)
    return out


def sign_checks(runs):
    # Both printed fourth-order polynomials are even in mu. Read the
    # physical Gamma gap directly, without reconstructing any hoppings.
    ratios, nodes = GRIDS["lambda"]
    z = nodes.index(0)
    rows = []
    for ratio in (.5, 1):
        gaps = []
        for mu in (ratio, -ratio):
            name = f"lambda_{ratios.index(mu)}{z}{z}"
            xs, = triplets(runs[name], [[0, 0]])
            gaps.append(xs[4])
        odd = (gaps[0]-gaps[1])/2
        rows.append(dict(mu=ratio, positive=gaps[0], negative=gaps[1], odd=odd, odd_over_mu3=odd/ratio**3))
        if abs(odd/ratio**3 + 3/8) > 2e-13:
            raise ValueError("Changed fourth-order CuGeO3 Gamma asymmetry")
    write_csv("asymmetry.csv", rows)


def full_basis_checks(data, computed):
    # Compare a mixed point and the dimer line with independent full-basis runs.
    multiplicity = dict(t0=1, t10=2, t11=4, t20=2, t21=4, t22=4,
                        t23=2, t30=2, t31=4, t32=4, t33=4, t34=4)
    for name, (lam, mu, a, b, order) in CONTROLS.items():
        actual = hoppings(data[name], DELTAS)
        gap, = triplets(data[name], [[0, 0]])
        for n in range(order+1):
            total = 0
            for label, weight in multiplicity.items():
                x = math.fsum(v*lam**l*mu**m*a**i*b**j
                              for (target, l, m, i, j), v in computed.items()
                              if label == target and l+m == n)
                close(actual[label][n], x, label)
                total += weight*x
            close(gap[n], total, "full-basis Gamma gap")


def exchanges():
    # The susceptibility is linear and quadratic in the four couplings.
    # Use two signed sets of single-axis and two-axis samples.
    for scale in (1, -.5):
        for size in (1, 2):
            for indices in combinations(range(4), size):
                values = [scale if i in indices else 0 for i in range(4)]
                yield f"chi_{scale}_" + "".join(map(str, indices)), scale, indices, values


def fits(reported_fits):
    for name, (j, lam, alpha, mu, beta, c1, c2) in reported_fits.items():
        yield name, [j*(1+lam)/2, j*mu, j*lam*alpha, j*mu*beta], (c1, c2)


def susceptibility(result):
    xs = coefficients(result, "susceptibility")
    if not all(map(math.isfinite, xs)) or abs(xs[0]) > 2e-13 or abs(xs[1]-.25) > 2e-13:
        raise ValueError("Invalid CuGeO3 Curie constant")
    return xs[2]/xs[1], xs[3]/xs[1]


def thermal_terms(runs, scale):
    # Extract the quadratic coefficients from the values on the axes and
    # pairwise sums. Powers here refer to the bracket after the Curie factor.
    samples = {indices: susceptibility(runs[name])
               for name, s, indices, _ in exchanges() if s == scale}
    out = {}
    for indices, (linear, quadratic) in samples.items():
        i, j = indices[0], indices[-1]
        p = [0]*4
        p[i] = 1
        if i != j:
            quadratic -= samples[i,][1] + samples[j,][1]
            if abs(linear-samples[i,][0]-samples[j,][0]) > 2e-13:
                raise ValueError("Nonlinear first-order susceptibility")
        else:
            out["chi1", *p] = linear/scale
        p[j] += 1
        out["chi2", *p] = quadratic/scale**2
    if abs(samples[1, 2][1]-samples[0, 1][1]) > 2e-13:
        raise ValueError("Distance-two chains differ from the equivalent square lattice")
    return out


def fit_checks(runs, thermal, reported_fits):
    rows = []
    for name, values, reported in fits(reported_fits):
        for n, value in enumerate(susceptibility(runs[name]), 1):
            prediction = math.fsum(c*math.prod(x**p for x, p in zip(values, key[1:], strict=True))
                                   for key, c in thermal.items() if key[0] == f"chi{n}")
            if abs(value-prediction) > 2e-13:
                raise ValueError(f"CuGeO3 thermal interpolation at {name}")
            rows.append(dict(fit=name, observable=f"chi{n}", printed=reported[n-1], engine=value,
                             difference=value-float(reported[n-1])))
    write_csv("susceptibility.csv", rows)


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {'lambda_000': 3, 'lambda_001': 3, 'lambda_002': 3, 'lambda_003': 3, 'lambda_010': 3, 'lambda_011': 4, 'lambda_012': 3, 'lambda_013': 3, 'lambda_020': 3, 'lambda_021': 3, 'lambda_022': 3, 'lambda_023': 3, 'lambda_030': 3, 'lambda_031': 3, 'lambda_032': 3, 'lambda_033': 3, 'lambda_100': 3, 'lambda_101': 3, 'lambda_102': 3, 'lambda_103': 3, 'lambda_110': 3, 'lambda_111': 4, 'lambda_112': 3, 'lambda_113': 3, 'lambda_120': 3, 'lambda_121': 3, 'lambda_122': 3, 'lambda_123': 3, 'lambda_130': 3, 'lambda_131': 3, 'lambda_132': 3, 'lambda_133': 3, 'lambda_200': 3, 'lambda_201': 3, 'lambda_202': 3, 'lambda_203': 3, 'lambda_210': 3, 'lambda_211': 4, 'lambda_212': 3, 'lambda_213': 3, 'lambda_220': 3, 'lambda_221': 3, 'lambda_222': 3, 'lambda_223': 3, 'lambda_230': 3, 'lambda_231': 3, 'lambda_232': 3, 'lambda_233': 3, 'lambda_300': 3, 'lambda_301': 3, 'lambda_302': 3, 'lambda_303': 3, 'lambda_310': 3, 'lambda_311': 4, 'lambda_312': 3, 'lambda_313': 3, 'lambda_320': 3, 'lambda_321': 3, 'lambda_322': 3, 'lambda_323': 3, 'lambda_330': 3, 'lambda_331': 3, 'lambda_332': 3, 'lambda_333': 3, 'lambda_zero': 4, 'mu_000': 3, 'mu_001': 3, 'mu_002': 3, 'mu_003': 3, 'mu_010': 3, 'mu_011': 4, 'mu_012': 3, 'mu_013': 3, 'mu_020': 3, 'mu_021': 3, 'mu_022': 3, 'mu_023': 3, 'mu_030': 3, 'mu_031': 3, 'mu_032': 3, 'mu_033': 3, 'mu_100': 3, 'mu_101': 3, 'mu_102': 3, 'mu_103': 3, 'mu_110': 3, 'mu_111': 4, 'mu_112': 3, 'mu_113': 3, 'mu_120': 3, 'mu_121': 3, 'mu_122': 3, 'mu_123': 3, 'mu_130': 3, 'mu_131': 3, 'mu_132': 3, 'mu_133': 3, 'mu_200': 3, 'mu_201': 3, 'mu_202': 3, 'mu_203': 3, 'mu_210': 3, 'mu_211': 4, 'mu_212': 3, 'mu_213': 3, 'mu_220': 3, 'mu_221': 3, 'mu_222': 3, 'mu_223': 3, 'mu_230': 3, 'mu_231': 3, 'mu_232': 3, 'mu_233': 3, 'mu_300': 3, 'mu_301': 3, 'mu_302': 3, 'mu_303': 3, 'mu_310': 3, 'mu_311': 4, 'mu_312': 3, 'mu_313': 3, 'mu_320': 3, 'mu_321': 3, 'mu_322': 3, 'mu_323': 3, 'mu_330': 3, 'mu_331': 3, 'mu_332': 3, 'mu_333': 3, 'mu_zero': 4, 'mixed': 3, 'dimer': 4, 'chi_1_0': 4, 'chi_1_1': 4, 'chi_1_2': 4, 'chi_1_3': 4, 'chi_1_01': 4, 'chi_1_02': 4, 'chi_1_03': 4, 'chi_1_12': 4, 'chi_1_13': 4, 'chi_1_23': 4, 'chi_-0.5_0': 4, 'chi_-0.5_1': 4, 'chi_-0.5_2': 4, 'chi_-0.5_3': 4, 'chi_-0.5_01': 4, 'chi_-0.5_02': 4, 'chi_-0.5_03': 4, 'chi_-0.5_12': 4, 'chi_-0.5_13': 4, 'chi_-0.5_23': 4, 'fig3': 4, 'beta0': 4}
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
sign_checks(data)
main = hopping_terms(data, "lambda")
control = hopping_terms(data, "mu")
full_basis_checks(data, main)
thermal = thermal_terms(data, 1)
with open("fits.json", encoding="utf-8") as stream:
    reported_fits = json.load(stream)
fit_checks(data, thermal, reported_fits)
main.update(thermal)
control.update(thermal_terms(data, -.5))
controls = {}
for idx, x in main.items():
    key = (MODEL, *observable(idx))
    close(x, control[idx], key)
    if key in keys:
        values[key] = x
        controls[key] = control[idx]

assert len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
