import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "75ebf6678b120a0e2cf2a3c98b20a9f76fd58b0ca09da8551d8a244aba52cee5",
    "local-reference.csv": "0af7409f6661f38fa43e13a3d450ada6b496080a1d9d21a5d55f4f48b7ab0761",
    "ring-reference.csv": "85aa060781f861bf9f826b3663903e5ec9260b2cb97bb48cd366d090cc10225c",
    "weiss-reference.csv": "b451a6ace8dca621eaee981740f8f0581736ebe70275b5cbe0f85d5f22eea534"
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

def key(row):
    return (row['model'], row['observable'], int(row['power']))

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
    """Third-neighbour coupling from the ice-state energies, Eq. (G2)."""
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    require(len(data) == 6, "Expected two probes on each of three states")
    rows = []
    slopes = []
    for state in ("uniform", "stripe", "kagome"):
        line = data[state+"_line"]
        across = data[state+"_hexagon"]
        e0, e1, e2 = line["energy"]
        close(e0, -.25, "Ising ice energy per site")
        close(e1, 0, "First-order shift")
        for i, e in enumerate(across["energy"]):
            close(e, line["energy"][i], "Passive probe independence")
        x, y = line["zz"][0], across["zz"][0]
        row = dict(state=state, E2=e2, line_ZZ=x, hexagon_ZZ=y, line_J3="", hexagon_J3="",
                   intercept=e2+3*x)
        if state == "uniform":
            base, u, v = e2, x, y
        else:
            row["line_J3"] = -(e2-base)/(x-u)
            row["hexagon_J3"] = -(e2-base)/(y-v)
            slopes.append(row["line_J3"])
        rows.append(row)
    close(*slopes, "Two independent energy differences")
    close(rows[0]["intercept"], -7/4, "Uniform offset")
    require(abs(rows[1]["hexagon_J3"]-rows[2]["hexagon_J3"]) > 1, "Control lost contrast")
    write_csv("states.csv", rows)

    values = {("Jzpm", "ferromagnetic_J3", 2): slopes[0]}

    references = read_csv("base-reference.csv")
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

def check_ring():
    """Ring exchange on a flippable hexagon, Eq. (G1)."""
    import json
    import math
    from fractions import Fraction



    def residue(data, state, pins, rows):
        # With a gap pins*h to the reversed state, E6 = -sum |K3|²/(pins*h) + O(1).
        samples = []
        for n in (6, 10, 14):
            h = Fraction(1, 10**n)
            e = list(map(Fraction, data[f"{state}_{h}"]))
            require(len(e) == 7 and e[1] == 0, "Missing sixth order or unexpected linear term")
            r = -pins*h*e[6]
            samples.append((h, r))
            rows.append(dict(state=state, h=float(h), pins=pins, E2=float(e[2]), E3=float(e[3]),
                             E6=float(e[6]), negative_gap_times_E6=float(r)))

        # Two successive linear intercepts test convergence as the field tends to zero.
        (a, x), (b, y), (c, z) = samples
        early = (a*y-b*x)/(a-b)
        late = (b*z-c*y)/(b-c)
        require(abs(late-early) < Fraction(1, 10**10) and abs(late-z) < Fraction(1, 10**10), "Unstable residue")
        return late


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["ring"]

    rows = []
    full = residue(data, "all", 6, rows)
    one = residue(data, "one", 1, rows)
    cancel = residue(data, "twist", 6, rows)
    require(len(data) == 9 and full > 0 and abs(cancel) < Fraction(1, 10**12), "Ring cancellation failed")
    close(float(one), float(full), "One pin versus six")
    write_csv("residues.csv", rows)

    values = {("Jpm", "abs_K", 3): math.sqrt(full)}

    references = read_csv("ring-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("ring-comparison.csv", comparisons)


check_ring()

def check_local():
    """Coefficients of the local-frame susceptibility in Eq. (B2)."""
    import json
    import math


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["local"]

    g, z = 4.32, 1.80
    c = (2*g*g+z*z)/12
    rows, D, values = [], {}, {}
    require(len(data) == 5, "Expected four unit exchanges and the local fit")
    for key, chi in data.items():
        J = tuple(map(float, key.split(",")))
        d = chi["x"][2]
        for axis in "xyz":
            a0, a1, a2 = chi[axis]
            close(a0, 0, "Constant susceptibility")
            close(a1, c, "Curie coefficient")
            close(a2, d, "Cubic symmetry")
        D[J] = d
        rows.append(dict(Jzz=J[0], Jpm=J[1], Jpp=J[2], Jzpm=J[3],
                         chi1=chi["x"][1], chi2=d, B2_bracket=24*d,
                         theta_mK=1000*d/(c*.08617333262)))
    # Remove the known g factors from the bracket of B2, which is 24 times chi_2.
    terms = [("Jzz", "gz2", z*z), ("Jpm", "gxy2", g*g), ("Jpp", "gxy2", g*g),
             ("Jzpm", "sqrt2_gxy_gz", math.sqrt(2)*g*z)]
    fit = (.17, .05, .05, -.14)
    total = 0
    for i, (j, term, factor) in enumerate(terms):
        unit = tuple(int(k == i) for k in range(4))
        values[j, term, 2] = 24*D[unit]/factor
        total += fit[i]*D[unit]
    close(total, D[fit], "Rounded Eq. (5) response")
    write_csv("local.csv", rows)

    references = read_csv("local-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("local-comparison.csv", comparisons)


check_local()

def check_weiss():
    """Cubic susceptibility, Eq. (B1), and the Curie–Weiss temperature after Eq. (3)."""
    import json
    import math


    kB = .08617333262  # meV/K
    g, z = 4.32, 1.80


    def local(J):
        a, b, c, d = J  # Transformation below Eq. (4).
        return (-(2*a-b+2*c+4*d)/3, (2*a-b-c-2*d)/6, (a+b-2*c+2*d)/6,
                (a+b+c-d)/(3*math.sqrt(2)))


    def theta(L):
        zz, pm, pp, zp = L
        return 1000*(z*z*zz-4*g*g*(pm+2*pp)-8*math.sqrt(2)*g*z*zp)/(2*kB*(2*g*g+z*z))


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["weiss"]

    # In units of mu_B², chi = C beta + D beta². B1's bracket is -72 D.
    rows, D, values = [], {}, {}
    fit = (-.09, -.22, -.29, .01)
    unit = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    C = (2*g*g+z*z)/12
    require(len(data) == 20, "Expected five Hamiltonians at four g tensors")
    for key, chi in data.items():
        model, probe = key.split(";")
        J = tuple(map(float, model.split(",")))
        u, v = map(float, probe.split(","))
        c = (2*u*u+v*v)/12
        d = chi["x"][2]
        for axis in "xyz":
            a0, a1, a2 = chi[axis]
            close(a0, 0, "Constant susceptibility")
            close(a1, c, "Curie coefficient")
            close(a2, d, "Cubic symmetry")
        D[J, u, v] = d
        rows.append(dict(J1=J[0], J2=J[1], J3=J[2], J4=J[3], gxy=u, gz=v,
                         chi1=chi["x"][1], chi2=d, B1_bracket=-72*d))
    for i, J in enumerate(unit, 1):
        x, y = D[J, 1, 0], D[J, 0, 1]
        cross = D[J, 1, 1]-x-y
        close(D[J, g, z], x*g*g+cross*g*z+y*z*z, "Quadratic moment dependence")
        for k, t in zip(("gxy2", "gxy_gz", "gz2"), (x, cross, y)):
            values[f"J{i}", k, 2] = -72*t
    for u, v in [(g, z), (1, 0), (0, 1), (1, 1)]:
        close(D[fit, u, v], sum(j*D[e, u, v] for j, e in zip(fit, unit)), "Exchange linearity")
    measured = 1000*D[fit, g, z]/(C*kB)
    values["Eq3", "theta_CW_mK", 2] = measured
    write_csv("curvatures.csv", rows)

    # A rounding witness on the .001 meV grid, never substituted for the printed fit.
    checks = []
    for name, J in [("Eq3", fit), ("rounding_control", (-.091, -.219, -.290, .007))]:
        zz, pm, pp, zp = L = local(J)
        require(tuple(round(x, 2) for x in J) == fit and
                tuple(round(x, 2) for x in L) == (.17, .05, .05, -.14), "Rounding cell")
        t = 1000*sum(j*D[e, g, z] for j, e in zip(J, unit))/(C*kB)
        close(t, theta(L), "B2 versus cubic GLC response")
        if name == "Eq3":
            close(t, measured, "Direct calculation")
        else:
            require(abs(t-312) < .5, "Rounding witness no longer reaches 312 mK")
        ratio = zp*zp*zz/(4*pm**3)
        require(abs(ratio-6.2) < .05, "Appendix G ratio")
        checks.append(dict(case=name, J1=J[0], J2=J[1], J3=J[2], J4=J[3], Jzz=zz,
                           Jpm=pm, Jpp=pp, Jzpm=zp, theta_mK=t, J3_over_K=ratio))
    write_csv("rounding.csv", checks)

    references = read_csv("weiss-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("weiss-comparison.csv", comparisons)


check_weiss()
