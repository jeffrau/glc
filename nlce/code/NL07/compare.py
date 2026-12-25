"""Compare with Sherman and Singh, Phys. Rev. B 97, 014423 (2018).

Lengths are in units of the distance a between neighbours, and energies in units of J.
  f2      moments ρ0 (a) and ρ2 (b) summed over the neighbours d0 to d3 of Table I
  f4      ρ0(q), from ρ(q) = Σ_r ρ(r) cos(q·r). "map" is q_y
  f5      ρ0, ρ2, ρ4 and ρ6 on site (a), at K (b) and at M (c)
  f6, f7  S(q, ω) at K and M from Eq. (9)
  f8, f9  averages over all directions of q, Eq. (10), of ρ0(q) and S(q, ω)
The column "actual" follows the printed equations and "alternative" a different reading:
the size of the sum in f2, 4π times the average in f8, and S(q, -ω) in f6, f7 and f9.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
with open("maps.json") as f:
    pixels = json.load(f)

# Sums over all pairs, per site. Indices: moment 0 or 2, pair, order, temperature.
rho = np.array([result["moment0"], result["moment2"]])
i, j, dx, dy = np.array(result["pairs"]).T
sites = np.array([[0, 0], [1, 0], [1/2, 3**0.5/2]])
r = np.outer(dx, [2, 0]) + np.outer(dy, [1, 3**0.5]) + sites[j] - sites[i]
distance = np.linalg.norm(r, axis=1)

# Table I. Sites at distance 2 lie along a line of bonds or across a hexagon. d3 is the
# second kind, for which the site at the middle of r is missing.
across = [(0, 1, -1), (0, -1, 1), (1, 0, 1), (1, 0, -1), (2, 1, 0), (2, -1, 0)]
hexagon = np.array([a == b and (a, x, y) in across for a, b, x, y in result["pairs"]])
shell = {"d0": distance < 0.1, "d1": abs(distance - 1) < 0.1,
         "d2": abs(distance - 3**0.5) < 0.1, "d3": hexagon}
K, M = [4*np.pi/3, 0], [np.pi, -np.pi/3**0.5]

def average(q):
    """sin(qr)/(qr) for every pair, Eq. (10)."""
    return np.sinc(np.outer(distance, q)/np.pi)

def S(rho0, rho2, w, T):
    """Eq. (9), S = 2Φ/(1 + exp(ω/T)), where Φ is a Gaussian with moments ρ0 and ρ2."""
    variance = rho2/rho0
    Phi = rho0*np.exp(-w*w/(2*variance))/np.sqrt(2*np.pi*variance)
    return 2*Phi/(1 + np.exp(w/T))

# Frequencies that fit the four panels of Fig. 7, whose caption gives 0.25, 0.5, 1 and 2.
fitted = {"f7a": 0.1, "f7b": 0.3, "f7c": 0.7, "f7d": 1.0}

for row in reference:
    name, x, T = row["observable"], float(row["x"]), float(row["T"])
    at_T = rho[:, :, int(row["power"]), result["T"].index(T)]
    figure, alternative = name[:2], ""
    if figure == "f2":
        calculated = at_T[0 if name[2] == "a" else 1, shell[name[-2:]]].sum()
        alternative = abs(calculated)
    elif figure == "f4":
        qy = float(row["transform"].removeprefix("map"))
        calculated = at_T[0] @ np.cos(r @ [x, qy])
    elif figure == "f8":  # x is q in 1/Å and a = 3.4 Å.
        calculated = (at_T[0] @ average(x*3.4)).item()
        alternative = 4*np.pi*calculated
    else:
        if name.startswith("f5a"):
            rho0, rho2 = at_T[:, shell["d0"]].sum(axis=1)
        else:
            at_K = name.startswith("f5b") or row["model"] == "K"
            rho0, rho2 = at_T @ np.cos(r @ (K if at_K else M))
        if figure == "f5":  # The Gaussian gives the fourth and sixth moments.
            calculated = {"0": rho0, "2": rho2, "4": 3*rho2**2/rho0,
                          "6": 15*rho2**3/rho0**2}[name[-1]]
        else:
            w = float(row["transform"].split("=")[1])
            calculated = S(rho0, rho2, w, T)
            alternative = S(rho0, rho2, -fitted.get(name, w), T)

    residual = calculated - float(row["source"])
    if not row["tolerance"]:
        status = "ungraded"  # The curve cannot be assigned without a guess.
    else:
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, alternative=alternative, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row["status"] for row in reference if row["tolerance"]]
print(graded.count("match"), "of", len(graded), "agree")

# Every pixel of the maps in Figs. 4 and 9 that is not covered by a label. In Fig. 9 x is q in
# 1/Å and y is ω. The moments are averaged over directions before Eq. (9).
with open("maps.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["panel", "T", "x", "y", "source", "width", "actual", "residual", "alternative"])
    for panel in sorted({p["panel"] for p in pixels}):
        points = [p for p in pixels if p["panel"] == panel]
        x, y, source, width = np.array([[float(p[k]) for k in ("x", "y", "source", "width")]
                                        for p in points]).T
        T = float(points[0]["T"])
        at_T = rho[:, :, 7, result["T"].index(T)]
        if panel.startswith("f4"):
            calculated = at_T[0] @ np.cos(r @ [x, y])
            alternative = [""]*len(points)
        else:
            calculated = S(*(at_T @ average(3.4*x)), y, T)
            # Integrated over angles with a = 3.42 Å, which fits every pixel.
            alternative = 4*np.pi*S(*(at_T @ average(3.42*x)), -y, T)
        inside = abs(calculated - source) <= width + 2e-9
        print(panel, inside.sum(), "of", len(points), "pixels agree")
        writer.writerows(zip([panel]*len(points), [T]*len(points), x, y, source, width,
                             calculated, calculated - source, alternative))
