"""Compare Rigol's open symbols in Fig. 1 and the no-quench entropy in Fig. 2(a)."""
import csv
import json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    points = list(csv.DictReader(f))

for point in points:
    j = data["T"].index(int(point["temperature"]))
    if point["figure"] == "1":
        # Eq. (2). The quench conserves the final energy E₀ + Λ〈W〉.
        energy = data["E"][17][j]
        shift = float(point["coupling"]) * data["W"][17][j]
        value = abs(shift) / abs(energy)
    else:
        # Eq. (3) at Λ = 0. The initial Gibbs state is stationary.
        length = int(point["length"])
        entropy = data["S"][17][j]
        value = (entropy - data["S"][length-1][j]) / entropy

    paper = float(point["reference"])
    low, high = float(point["lower"]), float(point["upper"])
    error = float(point["atol"]) + float(point["rtol"]) * abs(paper)
    inside = low - error <= value <= high + error
    point["actual"] = value
    point["residual"] = value - paper
    point["decision"] = "inside" if inside else "outside"
    # A diagnostic for a graph on a positive log axis. Keep the signed grade.
    if point["figure"] == "2(a)":
        point["magnitude_residual"] = abs(value) - paper
        point["magnitude_inside"] = low - error <= abs(value) <= high + error
    else:
        point["magnitude_residual"] = point["magnitude_inside"] = ""

with open("comparison.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=points[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(points)

for figure in ("1", "2(a)"):
    group = [p for p in points if p["figure"] == figure]
    inside = sum(p["decision"] == "inside" for p in group)
    print(f"Fig. {figure}   {inside} of {len(group)} inside the printed intervals")
