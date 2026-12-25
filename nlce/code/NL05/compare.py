"""Compare with Fig. 2(d-f) of Khatami, Singh and Rigol, Phys. Rev. B 84, 224411 (2011).

Heat capacity, entropy and uniform susceptibility per spin, summed through five and six
dimers (column "power"). The weight of a cluster is its value minus the weights of all the
smaller clusters inside it. "copies" is its number of placements in the 12-spin unit cell.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("clusters.json") as f:
    clusters = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

sums = {}
for quantity in ("heat_capacity", "entropy", "chi_z"):
    weight = {}
    increment = np.zeros((7, len(result["T"])))
    for name, cluster in clusters.items():  # small clusters first
        weight[name] = (np.array(result[name][quantity])
                        - sum(m*weight[c] for c, m in cluster["subclusters"].items()))
        increment[cluster["dimers"]] += cluster["copies"]*weight[name]/12
    sums[quantity] = increment.cumsum(axis=0)

as_drawn, exchanged = [], []
for row in reference:
    n, at = int(row["power"]), result["T"].index(float(row["x"]))
    calculated = sums[row["observable"]][n, at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

    as_drawn.append(residual/float(row["tolerance"]))
    other = sums[row["observable"]][11 - n, at]
    exchanged.append((other - float(row["source"]))/float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The figure does not say which colour is which order. We take black for five dimers and red
# for six. The other choice fits less well, though it also stays within the tolerances.
rms = [np.sqrt(np.mean(np.square(r))) for r in (as_drawn, exchanged)]
print("rms residual / tolerance: %.3f, or %.3f with the two orders exchanged" % tuple(rms))
