"""Compare with Rigol, Bryant and Singh, Phys. Rev. E 75, 061118 (2007).

Energy, entropy and heat capacity per spin with k_B = 1. The column "power" is the number of
squares or triangles, or the number of sites for the square-lattice Ising model of Fig. 9.
  s0                         entropy of the triangular Ising model at T = 0.005 for the
                             T = 0 values printed in Sec. V B
  table3solves               number of different graphs, Table III
  table3translated, table6   embeddings per site, Tables III and VI
  wynn4, wynn5               Fig. 9 after four or five cycles of Wynn's algorithm, Sec. III
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("graphs.json") as f:
    graphs = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Square-lattice Ising model. The weight of a graph is its heat capacity minus the weights of
# the graphs it contains. "embeddings" counts the copies of a graph per lattice site.
heat = result["graphs"]
weight = {}
increment = np.zeros((16, len(heat["T"])))
for name, graph in graphs.items():  # small graphs first
    weight[name] = np.array(heat[name]) - sum(m*weight[g] for g, m in graph["subgraphs"].items())
    increment[graph["sites"]] += graph["embeddings"]*weight[name]
ising = {"T": heat["T"], "heat_capacity": increment.cumsum(axis=0)}  # by number of sites

# Wynn, Eq. (6): ε_k(n) = ε_{k-2}(n+1) + 1/[ε_{k-1}(n+1) - ε_{k-1}(n)], starting from the sums for
# 1 to 15 sites. A cycle is two steps. Equal sums give 1/0, which drops out one step later.
before, epsilon = np.zeros((15, len(heat["T"]))), ising["heat_capacity"][1:]
for cycle in range(1, 6):
    for _ in range(2):
        with np.errstate(divide="ignore", invalid="ignore"):
            before, epsilon = epsilon, before[1:len(epsilon)] + 1/np.diff(epsilon, axis=0)
    ising[f"wynn{cycle}"] = epsilon[-1]

for row in reference:
    n = int(row["power"])
    if row["channel"] == "solves":
        calculated = result[row["model"]]["graphs"][n]
    elif row["channel"] == "translated":
        calculated = result[row["model"]]["embeddings"][n]
    else:
        run = ising if row["model"] == "squareIsing" else result[row["model"]]
        at = run["T"].index(float(row["temperature"]))
        if row["observable"].startswith("wynn"):
            calculated = run[row["observable"]][at]
        else:
            calculated = run[row["channel"]][n][at]

    top, _, bottom = row["source"].partition("/")  # Table VI prints fractions.
    residual = calculated - float(top)/float(bottom or 1)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
