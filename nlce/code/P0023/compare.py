"""Compare with Ixert, Tischler and Schmidt, Phys. Rev. B 92, 174422 (2015), Figs. 6-9.

Ground-state energy per spin, with J = 1. The column "x" is λ, except in Fig. 8 and the lower
inset of Fig. 6. There λ is in the column "exchange", and x is N or 1/N.
  chain2 to chain4   Fig. 6, the chain of triangles in Fig. 4 to order N, ε(N) = E_N - E_{N-1}, Eq. (9)
  chain3d, chain4d   upper inset of Fig. 6, the contribution of order N, ε(N) - ε(N-1)
  mag8 to mag10      lower inset of Fig. 6, its magnitude at λ = 0.8, 0.9 and 1
  full3              Fig. 7, the kagome lattice with all clusters of up to three triangles
  weighted           Fig. 8, minus the contribution of all chains of N triangles on the kagome lattice
  reorg1, reorg2     Fig. 9, the reorganized expansion with the clusters of Fig. 3 only

The caption of Fig. 8 gives energies per site, but its points are three times larger, as if they
were per triangle. The last line printed tests that.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Chains of N triangles on the kagome lattice, per up-triangle. A chain leaves a triangle by a
# corner other than the one it came in by, so each step after the first can go four ways:
# 6/2, 6·4/2, and 6·4·4/2 less the 3 that close around a hexagon.
chains = {2: 3, 3: 12, 4: 45}

per_triangle = []
for row in reference:
    observable, N = row["observable"], int(row["power"])
    run = result[row["exchange"]]

    E = [0] + [run[f"chain {n}"] for n in range(1, 5) if f"chain {n}" in run]
    def epsilon(n):
        return E[n] - E[n-1]
    def weight(n):  # of an open chain of n triangles, Eq. (3)
        return epsilon(n) - epsilon(n-1) if n > 1 else E[1]

    if observable in ("chain2", "chain3", "chain4"):
        calculated = epsilon(N)
    elif observable in ("chain3d", "chain4d"):
        calculated = weight(N)
    elif observable in ("mag8", "mag9", "mag10"):
        calculated = abs(weight(N))
    elif observable == "weighted":
        calculated = -chains[N]*weight(N)
        per_triangle.append(abs(calculated - float(row["source"])) <= float(row["tolerance"]))
    elif observable == "full3":
        calculated = run["kagome"]
    else:
        # "Triangle 1": three triangles must all be neighbours. The lattice has nine open chains
        # of three per up-triangle, which are left out.
        calculated = run["kagome"] - 9*weight(3)
        if observable == "reorg2":
            # "Triangle 2" adds three rhombi. The weight of one is its energy less the weights of
            # the clusters inside it: both kinds of closed three, five pairs and four triangles.
            # The two open chains of three inside it are not part of this expansion.
            both_threes = calculated - 3*weight(2) - weight(1)
            calculated += 3*(run["rhombus"] - both_threes - 5*weight(2) - 4*weight(1))
    calculated /= 3  # spins per up-triangle

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("As energies per triangle,", sum(per_triangle), "of", len(per_triangle), "points of Fig. 8 would agree")
