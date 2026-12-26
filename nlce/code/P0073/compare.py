"""Compare with Fig. 6 of Beare et al., Phys. Rev. B 108, 174411 (2023).

M/h in emu/(mol Ce Oe) for h = 0.1 and 1 T along [111] and [1-10]. The curves are Euler
transforms of the sums S_0, ..., S_4 through 0 to 4 tetrahedra. The paper does not say how many
orders are summed before the transform starts. Starting at S_0,
    (S_0 + 4 S_1 + 6 S_2 + 4 S_3 + S_4)/16,
is inferred from the figure, because it is the one choice that fits every point. The points are
therefore not graded. For comparison, "from_S2" is the transform that starts at S_2, and "S4" is
the plain sum. The script prints how many points lie within the drawn width ("resolution") when
the transform starts at S_0, S_1, ... S_4.
"""
import csv
import json
import numpy as np
import glc

N_A_mu_B = 6.02214076e23 * 9.2740100783e-21  # emu/mol
oersted = 1e4                                # per tesla

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

inside = [0]*5
for row in reference:
    run = result[row["model"]]
    at = run["T"].index(float(row["x"]))
    S = [N_A_mu_B*M[at]/(run["h"]*oersted) for M in run["M"]]

    # Euler transform that starts at S_k. For k = 4 it is the plain fourth-order sum.
    steps = np.diff(S, prepend=0).tolist()
    euler = [glc.euler(increments=steps, start=k+1) for k in range(4)] + [S[4]]
    for k in range(5):
        inside[k] += abs(euler[k] - float(row["source"])) <= float(row["resolution"])
    row.update(actual=euler[0], residual=euler[0] - float(row["source"]),
               from_S2=euler[2], S4=euler[4], status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
for k in range(5):
    print(f"starting at S_{k}: {inside[k]} of {len(reference)} within the drawn width")
