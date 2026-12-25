"""Compare with Fukumoto, J. Phys. Soc. Jpn. 69, 2755 (2000).

  dimer   ground-state energy per dimer, -3/4, and the spin gap Δsg, Eq. (5)
  1n, 3n  interaction V(S) of two triplets on first and third neighbours with total spin S, Table I.
          For first neighbours only the term in λ is compared, because later ones can depend on
          the choice of effective Hamiltonian.
  Eq10    energies of the p_x and p_y pairs with S = 1, Eq. (10), at q = (π/2, 0) and (π/3, 0).
          The two agree through λ³, and through λ² also for all q ("common").
  Sigma   splitting of these pairs at q = (π/3, π/3), λ⁵ cos q sin² q/8, text after Eq. (10)

Four λ⁵ terms of Eq. (10) disagree. Exchanging qx and qy in the last term of Eq. (10a), the one with
8 cos² qx, gives the calculated values at both momenta.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def interaction(pair, S, n):
    """Two spins 1 have total spin 0, 1 and 2 once each, and only those with S ≥ M have a state with
    Sᶻ = M. So the sum of the diagonal elements with M = S minus that with M = S + 1 is V(S)."""
    return (sum(series[n] for M, series in result[pair] if M == S)
            - sum(series[n] for M, series in result[pair] if M == S + 1))

branches = {}
for q, states in result["pairs"].items():
    # Of the four bound pairs with S = 1, the lower two at order λ² are the s states. Their splitting
    # at order λ⁴ contains [1 + (cos qx - cos qy)²]^½, the root in Eq. (9) for the mixing of s_x and
    # s_y. The upper two are the p states.
    triplets = sorted((energy for multiplicity, energy in states if multiplicity == 3),
                      key=lambda energy: energy[2])
    # Which of these is p_x is inferred from Eq. (10), which has it above p_y at order λ⁴ for qy = 0.
    # At q = (π/3, π/3) they mix and split at order λ⁵.
    lower, upper = sorted(triplets[2:], key=lambda energy: [round(e, 9) for e in energy[4:]])
    branches[q] = {"px": upper, "py": lower}

for row in reference:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    if model == "dimer":
        # GLC gives the energy per spin.
        calculated = 2*result["energy"][n] if observable == "energy" else result["triplet"][n]
    elif model in ("1n", "3n"):
        calculated = interaction(model, int(observable[1]), n)
    elif model == "Sigma":
        calculated = branches["Sigma"]["px"][n] - branches["Sigma"]["py"][n]
    else:
        q, _, branch = observable.partition("_")
        calculated = branches["pi/2" if q == "common" else q][branch or "px"][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
