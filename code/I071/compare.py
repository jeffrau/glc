"""Compare with Gelfand, Singh and Huse, Phys. Rev. B 40, 10801 (1989).

Table I lists the coefficients of λⁿ in 8E, with E the energy per spin, and in the dimerization
    D = 4 [<S(2,0)·S(1,0)> - <S(0,0)·S(1,0)>],  Eq. (3.1),
where (0,0) and (1,0) form a dimer. Each S·S is three times SᶻSᶻ. In reference.csv the model
"0.5,0.25" means J2 = 0.5, J3 = 0.25. One value disagrees, 8E at λ⁵ for J2 = 0.5 and J3 = 0.25.
It is 0.174255 to six digits and the table has 0.17425.

Figs. 6 and 7 show both at λ = 1, against J3 with J2 = 0 and against J2 with J3 = 0 (column x).
  C4, C5, S4, S5   sum of 8E through λ⁴ or λ⁵, for columnar (C) or staggered (S) dimers
  C22, S22         its [2/2] Padé approximant
  D13, D31, D22    Padé approximants of D for columnar dimers
In [L/M] the numerator has degree L, as in Gelfand's Phys. Rev. B 42, 8206 (1990). This paper
does not say.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

E8, D = {}, {}
for name, run in result.items():
    E8[name] = 8*np.array(run["energy"])
    if "inside" in run:
        D[name] = 4*3*(np.array(run["between"]) - np.array(run["inside"]))

for row in reference:
    name, n = row["observable"], int(row["power"])
    if not row["x"]:  # Table I
        J2, J3 = row["model"].split(",")
        table = E8 if name == "8E" else D
        calculated = table[f"columnar J2={J2} J3={J3}"][n]
    else:
        if name[0] == "D":
            series = D[f"columnar J2={row['x']} J3=0"]
        else:
            series = E8[f"{row['model']} J2=0 J3={row['x']}"]
        if len(name) == 3:
            calculated = glc.Series(series[:n+1]).pade(int(name[1]), int(name[2])).evaluate(1).real
        else:
            calculated = sum(series[:n+1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
