"""Compare with Koga, Tomishige and Nasu, J. Supercond. Nov. Magn. 32, 1827 (2019), Table 1.

The table lists the even powers of JK/JH, for each dimer:
  energy  a_n in E_g/N, in units of JH
  rung    b_n in the correlation <S_1·S_2> between the layers
The correlation is the derivative of E_g with respect to JH at fixed JK. With
E_g = JH Σ_n a_n (JK/JH)^n this gives b_n = (1 - n) a_n, which is used for every power here.
The correlation measured by GLC tests it through n = 6.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# There are two dimers in a cell.
a = np.array(result["energy"])/2
b = (1 - np.arange(len(a)))*a
series = {"energy": a, "rung": b}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

measured = np.array(result["correlation"])/2
print("Measured correlation minus (1 - n) a_n, largest:", abs(measured - b[:len(measured)]).max())
