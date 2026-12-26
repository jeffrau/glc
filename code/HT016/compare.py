"""Compare with Oitmaa et al., Phys. Rev. B 88, 220404(R) (2013), Supplementary Tables I-VII.

The tables give coefficients of βⁿ per spin, with β in 1/K:
  I and II  log Z with two and with four couplings
  III       χ_xx/β and χ_yy/β, which the paper finds equal
  IV-VI     second, fourth and sixth cumulants of Σ_i Sˣ_i and Σ_i Sʸ_i. The second and the
            fourth have one column for both
  VII       χ/β along [111], without the factor μ_B²/k_B
The last column of Table VI is the difference of its two printed columns.

Where they disagree:
  Table III at β², β⁵ and β⁶ and Table VII at β¹ are off by up to three units in the last digit.
  Table VI at β³ has 243.939243681 for x and 243.939243680 for y. The calculated value is
  243.9392436805 for both, so either row can fail by the last bits of the calculation.
  The differences in Table VI at β⁴ and β⁸ are off by 6·10⁻⁹ and 8·10⁻⁸. The paper subtracts two
  rounded numbers, which allows 10⁻⁸ and 10⁻⁷, twice the tolerance used here.
  Tables I and II at β¹², their last power, are off by 8·10⁻¹⁰ and 3·10⁻⁹. With the exchange
  scaled by 3, which changes all the rounding, GLC gives the same values.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = {name: np.array(series) for name, series in json.load(f).items()}
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {
    "Table I · Log partition function per spin": result["log Z, two couplings"],
    "Table II · Log partition function per spin": result["log Z"],
    # Dividing by β shifts the powers by one.
    "Table III · χxx / β": result["chi x"][1:],
    "Table III · χyy / β": result["chi y"][1:],
    "Table IV · Second cumulant along x": result["C2 x"],
    "Table IV · Second cumulant along y": result["C2 y"],
    "Table V · Fourth cumulant along x": result["C4 x"],
    "Table VI · Sixth cumulant along x": result["C6 x"],
    "Table VI · Sixth cumulant along y": result["C6 y"],
    "Table VI · Sixth cumulant difference, x minus y": result["C6 x"] - result["C6 y"],
    "Table VII · Uniform [111] susceptibility / β": result["chi 111"][1:],
}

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
