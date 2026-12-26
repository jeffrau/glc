"""Compare with Jaubert et al., Phys. Rev. Lett. 115, 267208 (2015). Yb2Ti2O7.

Fig. 2 shows ΔC = C_U(1) - C_SFM against the temperature x (K) for seven values of J1 (meV), which is
"observable" in reference.csv. Each curve is a band that fades from the full colour to white. The full
colour is at the Euler sum E4 through four tetrahedra (power 4) and white is at E3 through three
(power 3). Where the band is too thin to separate them, the line is compared with E4.
Fig. 3(a) shows the spin-flip and non-spin-flip neutron intensity at J1 = -0.06 meV and 1 K,
in units of the largest spin-flip intensity.
The coefficient file attached to the supplement gives the correlators of the order parameters as a series
in β = 1/T (1/K). Its coefficients hold six to eight digits, so one part in a million is allowed.
The inset of Fig. 2, "inset" in reference.csv, shows ΔC from nine Padé approximants [m/n] to these series
with m + n = 8 or 7. The supplement lists them but not how they are averaged. This is the plain mean, from
3 K up, where all nine agree within the line width. The allowance is one pixel plus half their spread.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def inset(series, T):
    """Mean of ΔC = C_U(1) - C_SFM over the nine approximants"""
    dC = []
    for m, n in [(4, 4), (5, 3), (3, 5), (6, 2), (2, 6), (4, 3), (3, 4), (5, 2), (2, 5)]:
        u, a, b, c = (glc.pade(series[name][:m+n+1], m, n).evaluate(1/T)
                      for name in ("U1 U1", "SFM1 SFM1", "SFM2 SFM2", "SFM1 SFM2"))
        dC.append(u - (a + b)/2 - np.sqrt((a - b)**2/4 + c**2))
    return np.mean(dC)

for row in reference:
    if row["observable"] == "inset":
        calculated = inset(result["series"][row["model"].split()[2]], float(row["x"]))
    elif row["x"]:
        curve = result["dC"][row["observable"]]["E" + row["power"]]
        calculated = curve[result["T"].index(float(row["x"]))]
    else:
        J1 = row["model"].split()[2]  # J1 = -0.09 meV
        calculated = result["series"][J1][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

for key in ("fig3a-sf", "fig3a-nsf"):
    with open(f"map-{key}.json") as f:
        paper = json.load(f)
    # Cells whose colour does not fix a value are None in the file and nan here.
    values, half_width = (np.array(paper[k], dtype=float) for k in ("values", "half_width"))
    difference = np.abs(result["maps"][key]["values"] - values)
    print(f"{key}: average difference {np.nanmean(difference):.4f} of the largest SF intensity, "
          f"largest {np.nanmax(difference):.4f}, beyond the colour resolution at "
          f"{(difference > half_width).sum()} of {np.isfinite(difference).sum()}")
