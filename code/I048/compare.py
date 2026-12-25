"""Compare with Honecker, J. Phys.: Condens. Matter 11, 4697 (1999), Eqs. (3.1) to (3.7).

Every energy is divided by JΔ, and "power" is the power of 1/Δ that is left.
    neel_square_sites, neel_honeycomb   gap for one flipped spin, Eqs. (3.1) and (3.2)
    uud_layer   energy                  energy per site of the state with magnetization 1/3 (3.3)
                gap_plus, gap_minus     one more spin flipped up (3.5) or down (3.7), at k = 0
    kx,ky       particle, hole          the same at momentum k, in units of 2π, from the printed
                                        dispersions (3.4) and (3.6)
The paper gives the last three groups for h = 0.

Eq. (3.6) disagrees at four of the seven momenta. It takes the difference of the two states with an
up spin flipped, but their relative phase in the lowest state depends on k. To order 1/Δ the
energy is -|f|/2 with f = exp(i kx) + exp(i ky) + exp(-i(kx + ky)), and Eq. (3.6) has -Re f/2.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

plateau = result["uud_layer"]
h = plateau["h"]

for row in reference:
    n = int(row["power"])
    k = "0,0" if row["model"] == "uud_layer" else row["model"]

    # Take out the field energy -h Sᶻ, which is all in order zero.
    if row["model"].startswith("neel"):
        calculated = result[row["model"]][n]
    elif row["observable"] == "energy":  # Sᶻ = 1/6 per site
        calculated = plateau["energy"][n] + (h/6 if n == 0 else 0)
    elif row["observable"] in ("particle", "gap_plus"):  # Sᶻ rises by 1
        calculated = plateau["particle"][k][n] + (h if n == 0 else 0)
    else:  # Sᶻ falls by 1
        calculated = plateau["hole"][k][n] - (h if n == 0 else 0)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
