"""Compare with Kawasaki and Tahir-Kheli, Phys. Rev. B 17, 2245 (1978), Eqs. (2.8)-(2.10).

The paper expands the second and fourth moments of the susceptibility for site dilution,
    ω⁽²⁾ = J² Σ U_n Θ⁻ⁿ,  ω⁽⁴⁾ = J⁴ Σ V_n Θ⁻ⁿ,  Θ = k_B T/J.
The factor β of Eq. (2.7b) is left out here, as in Eq. (2.6). At infinite temperature U_0 and
V_0 are then the second and fourth moments of the spin correlation function, Eq. (2.7c). The
paper takes its symbol x from earlier work. It is read here as S(S + 1)/3, which every value
but one confirms.

"moment" is U_0 or V_0 for S = 1/2. A model "m,lattice,i" has c = 2/m and k = (i/4) b1.

"Uprime" is U_n' for the undiluted magnet, from U_n = 4x² (Σ_1 - z) U_n' with
coordination z and Σ_1 = Σ_δ cos k·δ. The double commutator of H with S_k gives this moment
from the correlation of neighbours, and so from the energy per site E(β):
    ω⁽²⁾ = (4/3)(Σ_1 - z) E(β)/(zβ),  so  U_n' = e_{n+1}/(3z x²)  with  E = Σ e_n βⁿ.

U_3' disagrees on the fcc lattice only, the one with triangles. The error is in the term of
Eq. (2.9) with the number p1 of triangles on a bond (4 on fcc). Its factor
(2/25)(744x² + 208x - 83/3) should be 48x² + 16x - 2.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

coordination = {"sc": 6, "bcc": 8, "fcc": 12}
x = 1/4  # S(S + 1)/3

for row in reference:
    power = int(row["power"])
    if row["observable"] == "moment":
        calculated = result[row["model"]][power//2]  # powers 0, 2 and 4
    else:
        calculated = result[row["model"]][power+1] / (3*coordination[row["model"]]*x**2)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
