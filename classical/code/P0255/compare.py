"""Compare with Guttmann and Enting, hep-lat/9312083 (1994), Tables 2 and 3 and Appendix 1.

With z = exp(-K) and v = (1-z)/(1+(q-1)z) the partition function per site is
    Λ = q⁻² [1 + (q-1)z]³ Φ(v),                                                      (1)
where a pair of equal neighbours has energy zero. Table 2 lists Φ for q = 3. Table 3 and
Appendix 1 list the logarithm of Φ for each q (they write it ln Λ).

GLC gives equal neighbours the energy -ΔE, which adds K for each of the three bonds per site,
ln Z = ln Λ + 3K. Then K = ln[1+(q-1)v] - ln(1-v) and 1 + (q-1)z = q/[1+(q-1)v] give
    ln Φ = ln Z - ln q + 3 ln(1-v).
For q = 2, v = tanh(K/2). An Ising pair has the energy -ΔE δ + ΔE/2, so that
    ln Φ = ln Z - ln 2 + (3/2) ln(1-v²).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def compose(a, x):
    """The power series a(x), where x is itself a power series with no constant term."""
    total = [0]*len(a)
    for c in reversed(a):
        total = [c] + [sum(x[j]*total[n-j] for j in range(1, n+1)) for n in range(1, len(a))]
    return total

series = {}

log_Z = [Fraction(c) for c in result["Ising"]]  # GLC leaves out the constant ln 2 here.
half_K = [Fraction(n % 2, max(n, 1)) for n in range(len(log_Z))]  # artanh v
log_Phi = compose(log_Z, half_K)
for n in range(2, len(log_Phi), 2):
    log_Phi[n] -= Fraction(3, n)
series["cubic2", "logphi"] = log_Phi

for q in (3, 4, 5):
    log_Z = [0] + result[str(q)][1:]  # without ln q
    K = [0] + [(1 - (1-q)**n)/n for n in range(1, len(log_Z))]
    log_Phi = compose(log_Z, K)
    for n in range(1, len(log_Phi)):
        log_Phi[n] -= 3/n
    # Φ = exp(ln Φ), from Φ' = (ln Φ)' Φ.
    Phi = [1]
    for n in range(1, len(log_Phi)):
        Phi.append(sum(j*log_Phi[j]*Phi[n-j] for j in range(1, n+1))/n)
    series[f"cubic{q}", "logphi"] = log_Phi
    series[f"cubic{q}", "phi"] = Phi

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
