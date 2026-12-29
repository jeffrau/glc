"""Compare with Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Fig. 1(b), left inset.

Heat capacity per site with k_B = 1, summed through clusters of eight or nine sites, for the U in the column
"model". Eq. (7) corrects for the change of μ with T at constant density. At one particle per site
the correction is zero, because H at μ = U/2 is symmetric between particles and holes.

The fixed Euler average on the last six increments begins at S₂ for
order eight and S₃ for order nine. We also compare the eight-site result
with a five-term tail. The adaptive van Wijngaarden rule starts from S₃
in both cases. The two alternatives carry no direct credit.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def van_wijngaarden(terms):
    """Sum the terms, averaging once more with each new term unless that average is larger."""
    averages, total = [terms[0]], terms[0]/2
    for term in terms[1:]:
        new = [term]
        for a in averages:
            new.append((new[-1] + a)/2)
        if abs(new[-1]) <= abs(new[-2]):
            total += new[-1]/2
            averages = new
        else:
            total += new[-1]
            averages = new[:-1]
    return total

allowance = {(r["model"], r["power"], r["x"]): float(r["tolerance"])
             for r in reference if r["tolerance"]}
counts = {}
for row in reference:
    order = int(row["power"])
    model = row["model"]
    run = result[f"nine_{model}" if order == 9 else model]
    at = run["T"].index(float(row["x"]))
    terms = [values[at] for values in run["Cv"]]
    if row["observable"] == "adaptive":
        calculated = sum(terms[:3]) + van_wijngaarden(terms[3:])
    else:
        # Index 0 is the single site. Preserve the prefix before the Euler tail.
        length = 6 if row["observable"] == "tail6" else 5
        calculated = glc.euler(increments=terms, start=order-length)
    residual = calculated - float(row["source"])
    width = allowance[row["model"], row["power"], row["x"]]
    inside = abs(residual) <= width
    row.update(actual=calculated, residual=residual, status="ungraded", allowance=width)
    if row["tolerance"]:
        row["status"] = "match" if inside else "mismatch"
    counts.setdefault((order, row["observable"]), []).append(inside)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
for (order, rule), decisions in sorted(counts.items()):
    print(order, "sites,", rule, sum(decisions), "of", len(decisions), "inside")
