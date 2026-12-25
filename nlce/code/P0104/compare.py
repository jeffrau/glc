"""Compare with Jiang et al., arXiv:2602.05912, Table S4(a), third-order NLCE.

The table lists the mean squared error of the expectation values, Eq. (D1), against the
number of sites x. The chains drawn here are not the ones in the paper, so the difference is
measured in standard errors of the mean over 128 chains. No reading is graded: the paper
does not give its own statistical error.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    errors = result[row["model"]][row["x"]]
    calculated = np.mean(errors)
    standard_error = np.std(errors, ddof=1)/np.sqrt(len(errors))
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual, simulation_se=standard_error,
               status="ungraded")
    print(f"{row['model']:12} n = {row['x']}  paper {float(row['source']):.2e}  "
          f"here {calculated:.2e} ± {standard_error:.1e}  "
          f"{residual/standard_error:+.2f} standard errors")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
