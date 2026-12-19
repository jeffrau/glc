"""Report source agreement separately from changes to reviewed values."""
import csv
from fractions import Fraction
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)),
            f"{label} requires finite coefficients through order {order}")
    return terms


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and abs(x-y) <= tol * (1 + abs(y)),
            f"{label} differs ({x} versus {y})")


def read_csv(filename):
    with open(filename, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(filename, rows):
    with open(filename, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row["model"], row["observable"], int(row["power"])


def check_coverage(values, references, archive, *, count, controls=None, archived_only=0,
                   precision_limits=None):
    archived = {key(row): row for row in archive}
    require(len(references) == len(archive) == len(archived) == len(values) == count,
            f"Expected {count} unique coefficients, received {len(values)}")
    require(set(values) == set(archived) == {key(row) for row in references},
            "Source or calculation keys changed")
    expected = {k for k, row in archived.items() if row["audit_numeric"]}
    supplied = set(controls or {})
    require(supplied <= expected and len(expected - supplied) == archived_only,
            "Numerical control coverage changed")
    limited = {k for k, row in archived.items() if row["status"] == "precision_limited"}
    require(set(precision_limits or {}) == limited, "Precision diagnostic coverage changed")


def write_comparison(filename, comparisons, archive, *, controls=None, roundoff=None,
                     precision_limits=None):
    """Report source agreement and flag any change from the archived calculation."""
    controls = controls or {}
    roundoff = roundoff or {}
    precision_limits = precision_limits or {}
    archived = {key(row): row for row in archive}
    rows = []
    changes = 0
    for row in comparisons:
        k = key(row)
        baseline = archived[k]
        actual = row["actual"]
        source = float(Fraction(row["source"]))
        tolerance = float(row["tolerance"])
        require(all(map(math.isfinite, (actual, source, tolerance))) and tolerance >= 0,
                f"Invalid value for {k}")
        require(source == float(baseline["reference"]) and tolerance == float(baseline["tolerance"]),
                f"Reference or tolerance changed for {k}")

        # A known disagreement must reproduce the archived value to roundoff.
        previous = float(baseline["actual"])
        change = actual - previous
        disputed = baseline["status"] == "disputed"
        radius = roundoff.get(k, 0)
        require(math.isfinite(radius) and radius >= 0, "Invalid interpolation error")
        allowed = 2e-13 * (1 + abs(previous)) if disputed else tolerance
        stable = abs(change) <= radius + allowed
        if baseline["audit_numeric"] and k not in controls:
            # A saved independent control is a regression check only.
            control = float(baseline["audit_numeric"])
            stable &= abs(actual - control) <= abs(previous - control) + radius + 2e-12 * (1 + abs(previous))
        if k in controls:
            control = float(baseline["audit_numeric"])
            bound = 2e-13 * (1 + abs(control))
            stable &= (math.isfinite(controls[k]) and abs(control - controls[k]) <= bound
                       and max(abs(actual - controls[k]), abs(actual - control)) <= bound)

        status = row["status"]
        if status == "mismatch" and disputed and stable:
            status = "disputed"
        if status == "mismatch" and k in precision_limits:
            stable = abs(row["residual"]) <= precision_limits[k]
            if stable:
                status = "precision_limited"

        if status != baseline["status"] or not stable:
            changes += 1
        if status != "match" or not stable:
            print(f"{k} {status}  calculated {actual:.13g}  source {row['source']}  "
                  f"residual {row['residual']:+.5g}  tolerance {tolerance:.3g}  previous {previous:.13g}")
        rows.append(dict(row, status=status, audit_numeric=controls.get(k, ""), previous=previous, change=change))

    write_csv(filename, rows)
    matches = sum(row["status"] == "match" for row in rows)
    print(f"Source agreement {matches}/{len(rows)}. {changes} changes from the archived check.")
    if changes:
        raise SystemExit(f"Review ./{filename}")
