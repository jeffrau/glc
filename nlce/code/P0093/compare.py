"""One panel, two hypotheses. Errors are calculated minus paper in colour-bar units."""
import csv
import json
import numpy as np


def compare_maps(source, calculation):
    """Both grids are in plotted units. Mask before differencing. Never fit a scale."""
    spec = source["spec"]
    if spec != calculation["spec"]:
        raise ValueError("Map registration, units, channel or expansion orders differ")
    dx, dy = (np.abs(np.diff(spec[k]["edges"])) for k in ("x", "y"))
    area = np.outer(dy, dx)
    if spec["weighting"] == "uniform":
        if not np.allclose(area, area[0, 0], rtol=1e-10, atol=0):
            raise ValueError("Unequal sampling requires physical area weights")
        weights = np.ones_like(area)
    elif spec["weighting"] == "area":
        weights = area
    else:
        raise ValueError("Unknown sampling weights")
    if not np.isfinite(area.sum()) or not (area > 0).all():
        raise ValueError("Invalid map cell areas")
    paper, glc = (np.asarray(g["values"], float) for g in (source, calculation))
    usable, available = (np.asarray(g["mask"]) == "" for g in (source, calculation))
    if any(x.shape != area.shape for x in (paper, glc, usable, available)):
        raise ValueError("Expected one entry per cell in y, x order")
    for values, mask in ((paper, usable), (glc, available)):
        if not np.array_equal(np.isfinite(values), mask):
            raise ValueError("Masked values must be absent and usable values finite")
    valid = usable & available
    if not valid.any():
        raise ValueError("Empty map intersection")
    delta = glc[valid] - paper[valid]
    w = weights[valid]
    w = w / w.sum()
    error = np.abs(delta)
    order = np.argsort(error)
    # Inverse empirical CDF. An exact boundary belongs to the lower bin.
    cumulative = np.cumsum(weights[valid][order], dtype=np.longdouble)
    index = np.searchsorted(cumulative, cumulative[-1] * 95 / 100)
    stats = dict(mae=float(np.sum(w * error)), bias=float(np.sum(w * delta)),
                 p95=float(error[order[index]]), maximum=float(error.max()),
                 cells=valid.size, usable=int(usable.sum()), matched=int(valid.sum()),
                 usable_area=float(area[usable].sum() / area.sum()),
                 matched_area=float(area[valid].sum() / area[usable].sum()),
                 total_support=float(area[valid].sum() / area.sum()))
    if not all(np.isfinite(v) for v in stats.values()):
        raise ValueError("Nonfinite map statistics")
    difference = np.full(valid.shape, np.nan)
    difference[valid] = delta
    return stats, valid, difference


with open("map-fig4c.json") as f:
    paper = json.load(f)
with open("result.json") as f:
    data = json.load(f)
panel = data["maps"]["fig4c"]
spec = paper["spec"]
H, L = np.meshgrid(spec["x"]["centres"], spec["y"]["centres"])
area = np.outer(np.diff(spec["y"]["edges"]), np.diff(spec["x"]["edges"]))
width = np.asarray(paper["half_width"], float)
with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["H", "L", "T_K", "area", "paper", "half_width",
                  "physical", "physical_minus_paper", "quarter", "quarter_minus_paper"])
    for label, values in [("physical", data["physical"]), ("quarter", panel["values"])]:
        stats, valid, difference = compare_maps(paper, dict(panel, values=values))
        print(label, stats)
        for name, mask in [("0.8 K", H < 0), ("0.3 K", H > 0), ("both", valid)]:
            take = valid & mask
            error = np.abs(difference[take])
            print(name, "MAE", np.average(error, weights=area[take]),
                  "area fraction outside", np.average(error > width[take], weights=area[take]))
    for j, i in zip(*np.where(valid)):
        y = paper["values"][j][i]
        a, b = data["physical"][j][i], panel["values"][j][i]
        out.writerow([H[j,i], L[j,i], .8 if H[j,i] < 0 else .3, area[j,i], y,
                      width[j,i], a, a-y, b, b-y])
