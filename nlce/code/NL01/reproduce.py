import glc, json

with open("temperatures.json") as f:
    grid = json.load(f)
data = {}
cell = glc.unit_cell([1, 0], [.5, .75**.5], coordinates="fractional")
for p in ([0, 0], [.5, 0], [0, .5]):
    cell.add_site(p)
bonds = glc.neighbours(cell)
triangles = glc.simplices(3, bonds=bonds)

for key, spec in grid.items():
    h, z = spec.get("field", 0), spec.get("z", 0)
    j = spec.get("exchange", 0)
    # Rotate a purely transverse field onto z, keeping the exchange perpendicular.
    rotate = h and not z
    m = glc.model(cell, spin=.5, field=[0,0,-h] if rotate else [-h,0,-z])
    m.add_exchange(bonds, [[1,0,0],[0,0,0],[0,0,0]] if rotate else [[j,0,0],[0,j,0],[0,0,1]])
    # Use double precision and symmetry sectors for the XXZ temperature grids.
    options = {}
    if "exchange" in spec:
        options = dict(arithmetic="double", limits={"nlce_plan_sectors": True, "nlce_sector_streaming": True})
    calc = glc.nlce(m, expansion=triangles, order=spec["order"], temperatures=spec["T"], **options)
    if j == 1:
        calc.add_observable("z", glc.spin("z"))
    data[key] = calc.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
