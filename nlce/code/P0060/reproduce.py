import glc, json

cell = glc.unit_cell([1, 1], [1, -1], coordinates="fractional")
m = glc.model(cell)
a, b = [m.add_spin(.5, x) for x in ([0, 0], [.5, .5])]
for shift in ([0, 0], [-1, -1], [0, -1], [-1, 0]):
    m.add_exchange(a, b, shift, 1)
squares = glc.units([[a, b, a.at([1, 0]), b.at([0, -1])]])
c = glc.nlce(m, expansion=squares, order=5, temperatures=[500/i for i in range(1, 1001)],
             arithmetic="double", dense_solver="auto", limits={"nlce_plan_sectors": True, "nlce_sector_streaming": True})
r = c.run(threads=2)
print(r.plan.orders[-1])
data = dict(energy=r.energy.at_order(5), entropy=r.entropy().at_order(5),
            heat=r.heat_capacity().at_order(5), temperatures=r.temperatures)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
