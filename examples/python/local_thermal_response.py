"""Uniform and rung-staggered responses on a frustrated spin-half ladder."""
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0, -.25]), cell.add_site([0, .25])
m = glc.model(cell, spin=.5, name="Strong rungs")
m.add_exchange(a, b, [0], 1)
for i, j, coupling in [(a, a, 1), (b, b, 1), (a, b, .4), (b, a, .4)]:
    m.add_exchange(i, j, [1], coupling)

calc = glc.high_temperature(m, order=4, backend="local")
calc.add_observable({
    **glc.cartesian_moments(),
    **glc.cartesian_moments(prefix="L", weights=[1, -1]),
})
result = calc.run()
print("log Z order", result.log_partition(per="cell").order)
for pair in [("Mz", "Mz"), ("Lz", "Lz"), ("Mz", "Lz")]:
    series = result.susceptibility(*pair, per="site")
    print(*pair, "susceptibility per spin through order", series.order, series.coefficients)
