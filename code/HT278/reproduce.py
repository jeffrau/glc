"""XXZ free energy in a longitudinal field, Eqs. (4.1), (4.4) and (6.5)."""
import json
import glc

data = []
for j in (1, 2):  # Check the exchange scale independently of the field.
    for z in (0, 0.5, -0.5, 0.75, -0.75):  # cos γ
        for h in (0, 1):
            model = glc.model(field=[0, 0, 2 * h])  # −h σᶻ
            model.add_spin(0.5)
            model.add_exchange(
                glc.neighbours(model.cell), [[-4 * j, 0, 0], [0, -4 * j, 0], [0, 0, int(4 * j * z)]]
            )
            # Four derivatives separate h² and h⁴ through β³ in f = −log Z/β.
            calc = glc.high_temperature(model, order=4, arithmetic="rational", field_order=4)
            calc.add_observable("M", glc.spin([0, 0, 2]))
            result = calc.run(threads=1)
            terms = [
                result.log_partition(),
                result.field_derivative("M", 2),
                result.field_derivative("M", 4),
            ]
            data.append([j, z, h, [t.coefficients_text for t in terms]])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
