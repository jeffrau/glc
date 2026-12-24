import glc, json
import numpy as np

data = {}
for k in [0.0, 0.096, 0.144, 0.153, 0.159, 0.179, 0.207, 0.232, 0.255, 0.267, 0.279, 0.28, 0.308, 0.312, 0.33, 0.337, 0.352, 0.364, 0.365, 0.374, 0.377, 0.383, 0.387, 0.392, 0.395, 0.4, 0.402, 0.406, 0.408, 0.409, 0.411, 0.415, 0.416, 0.421, 0.422, 0.427, 0.429, 0.433, 0.436, 0.443, 0.45, 0.457, 0.464, 0.471, 0.478, 0.485, 0.491]:
    m = glc.model(glc.unit_cell([1]), field=[0,0,.4])
    s = m.add_spin(.5, [0])
    for a, j in [(1,-4), (2,4*k)]:
        m.add_exchange(s, s, [a], np.diag([j,0,0]).tolist())
    c = glc.nlce(m, order=15, expansion=glc.rectangles(), temperatures=[.2,.1,.05],
                 arithmetic="double", dense_solver="auto", limits={"nlce_plan_sectors":True})
    data[str(k)] = c.run(threads=1).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
