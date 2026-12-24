import glc, json

with open("temperatures.json") as f:
    temperatures = json.load(f)
m = glc.model()
a = m.add_spin(.5)
m.add_exchange(a, a, [1], [[-2,0,0],[0,-2,0],[0,0,1]])
c = glc.nlce(m, expansion=glc.rectangles(), order=18, temperatures=temperatures,
             arithmetic="double", limits={"max_local_workspace_bytes": 26*1024**3,
                                          "nlce_sector_streaming": True})
c.add_observable("z", glc.spin("z"))
c.run(threads=1).save("result.json")
