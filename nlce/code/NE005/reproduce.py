import glc, json

results = {}
for name, order, site in [('a', 12, True), ('b', 15, False), ('c', 12, True), ('d', 14, False)]:
    entropy = name in 'ab'
    T = [0.1, 0.31, 0.47, 0.62] if entropy else [0.1, 0.62, 0.72, 1.09]
    m = glc.model()
    a = m.add_spin(0.5)
    for r, g in [(1, 1), (2, 0.5 if entropy else 1)]:
        m.add_exchange(a, a, [r], [[-2*g,0,0],[0,-2*g,0],[0,0,g]])
    # Diagonalize symmetry blocks one at a time.
    c = glc.nlce(m, expansion=glc.sites() if site else glc.rectangles(),
                 temperatures=T, order=order, arithmetic='double',
                 limits={'nlce_sector_streaming':True,'max_local_workspace_bytes':3000000000})
    if not entropy:
        c.add_static_structure_factor({'X':glc.spin('x')}, momenta=[[0]])
    r = c.run(threads=1)
    s = r.entropy() if entropy else r.variance('X', momentum=[0])
    results[name] = [[(1 if entropy else 2)*float(x.real) for x in ys] for ys in s.increments]

with open('result.json','w') as f:
    json.dump(results, f, allow_nan=False)
