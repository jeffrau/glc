"""Exact-vacuum hopping against independent interaction-cluster calculations."""
import cmath
import math

import pytest

import glc


def exchange(j=.25, x=.125, y=-.0625, z=.375):
    return [[j, z, -y], [-z, j, x], [y, -x, j]]


def chain(spin=.5, field=(0, 0, 1), tensor=None):
    m = glc.model(field=field)
    a = m.add_spin(spin)
    m.add_exchange(a, a, [1], exchange() if tensor is None else tensor)
    return m


def run(m, order, algorithm="virtual", **kwargs):
    calc = glc.high_field(m, order=order, algorithm=algorithm, **kwargs)
    calc.add_excitations()
    return calc.run()


def compare(m, order, **kwargs):
    v = run(m, order, **kwargs)
    c = run(m, order, "clusters", **kwargs)
    assert v["algorithm"] == "virtual"
    assert v["virtual_hopping"]["max_hermiticity_residual"] < 1e-12
    for name in ("energy_per_cell", "energy_per_site"):
        energy = v["series"][name]["coefficients"]
        assert energy == pytest.approx(c["series"][name]["coefficients"], abs=2e-12, rel=2e-12)
        assert all(x == 0 for x in energy[2:])
    # Linked subtraction may retain zero records in either representation.
    zero = (0j,) * (order + 1)
    h, ref = v.hopping, c.hopping
    for key in h.keys() | ref.keys():
        assert h.get(key, zero) == pytest.approx(ref.get(key, zero), abs=2e-12, rel=2e-12), key
        i, j, cell = key
        adjoint = h.get((j, i, tuple(-x for x in cell)), zero)
        assert h.get(key, zero) == pytest.approx([x.conjugate() for x in adjoint], abs=2e-13)
    return v


@pytest.mark.parametrize("order", range(1, 9))
def test_even_odd_and_final_shell(order):
    # The transverse torque cancels between incoming and outgoing bonds.
    v = compare(chain(), order)
    assert len(v["virtual_hopping"]["cumulative_states"]) == 1 + order // 2
    assert v.hopping[0, 0, (1, 0, 0)][1] == pytest.approx(.125 - .1875j)


@pytest.mark.parametrize("spin, field", [
    (.5, (1, 2, 3)), (.5, (-2, 0, 0)), (1, (0, 1, 0)), (1.5, (0, 0, -2)),
])
def test_tilt_and_repeated_occupancy(spin, field):
    compare(chain(spin, field), 5)


@pytest.mark.parametrize("order", [4, 5, 6])
def test_inequivalent_gaps_and_mixed_spins(order):
    m = glc.model(field=[0, 0, 2])
    a, b = m.add_spin(.5), m.add_spin(1, [.5], g=1.25)
    # The transverse terms cancel only after adding both different links.
    m.add_exchange(a, b, [0], exchange())
    m.add_exchange(a, b, [-1], exchange(.5, -.125, .0625, -.25))
    v = compare(m, order)
    assert v["virtual_hopping"]["reference_gap_margin"] == pytest.approx(1.5)


def test_noncollinear_and_onsite_counterterm():
    m = glc.model()
    a = m.add_spin(.5, field=[.125, 0, 1], onsite=[[.25, 0], [0, .25]])
    b = m.add_spin(.5, [.5], field=[1, 0, 0])
    # Local z at b is global x. A single transverse exchange is balanced
    # by the physical field at a, with the reference field held fixed.
    m.add_exchange(a, b, [0], [[.25, .125, -.5], [0, .5, .125], [.375, 0, 0]])
    compare(m, 6, reference_fields=[[0, 0, 1], [1, 0, 0]])


def test_square_classes_and_weak_symmetry_breaking():
    m = glc.model()
    a = m.add_spin(.5, field=[0, 0, 1])
    b = m.add_spin(.5, [.25], field=[1, 1, 0])
    c = m.add_spin(.5, [.5], field=[1.25, 1.25, 0])
    # These tensors are longitudinal on the second spin.
    for site, x in ((b, .25), (c, -.25)):
        m.add_exchange(a, site, [0], [[x, x, 0], [0, 0, 0], [0, 0, 0]])
    compare(m, 4)
    m.set_field(a, [1e-25, 0, 1])
    with pytest.raises(ValueError, match="torque"):
        run(m, 4, reference_fields=[[0, 0, 1], [1, 1, 0], [1.25, 1.25, 0]])


def test_chiral_triangle_translations_and_gauge(tmp_path):
    cell = glc.unit_cell([1, 0], [0, 1])
    sites = [cell.add_site(x) for x in ([0, 0], [.5, 0], [0, .5])]
    m = glc.model(cell, spin=.5, field=[0, 0, 1])
    for i, j, shift in [(0, 1, [-1, 0]), (1, 2, [1, -1]), (2, 0, [0, 1])]:
        m.add_exchange(sites[i], sites[j], [0, 0], exchange())
        m.add_exchange(sites[i], sites[j], shift, exchange(.25, -.125, .0625))
    v = compare(m, 5)
    v.save(tmp_path / "virtual.json")
    saved = glc.Result.load(tmp_path / "virtual.json")
    assert saved.hopping == v.hopping
    old = run(m, 5, "clusters")
    q = [[.137, -.29], [-.31, .12]]
    for a, b in zip(saved.spectrum(q, at=.41), old.spectrum(q, at=.41)):
        assert a["energies"] == pytest.approx(b["energies"], abs=1e-12)


def test_long_displacement_no_fourier_alias_and_parallel_prefix():
    m = glc.model(glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]), field=[0, 0, 2])
    a = m.add_spin(.5, [0, 0, 0])
    m.add_exchange(a, a, [17, -9, 4], exchange())
    m.add_exchange(a, a, [0, 1, 0], exchange(.125, .25, 0, -.5))
    v = compare(m, 5)
    c = glc.high_field(m, order=9, algorithm="virtual")
    c.add_excitations()
    w = c.run(threads=2 if getattr(glc, "has_openmp", False) else 1)
    assert any(abs(d[0]) > 17 for _, _, d in v.hopping)
    for k, series in v.hopping.items():
        assert w.hopping[k][:6] == pytest.approx(series, abs=1e-15)


def test_analytic_magnon_and_default():
    m = chain(1, tensor=exchange(.25, 0, 0, .5))
    r = run(m, 22)
    assert r["virtual_hopping"]["configurations"] == 1
    assert all(not any(row[2:]) for row in r.hopping.values())
    q = .184
    phase = cmath.exp(2j * math.pi * q)
    assert r.spectrum([[q]], at=1)[0]["energies"] == pytest.approx(
        [1 - .5 + 2 * ((.25 - .5j) * phase).real])
    assert run(m, 2, None)["algorithm"] == "clusters"


@pytest.mark.skipif(not glc.has_quad, reason="requires quad")
def test_quad():
    compare(chain(), 6, arithmetic="quad")


@pytest.mark.parametrize("tensor, message", [
    ([[1, 0, 0], [0, 1, 0], [1e-25, 0, 0]], "torque"),
    ([[1, 1e-25, 0], [0, 1, 0], [0, 0, 0]], "pair creation"),
    ([[1, 0, 0], [0, -1, 0], [0, 0, 0]], "pair creation"),
])
def test_exact_vacuum_required(tensor, message):
    with pytest.raises(ValueError, match=message):
        run(chain(tensor=tensor), 3)


def test_global_resonance_and_unsupported_onsite():
    m = glc.model(field=[0, 0, 1])
    m.add_spin(.5)
    m.add_spin(.5, [.5], g=2)
    with pytest.raises(ValueError, match="resonance"):
        run(m, 1)
    x = glc.model(field=[0, 0, 2])
    x.add_spin(1, onsite=[[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="linear"):
        run(x, 3)


@pytest.mark.parametrize("name", ["max_states", "max_local_workspace_bytes",
                                  "max_support_workspace_bytes"])
def test_limits(name):
    with pytest.raises(ValueError, match=name):
        run(chain(), 7, limits={name: 1})


@pytest.mark.parametrize("opts", [{"symmetry": True}, {"limits": {"parity_bloch": False}},
                                   {"limits": {"projective_bloch": False}}])
def test_incompatible_options(opts):
    with pytest.raises(ValueError, match="virtual"):
        run(chain(), 4, **opts)


def test_no_silent_fallback():
    c = glc.high_field(chain(), order=3, algorithm="virtual")
    with pytest.raises(ValueError, match="virtual"):
        c.run()
    c.add_excitations()
    c.add_observable("z", glc.spin("z"))
    with pytest.raises(ValueError, match="virtual"):
        c.run()


def test_wave_limit_during_recursion_and_restart():
    # The budget accommodates the frames and fails inside the wave recursion.
    m = chain()
    with pytest.raises(ValueError, match="max_local_workspace_bytes"):
        run(m, 9, limits=dict(max_local_workspace_bytes=16384))
    compare(m, 3)


def test_exact_weak_hopping_survives():
    m = chain(tensor=exchange(1e-21, 0, 0, 0))
    result = run(m, 3)
    assert result.hopping[0, 0, (1, 0, 0)][1].real == 5e-22
