"""Algebra, full quantum ordering and all physical-spin input paths."""
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
from itertools import product
from math import factorial, sqrt
from random import Random

import pytest

import glc


x, y, z = glc.spin_components()
half = Fraction(1, 2)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_components_and_exact_multinomial(n):
    axes = glc.spin_components(n)
    assert len(axes) == n
    vector = [Fraction(i-2, i+1) for i in range(n)]
    for i, a in enumerate(axes):
        assert a.dimension == n
        assert a.terms == {tuple(int(i == j) for j in range(n)): 1}
        assert a(vector) == vector[i]
    for degree in range(5):
        p = sum(axes)**degree
        expected = defaultdict(int)
        for word in product(range(n), repeat=degree):
            expected[tuple(word.count(j) for j in range(n))] += 1
        assert p.terms == expected
        assert p.evaluate(vector) == sum(vector)**degree


def test_exact_scalars_and_immutable_coefficients():
    p = Decimal("0.25") * x - y / 3 + Fraction(1, 7) * z + 4
    assert p.terms == {(1, 0, 0): Fraction(1, 4), (0, 1, 0): Fraction(-1, 3),
                       (0, 0, 1): Fraction(1, 7), (0, 0, 0): 4}
    assert p([2, 3, 4]) == Fraction(57, 14)
    assert (x / Decimal("0.01")).terms == (100 * x).terms
    assert ((x / half) / 2) == x
    assert (x * 0.125)([2, 3, 4]) == 0.25
    assert (1 - p).terms == (-p + 1).terms
    assert (x + 3 - 1) == (2 + x)
    assert +p == deepcopy(p)
    saved = p.terms
    saved.clear()
    assert len(p.terms) == 4
    with pytest.raises(AttributeError):
        p.dimension = 4


def test_zero_constants_and_cancellation():
    zero = 0 * x
    assert zero.terms == {}
    assert zero == x - x == (x+y)*(x-y) - x*x + y*y == y*0
    assert zero**0 == z**0 == x**0
    assert zero**1 == zero**17 == zero
    assert (x + 2 - x).terms == {(0, 0, 0): 2}
    assert ((x-y)**5).terms == {
        (5-i, i, 0): (-1)**i * factorial(5)//(factorial(i)*factorial(5-i)) for i in range(6)}
    assert (3 - x + x)([9, 9, 9]) == 3
    assert (x/3 + x/3 + x/3 - x).terms == {}
    assert zero([1, 2, 3]) == 0
    assert zero.matrix(spin=1) == [[0]*3]*3


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_seeded_polynomial_identities(n):
    rng = Random(8294+n)
    axes = glc.spin_components(n)

    def make():
        return sum(Fraction(rng.randint(-4, 4), rng.randint(1, 4)) *
                   rng.choice(axes)**rng.randrange(3) for _ in range(5))

    for _ in range(25):
        a, b, c = make(), make(), make()
        v = [Fraction(rng.randint(-3, 3), rng.randint(1, 4)) for _ in axes]
        assert (a+b)+c == a+(b+c)
        assert a*b == b*a
        assert (a*b)*c == a*(b*c)
        assert (a+b)*c == a*c + b*c
        assert (a+b)**2 == a**2 + 2*a*b + b**2
        assert ((a+b)*c)(v) == (a(v)+b(v))*c(v)
        assert (2-a/3)(v) == 2-Fraction(a(v), 3)


@pytest.mark.parametrize("bad", [True, False, -2, 0, 1.5, "3", None, 3.0])
def test_bad_dimensions(bad):
    with pytest.raises(ValueError, match="positive integer"):
        glc.spin_components(bad)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_algebra_does_not_guess_axes(n):
    u = glc.spin_components(n)[0]
    for op in (lambda: u+x, lambda: x-u, lambda: x*u):
        with pytest.raises(ValueError, match="same dimension"):
            op()
    with pytest.raises(ValueError, match="three components"):
        u.matrix(spin=1)
    with pytest.raises(ValueError, match="three components"):
        m = glc.model()
        m.add_spin(1, onsite=u**2)
        glc.high_temperature(m, order=2).request()


@pytest.mark.parametrize("bad", [None, True, "2", [1], 1j, 1+0j, {}, float("nan"),
                                 float("inf"), -float("inf"), Decimal("NaN"), Decimal("Infinity")])
def test_invalid_coefficients_and_coordinates(bad):
    for op in (lambda: x+bad, lambda: x*bad, lambda: bad*x, lambda: x-bad,
               lambda: x/bad, lambda: y([bad, 0, 1])):
        with pytest.raises((TypeError, ValueError)):
            op()


@pytest.mark.parametrize("power", [True, False, -1, 2.0, 1.5, half, "3", None, x])
def test_invalid_powers(power):
    with pytest.raises(ValueError, match="nonnegative integer"):
        x**power


def test_bad_operations():
    for op in (lambda: x/y, lambda: 1/x, lambda: x@y, lambda: x.matrix(1)):
        with pytest.raises(TypeError):
            op()
    for divisor in (0, 0., Fraction(0), Decimal(0)):
        with pytest.raises(ZeroDivisionError):
            (x-x)/divisor
    for vector in ([], [1, 2], [1, 2, 3, 4]):
        with pytest.raises(ValueError, match="3 spin components"):
            x(vector)
    with pytest.raises(ValueError, match="finite"):
        (1e308*x) * 1e10


@pytest.mark.parametrize("spin", [0, True, 0.1, -0.5, 1.49999999, Fraction(1, 3),
                                  50.5, 10**10, float("nan")])
def test_invalid_matrix_spin(spin):
    with pytest.raises(ValueError, match="spin"):
        (x+y).matrix(spin=spin)


# Independent dense products in the normalized |S,m> basis. Exhaust every
# ordered word, including all distinct permutations of repeated components.
def multiply(a, b):
    columns = list(zip(*b))
    return [[sum(u*v for u, v in zip(row, col)) for col in columns] for row in a]


def conventional_spin(spin):
    dim = int(2*spin+1)
    sx, sy, sz = ([[0]*dim for _ in range(dim)] for _ in range(3))
    for i in range(dim):
        m = float(spin)-i
        sz[i][i] = m
        if i:
            v = sqrt(float(spin)*(float(spin)+1)-m*(m+1))/2
            sx[i-1][i] = sx[i][i-1] = v
            sy[i-1][i], sy[i][i-1] = -1j*v, 1j*v
    return sx, sy, sz


def identity(dim, c=1):
    return [[c if i == j else 0 for j in range(dim)] for i in range(dim)]


def check_matrix(got, expected):
    assert len(got) == len(expected)
    for i, row in enumerate(got):
        assert row == pytest.approx(expected[i], rel=3e-13, abs=3e-13)
        for j, value in enumerate(row):
            assert value == got[j][i].conjugate()


@pytest.mark.parametrize("spin", [half, 1, 1.5, 2, Fraction(5, 2)])
def test_every_ordered_word_through_degree_six(spin):
    axes = conventional_spin(spin)
    dim = len(axes[0])
    words = {(): identity(dim)}
    for degree in range(7):
        if degree:
            words = {word+(k,): multiply(matrix, axis)
                     for word, matrix in words.items() for k, axis in enumerate(axes)}
        groups = defaultdict(list)
        for word, matrix in words.items():
            groups[tuple(word.count(i) for i in range(3))].append(matrix)
        for (a, b, c), group in groups.items():
            expected = [[sum(m[i][j] for m in group)/len(group)
                         for j in range(dim)] for i in range(dim)]
            check_matrix((x**a*y**b*z**c).matrix(spin=spin), expected)


def test_symmetrize_once_after_polynomial_multiplication():
    # Sx^2 Sy, Sx Sy Sx and Sy Sx^2 have signs +, -, + at spin half.
    assert (x*y*x).matrix(spin=half) == (y/12).matrix(spin=half)
    assert ((x*y)*x).matrix(spin=half) == (x*(y*x)).matrix(spin=half)
    assert (x*y).matrix(spin=half) == identity(2, 0)
    assert (x**2*y**2).matrix(spin=half) == identity(2, 1/48)
    assert (x*x*y*y*z*z).matrix(spin=half) == identity(2, 1/960)
    assert (x*y*z).matrix(spin=half) == identity(2, 0)
    assert (x*y).terms != {}
    assert (x*y)([1, 2, 0]) == 2


@pytest.mark.parametrize("spin", [half, 1, Decimal("1.5"), 3, 7.5, 50])
def test_casimir_and_high_degree(spin):
    s = float(spin)
    dim = int(2*s+1)
    total = x*x + y*y + z*z
    assert total.matrix(spin=spin) == identity(dim, s*(s+1))
    assert (total-s*(s+1)).matrix(spin=spin) == identity(dim, 0)
    check_matrix((z**12).matrix(spin=spin),
                 [[(s-i)**12 if i == j else 0 for j in range(dim)] for i in range(dim)])
    assert (z**0).matrix(spin=spin) == identity(dim)


def test_no_python_recursion_limit_for_uniaxial_terms():
    assert (z**1200).matrix(spin=1) == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize("power", range(9))
def test_rotated_axis_power_is_matrix_power(power):
    # A single linear combination raised to k involves all orderings.
    sx, sy, sz = conventional_spin(2)
    axis = [[(3*a-4*b+2*c)/5 for a, b, c in zip(*rows)] for rows in zip(sx, sy, sz)]
    p = (3*x-4*y+2*z)/5
    expected = identity(5)
    for _ in range(power):
        expected = multiply(expected, axis)
    check_matrix((p**power).matrix(spin=2), expected)
    assert (p**power)([1, 2, 3]) == Fraction(1, 5)**power


def test_model_retains_formal_axes_and_copies_matrix_inputs():
    m = glc.model()
    a = m.add_spin(half)
    b = m.add_spin(half, onsite=x**2)
    assert m.get_onsite(a) is None
    m.set_onsite(a, z**2)
    calc = glc.high_temperature(m, order=3)
    old = calc.request()["model"]["sites"]
    assert old[0]["onsite"] == old[1]["onsite"] == identity(2, .25)
    assert m.get_onsite(a) != m.get_onsite(b)
    assert m.get_onsite(a)([0, 0, 1]) == 1
    assert m.get_onsite(b)([0, 0, 1]) == 0
    tiled, image = glc.supercell(m, [3])
    for i in range(3):
        assert tiled.get_onsite(image(a, [i])) == z**2
        assert tiled.get_onsite(image(b, [i])) == x**2
    explicit = [[1, 2j], [-2j, 3]]
    m.set_onsite(a, explicit)
    explicit[0][0] = 0
    m.get_onsite(a)[0][0] = 2
    assert m.get_onsite(a) == [[1, 2j], [-2j, 3]]
    assert calc.request()["model"]["sites"] == old
    assert glc.high_temperature(m, order=3).request()["model"]["sites"][0]["onsite"] == [
        [1, [0., 2.]], [[-0., -2.], 3]]


def test_mixed_spin_site_templates_resolve_at_each_site():
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([.5])
    p = (x+y+z)**2
    m = glc.model(cell, sites={a: glc.spin_site(half, onsite=p),
                               b: glc.spin_site(1, onsite=p)})
    calc = glc.high_temperature(m, order=2)
    calc.add_observable("p", glc.onsite({b: p, a: p}))
    cfg = glc.native_input(calc.request())
    data = [s["onsite"] for s in cfg["model"]["sites"]]
    assert data == cfg["observable"]["matrices"]
    assert data[0] == identity(2, .75)
    assert len(data[1]) == 3
    assert m.get_onsite(a) == m.get_onsite(b) == p
    r = calc.run(threads=1)
    assert r.energy.coefficients == pytest.approx([1.375, -1])
    assert r.expectation("p").coefficients == pytest.approx(r.energy.coefficients)


@pytest.mark.parametrize("mode", ["high_temperature", "high_field", "ising", "local_product"])
def test_polynomial_and_matrix_requests_and_series_agree(mode):
    def build(symbolic):
        def convert(p, s):
            return p if symbolic else p.matrix(spin=s)

        m = glc.model(field=[0, 0, 3])
        a = m.add_spin(1, onsite=convert(z**2/3 + x*y/5 + (x*y*z)**2/7, 1))
        b = m.add_spin(half)
        m.set_onsite(b, convert(-z/2, half))
        inside = m.add_exchange(a, b, [0], .1)
        m.add_exchange(b, a, [1], .03)
        options = {}
        if mode == "local_product":
            options.update(blocks=[[b, a]], strong=[inside])
        if mode == "ising":
            options.update(axes=[[0, 0, 1]]*2)
        c = getattr(glc, mode)(m, order=3, **options)
        c.add_observable("q", glc.onsite([convert(z**2, 1), convert(z, half)]))
        return c

    calc, explicit = build(True), build(False)
    assert glc.native_input(calc.request()) == glc.native_input(explicit.request())
    r, control = calc.run(threads=1), explicit.run(threads=1)
    assert r.energy.coefficients == control.energy.coefficients
    assert r.expectation("q").coefficients == control.expectation("q").coefficients


def test_placed_block_and_direct_builder():
    template = glc.block()
    a = template.add_spin(1, onsite=-z + x*y)
    b = template.add_spin(half, onsite=x*x)
    template.add_exchange(a, b, 1)
    m = glc.model()
    placed = m.add_site(template)
    assert m.get_onsite(placed[a]) == -z + x*y
    assert m.get_onsite(placed[b]) == x*x
    cfg = glc.local_product(m, order=1).request()
    direct = glc.Model()
    direct.add_site(template)
    other = direct.request(order=1)
    for config in (cfg, other):
        atoms = glc.native_input(config)["model"]["sites"][0]["spins"]
        assert atoms[0]["onsite"] == [[-1, 0, [0, -.5]], [0, 0, 0], [[0, .5], 0, 1]]
        assert atoms[1]["onsite"] == identity(2, .25)
    direct.add_spin(1, onsite=z**2)
    assert direct.to_dict()["sites"][1]["onsite"] == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize("spec", [dict(spin=1), dict(twice_spin=2)])
def test_direct_input_and_symmetry(spec):
    p = z**2 + x*y
    cfg = dict(model=dict(dimension=1, sites=[dict(spec, onsite=p)]),
               expansion=dict(kind="high_temperature", order=3))
    native = glc.native_input(cfg)
    assert native["model"]["sites"] == [
        dict(twice_spin=2, onsite=[[1, 0, [0, -.5]], [0, 0, 0], [[0, .5], 0, 1]])]
    assert glc.run(cfg, threads=1)["series"] == glc.run(native, threads=1)["series"]
    if glc.has_spglib:
        assert glc.symmetry(cfg) == glc.symmetry(native)
    assert cfg["model"]["sites"][0]["onsite"] == p


def test_matrix_spaces_require_an_explicit_representation():
    m = glc.model()
    site = m.add_local([[0, 0], [0, 1]], {"o": [[1, 0], [0, -1]]})
    with pytest.raises(ValueError, match="physical spin"):
        m.get_onsite(site)
    with pytest.raises(ValueError, match="physical site"):
        glc.local_product(m, order=1).add_observable("q", glc.onsite([z*z]))
    with pytest.raises(ValueError, match="explicit spin"):
        glc.native_input(dict(model=dict(sites=[dict(onsite=z)])))


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
@pytest.mark.parametrize("mode", ["high_temperature", "ising"])
def test_rational_spin_half_keeps_exact_coefficients(mode):
    m = glc.model()
    m.add_spin(half, onsite=(x*x+y*y+z*z)/9 - z)
    options = dict(axes=[[0, 0, 1]]) if mode == "ising" else {}
    calc = getattr(glc, mode)(m, order=3, arithmetic="rational", **options)
    assert glc.native_input(calc.request())["model"]["sites"][0]["onsite"] == [
        ["-5/12", 0], [0, "7/12"]]
    expected = ((Fraction(1, 12), Fraction(-1, 4), 0) if mode == "high_temperature"
                else (Fraction(-5, 12), 0, 0, 0))
    assert calc.run(threads=1).energy.coefficients == expected


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
def test_rational_mixed_terms_and_float_rejection():
    m = glc.model()
    a = m.add_spin(half, onsite=12*z*z*x + z/3)
    calc = glc.high_temperature(m, order=3, arithmetic="rational")
    assert calc.run(threads=1).energy.coefficients == (0, Fraction(-5, 18), 0)
    m.set_onsite(a, 0.5*z)
    with pytest.raises(ValueError, match="binary float"):
        glc.high_temperature(m, order=2, arithmetic="rational").run(threads=1)


@pytest.mark.parametrize("spin", [half, 1, 1.5, 2, 3, 5])
def test_traceless_quadrupole_against_native_irreducible_tensors(spin):
    # The traceless operator is pure rank two, q=0. At S=1/2 it vanishes.
    q = z**2 - (x**2 + y**2 + z**2)/3
    h = q.matrix(spin=spin)
    decomposition = glc.spin_multipoles(h)
    norm = sqrt(sum(abs(v)**2 for row in h for v in row))
    for k, row in enumerate(decomposition):
        for i, value in enumerate(row):
            target = norm if k == i == 2 else 0
            assert abs(value) == pytest.approx(target, abs=1e-13)
    if spin == half:
        assert norm == 0
    else:
        assert norm > 0
        normalized = [[entry / norm for entry in row] for row in h]
        check_matrix(normalized, glc.spin_tensor(spin=spin, rank=2, q=0))


@pytest.mark.parametrize("q, sign", [(0, 1), (.5, -1), (1, 1)])
def test_grouped_complex_probe_across_a_cell_boundary(q, sign):
    m = glc.model()
    a = m.add_spin(1, onsite=z*z)
    b = m.add_spin(1, onsite=-z*z)
    link = m.add_exchange(a, b, [1], 1)
    calc = glc.local_product(m, order=2, blocks=[[a, b.at([1])]], strong=[link])
    calc.add_static_response(glc.onsite({b: x*y, a: z*z}), wavevector=[q])
    first, second = calc.request()["static_response"]["A"]["components"]
    assert first["matrix"] == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]
    assert second["constituent"] == 1
    assert second["matrix"] == [[0, 0, [0, -sign/2]], [0, 0, 0], [[0, sign/2], 0, 0]]


def test_direct_dictionary_with_a_block_and_a_nested_polynomial():
    cfg = dict(model=dict(sites=[dict(kind="block", spins=[
        dict(spin=1, onsite=x*y), dict(spin=half, onsite=z)])]))
    first, second = glc.native_input(cfg)["model"]["sites"][0]["spins"]
    assert first["onsite"][0][2] == [0., -.5]
    assert second["onsite"] == [[.5, 0], [0, -.5]]
    assert cfg["model"]["sites"][0]["spins"][0]["onsite"] == x*y


@pytest.mark.parametrize("spin", [1, 2, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_integral_onsite_and_probe_reproduce_literal_input_json(spin, sign):
    dim = 2*spin+1
    literal = [[sign*(spin-i)**2 if i == j else 0 for j in range(dim)] for i in range(dim)]
    p = sign*z**2

    def saved_input(h):
        m = glc.model()
        a = m.add_spin(spin)
        m.set_onsite(a, h)
        c = glc.high_temperature(m, order=2)
        c.add_observable("q", glc.onsite({a: h}))
        return c.run(threads=1).to_dict()["input"]

    # Dict equality alone cannot distinguish JSON 1 from 1.0.
    assert json.dumps(p.matrix(spin=spin)) == json.dumps(literal)
    assert json.dumps(saved_input(p), sort_keys=True) == json.dumps(saved_input(literal), sort_keys=True)


def test_integrality_is_decided_in_the_orthonormal_basis():
    # In the integer ladder basis the first two upper entries are 2 and 3.
    # Restoring the basis gives 1 and sqrt(3/2).
    for sign in (-1, 1):
        h = (sign*x).matrix(spin=2)
        assert type(h[0][1]) is type(h[1][0]) is int
        assert h[0][1] == h[1][0] == sign
        assert type(h[1][2]) is float
        assert h[1][2] == pytest.approx(sign*sqrt(1.5))
    h = (z**2/3).matrix(spin=3)
    assert type(h[0][0]) is int and h[0][0] == 3
    assert type(h[1][1]) is float and h[1][1] == pytest.approx(4/3)
    assert type((Decimal("0.25")*z**2).matrix(spin=2)[0][0]) is int
    assert type((x*x+y*y+z*z).matrix(spin=3)[2][2]) is int


@pytest.mark.parametrize("p", [1.0*z**2, z**2/1.0, (1+Fraction(1, 10**30))*z**2])
def test_never_guess_integer_from_a_rounded_float(p):
    h = p.matrix(spin=1)
    assert h[0][0] == 1 and type(h[0][0]) is float
    m = glc.model()
    m.add_spin(1, onsite=p)
    c = glc.high_temperature(m, order=2)
    c.add_observable("q", glc.onsite([p]))
    data = c.run(threads=1).to_dict()["input"]
    assert type(data["model"]["sites"][0]["onsite"][0][0]) is float
    assert type(data["observable"]["matrices"][0][0][0]) is float


@pytest.mark.skipif(not glc.has_exact, reason="rational solver disabled")
def test_integral_spin_half_request_preserves_rational_float_guard():
    m = glc.model()
    a = m.add_spin(half, onsite=2*z)
    c = glc.high_temperature(m, order=2, arithmetic="rational")
    raw = glc.native_input(c.request())["model"]["sites"][0]["onsite"]
    assert json.dumps(raw) == "[[1, 0], [0, -1]]"
    assert c.run(threads=1).energy.coefficients == (0, -1)
    m.set_onsite(a, 2.0*z)
    with pytest.raises(ValueError, match="binary float"):
        glc.high_temperature(m, order=2, arithmetic="rational").run(threads=1)
