#include "../src/symmetry_internal.hpp"
#include "../src/high_field_orbits.hpp"
#include <iostream>
#include <numbers>
using namespace glc;
void check(bool condition, const char *what) {
    if (!condition)
        throw std::runtime_error(what);
}
void check_bond_orbits() {
    Model m;
    m.dimension = 2;
    m.atoms.resize(1);
    m.field[2] = 2;
    Tensor j = Tensor::Zero();
    j(0, 0) = 1;
    m.bonds = {{0, 0, {1, 0, 0}, j}, {0, 0, {0, 1, 0}, j}};
    auto p = prepare_zero_temperature(m, {}, {});
    Limits l;
    l.use_symmetry = true;
    PermutationSymmetry id;
    id.rotation = id.inverse = {Cell{1, 0, 0}, Cell{0, 1, 0}, Cell{0, 0, 1}};
    id.basis_map = {0};
    id.basis_shift = {{}};
    id.term_map = {0, 1};
    id.term_shift = {{}, {}};
    auto swap = id;
    swap.rotation = swap.inverse = {Cell{0, 1, 0}, Cell{1, 0, 0}, Cell{0, 0, 1}};
    swap.term_map = {1, 0};
    SymmetryInfo info;
    info.operations = {id, swap};
    auto plan = [&] { return glc::detail::HighFieldOrbits::plan(p, info, l, 0); };
    auto orbits = plan();
    check(bool(orbits), "closed exchange group");
    auto count = [&](Cluster c) { return orbits->images(p, c, [](auto) {}); };
    check(count({{0, {}}}) == 2, "two bond orientations");
    check(count({{0, {}}, {1, {}}}) == 1, "fixed corner counted once");
    // Within a tensor tolerance, two accepted bonds can still have different
    // exact spin-flip masks. Never transport the pruning decision in that case.
    p.terms[1].h(0, 0) = 1e-15L;
    check(!plan(), "exact mask support required");
    l.selection_rules = false;
    check(bool(plan()), "disabled selection needs no mask test");
    // A quarter turn and the identity alone cannot define an orbit.
    auto &turn = info.operations.back();
    turn.rotation = {Cell{0, -1, 0}, Cell{1, 0, 0}, Cell{0, 0, 1}};
    turn.inverse = {Cell{0, 1, 0}, Cell{-1, 0, 0}, Cell{0, 0, 1}};
    turn.term_shift[1] = {-1, 0, 0};
    check(!plan(), "incomplete permutation group");
}
int main() {
    check_bond_orbits();
    using namespace symmetry_detail;
    for (int t : {1, 2, 3, 4}) {
        Matrix time = spin_rotation(t, -Tensor::Identity(), true, 1e-13L);
        Matrix square = time * time.conjugate();
        check((square - (t % 2 ? -1.L : 1.L) * Matrix::Identity(t + 1, t + 1)).norm() < 1e-13L,
              "T squared");
        for (Real angle : {0.L, 1e-12L, .37L, std::numbers::pi_v<Real>}) {
            auto r = Eigen::AngleAxis<Real>(angle, Vec3(1, 2, 3).normalized()).toRotationMatrix();
            auto u = spin_rotation(t, r, false, 1e-13L);
            auto inv = spin_rotation(t, r.transpose(), false, 1e-13L);
            Matrix z = inv * u;
            check((z - z(0, 0) * Matrix::Identity(t + 1, t + 1)).norm() < 1e-13L,
                  "inverse rotation");
        }
    }
    // A reflection can fix every origin yet exchange both constituents.
    Block rung;
    rung.spins.resize(2);
    rung.spins[0].position[1] = -.25L;
    rung.spins[1].position[1] = .25L;
    rung.internal_bonds.push_back({0, 1, {}, Tensor::Identity()});
    OperatorModel m;
    m.sites.push_back(rung.compile());
    auto cm = compile_local(m);
    Model geom = cm.geometry();
    Prepared p;
    p.model = &geom;
    Input input(p);
    input.local = &cm;
    input.levels = {{1, 2, 3}};
    auto options = std::make_shared<SymmetryRequest>();
    options->mode = Mode::Explicit;
    SymmetryGenerator g;
    g.rotation = {Cell{1, 0, 0}, Cell{0, -1, 0}, Cell{0, 0, 1}};
    options->generators = {g};
    Limits l;
    l.symmetry = options;
    l.use_symmetry = true;
    auto c = make_action(input, geometry(input), g, l);
    verify_supports(c, input, l);
    check(c.action.constituents[0] == std::vector<int>{1, 0}, "constituents");
    check(std::abs(c.action.frame[0](0, 0) + 1.L) < 1e-14L, "singlet phase");
    check((c.action.sector[0] + Matrix::Identity(3, 3)).norm() < 1e-14L, "relative triplet action");
    auto info = verify(input, l, "test");
    check(info.operations.size() == 1 && info.internal_actions == 2, "no duplicate placement");
    std::cout << "spin, antiunitary and dimer representations passed\n";
}
