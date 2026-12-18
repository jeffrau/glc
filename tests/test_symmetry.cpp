#include "../src/symmetry_internal.hpp"
#include <iostream>
#include <numbers>
using namespace glc;
void check(bool condition, const char *what) {
    if (!condition)
        throw std::runtime_error(what);
}
int main() {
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
