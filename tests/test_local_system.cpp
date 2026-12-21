#include "glc/local_system.hpp"
#include <cmath>
#include <iostream>
#include <limits>
using namespace glc;
void check(bool condition, const char *what) {
    if (!condition)
        throw std::runtime_error(what);
}
template <class F> void rejects(F fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
// These checks use exact zeros. A tiny nonzero changes the set of reachable states.
void check_column_sums() {
    FactoredOperator op;
    op.sites = {{{}, 0}, {{1}, 0}};
    auto add = [&](Complex c, Complex a, Complex b) {
        op.factors.push_back({c, Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, b)});
    };
    auto entry = [&]() {
        auto col = op.column(0);
        return col.empty() ? Complex{} : col.front().second;
    };
    constexpr Real small = 0x1p-200L;
    add(1, {1, 1}, {2, 1});
    add({0, small}, 1, 1);
    add(-1, {1, 1}, {2, 1});
    check(entry() == Complex(0, small), "weak imaginary transition lost");
    op.factors.clear();

    // Even an exact sum of individually rounded products would give zero.
    const Real u = std::numeric_limits<Real>::epsilon();
    add(1, 1 + u, 1 - u);
    add(-1, 1, 1);
    check(entry() == Complex(-u * u), "low bits of a product lost");
    op.factors.clear();
    add(1, 1 + u, 1 - u);
    add(-1, 1, 1);
    add(u, u, 1);
    check(op.column(0).empty(), "spurious edge after cancellation of exact products");

    op.factors.clear();
    add(1, {1, 1 + u}, {1, 1 - u});
    check(entry() == Complex(u * u, 2), "cancellation inside a complex product");
    op.factors.clear();
    const Real large = std::ldexp(1.L, std::numeric_limits<Real>::max_exponent - 2);
    add(large, 8, .125L);
    add(-large, 1, 1);
    add(small, 1, 1);
    check(entry() == small, "overflow and widely separated exponents");

    op.factors.clear();
    add(1, 1, 1);
    add(1, u, .5L);
    check(entry() == 1.L, "halfway rounding down to even");
    add(1, u, 1);
    check(entry() == 1 + 2 * u, "halfway rounding up to even");
    op.factors.clear();
    add(large, 8, 1);
    rejects([&] { op.column(0); });
    if (std::numeric_limits<Real>::denorm_min() > 0) {
        op.factors.clear();
        const auto tiny = std::numeric_limits<Real>::denorm_min();
        add(1, tiny, .5L);
        rejects([&] { op.column(0); });
        add(1, tiny, .5L);
        check(entry() == tiny, "representable sum of underflowing products");
    }

    op.sites.resize(1);
    op.factors.clear();
    for (Real v : {1.L, small, -1.L})
        op.factors.push_back({1, Matrix::Constant(1, 1, v), {}});
    check(entry() == small && op.dense(1024)(0, 0) == small, "one-site cancellation");
}
// Compare every certified operator with the unfiltered physical rotation.
// Matrix elements in degenerate spaces depend on the choice of basis.
CompiledModel checked_frame(const LocalSystem &s) {
    OperatorModel m;
    m.sites = {s};
    auto c = compile_local(m);
    auto raw = compile_local(m, {}, false, false);
    const auto &f = c.frames[0];
    const auto &u = f.rotation;
    check((f.energies - raw.frames[0].energies).norm() < 2e-14L, "changed reference spectrum");
    check((u.adjoint() * u - Matrix::Identity(u.rows(), u.cols())).norm() < 2e-14L,
          "frame orthogonality");
    check((s.h0 * u - u * f.energies.asDiagonal()).norm() < 2e-14L, "frame eigenvectors");
    for (const auto &[name, q] : s.operators) {
        Matrix a = c.rotate(0, q);
        check((a - u.adjoint() * q * u).norm() < 2e-14L, "incorrect vector projection");
        check((c.rotate(0, -q) + a).norm() < 2e-14L, "negative component");
    }
    if (!f.twice_m.empty()) {
        Matrix projection = Matrix::Zero(s.dimension(), s.dimension());
        for (int a = 0; a < int(s.spins.size()); ++a)
            for (int k = 0; k < 3; ++k)
                projection += f.quantization_axis[k] * s.operators.at(LocalSystem::spin_name(a, k));
        for (int i = 0; i < s.dimension(); ++i)
            check((projection * u.col(i) - 0.5L * f.twice_m[i] * u.col(i)).norm() < 1e-14L,
                  "incorrect magnetic number");
    }
    for (const auto &g : f.involutions)
        for (int i = 0; i < s.dimension(); ++i)
            for (int j = 0; j < s.dimension(); ++j)
                check(u(g.permutation[i], j) == Real(g.signs[j]) * u(i, j), "incorrect character");
    return c;
}

void check_local_symmetry() {
    Block b;
    b.spins.resize(3);
    for (auto &a : b.spins)
        a.twice_spin = 2;
    for (int i = 0; i < 3; ++i)
        b.internal_bonds.push_back({i, (i + 1) % 3, {}, Tensor::Identity()});
    auto s = b.compile();
    auto c = checked_frame(s);
    const auto &f = c.frames[0];
    check(f.retained.size() == 9 && f.coupled_spins.size() == 27, "repeated vector multiplets");
    check(f.coupled_spins.front() == std::vector<int>({2, 2, 0}), "coupling path");
    // Independently counted in the |(1,1)j,1;J,M> basis.
    for (int a = 0; a < 3; ++a) {
        auto rotated = [&](int k) {
            return c.rotate(0, s.operators.at(LocalSystem::spin_name(a, k)));
        };
        Matrix x = rotated(0), y = rotated(1), z = rotated(2);
        int count = a == 2 ? 44 : 90;
        check((z.array() != Complex{}).count() == count &&
                  (x.array() != Complex{}).count() == 2 * count,
              "coupled transition support");
        for (int i = 0; i < 27; ++i)
            for (int j = 0; j < 27; ++j)
                check(y(i, j) == Complex(0, (f.twice_m[j] - f.twice_m[i]) / 2.L) * x(i, j),
                      "circular components must cancel exactly");
    }
    auto custom = s.operators.at("S0.x");
    custom(0, 26) = custom(26, 0) = 1e-24L;
    check(c.rotate(0, custom) == f.rotation.adjoint() * custom * f.rotation,
          "mixed tensor retained");
    s.h0(0, 25) = s.h0(25, 0) = 1e-24L;
    auto broken = checked_frame(s);
    check(broken.frames[0].coupled_spins.empty() && broken.frames[0].twice_m.empty(),
          "stale spin metadata");
    // Half-integer prefixes and a nonuniform, noncommuting exchange graph.
    b.spins[0].twice_spin = b.spins[1].twice_spin = 1;
    check(checked_frame(b.compile()).frames[0].coupled_spins.front()[0] == 1, "half spin prefix");
    b.spins[0].twice_spin = b.spins[1].twice_spin = 2;
    b.internal_bonds[0].exchange *= 1.125L;
    b.internal_bonds[1].exchange *= 0.875L;
    check(checked_frame(b.compile()).frames[0].coupled_spins.front()[1] == -1,
          "unequal outside couplings mix multiplicities");
    b.spins[1].twice_spin = 4;
    checked_frame(b.compile());

    Block d;
    d.spins.resize(2);
    Tensor j = Tensor::Identity();
    j(2, 2) = 1.5L;
    d.internal_bonds = {{0, 1, {}, j}};
    auto axial = checked_frame(d.compile());
    check(axial.frames[0].twice_m.size() == 4 && axial.frames[0].involutions.size() == 1,
          "commuting swap and axial charge");
    d.internal_bonds[0].exchange(0, 0) = 0.75L;
    auto xyz = checked_frame(d.compile());
    const auto &g = xyz.frames[0];
    check(g.twice_m.empty() && g.parity.size() == 4 && g.involutions.size() == 2,
          "discrete swap, flip and parity");
    auto q = d.compile().operators.at("S0.z");
    q(0, 1) = q(1, 0) = 1e-24L;
    check(xyz.rotate(0, q) == g.rotation.adjoint() * q * g.rotation, "mixed character retained");

    Vec3 n(1, -2, 3);
    Tensor dm;
    dm << 0, -3, -2, 3, 0, -1, 2, 1, 0;
    d.internal_bonds[0].exchange = Tensor::Identity() + (n * n.transpose() + dm) / 16;
    auto tilted = checked_frame(d.compile(n / 32));
    check(tilted.frames[0].twice_m.size() == 4 &&
              (tilted.frames[0].quantization_axis - n.normalized()).norm() < 1e-15L,
          "tilted axis");
    d.spins[0].g(1, 1) = 0.5L;
    check(checked_frame(d.compile(n / 32)).frames[0].twice_m.empty(),
          "local g breaks axial symmetry");
    d.spins[0].g = Tensor::Identity();
    d.internal_bonds[0].exchange = Tensor::Identity();
    d.internal_bonds[0].exchange(0, 1) = 1e-24L;
    check(checked_frame(d.compile(Vec3(0.125L, 0, 0))).frames[0].twice_m.empty(),
          "weak exchange breaks tilted symmetry");

    LocalSystem raw;
    raw.h0 = Matrix::Zero(5, 5);
    raw.h0.diagonal() << 2, 1, 0, 1, 2;
    for (int i = 0; i < 4; ++i)
        raw.h0(i, i + 1) = raw.h0(i + 1, i) = 0.125L;
    auto &odd = raw.operators["odd"];
    odd = Matrix::Zero(5, 5);
    odd.diagonal() << 1, 1, 0, -1, -1;
    auto mirror = checked_frame(raw);
    const auto &r = mirror.frames[0];
    check(r.involutions.size() == 1 && r.twice_m.empty(), "raw basis reversal");
    auto v = mirror.rotate(0, odd);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            if (r.involutions[0].signs[i] == r.involutions[0].signs[j])
                check(v(i, j) == Complex{}, "exact odd selection");
    raw.h0(0, 2) = raw.h0(2, 0) = 1e-24L;
    check(checked_frame(raw).frames[0].involutions.empty(), "weak reversal breaking");
}
void check_shared_factors() {
    Block b;
    b.spins.resize(3);
    for (int i = 0; i < 3; ++i)
        b.spins[i].twice_spin = i + 1;
    const auto full = b.compile();
    const auto small = b.compile(Vec3::Zero(), 1, 24, true);
    check(small.packed.size() == 9 && small.operators.empty(), "packed constituent spins");
    for (const auto &[name, x] : full.operators) {
        auto op = small.named(name);
        check(op.sparse() && op.dense() == x && op.transpose().dense() == x.transpose() &&
                  op.transpose(true).dense() == x.adjoint(),
              "exact component columns and transpose");
    }
    OperatorModel m;
    m.sites.push_back(small);
    for (int d : {1, 2})
        m.exchange(0, 0, 0, 2, {d}, Tensor::Identity());
    auto compiled = compile_local(m, {}, true, false);
    check(compiled.terms.size() == 2, "compact products");
    for (int i = 0; i < 3; ++i) {
        auto &f = compiled.terms[0].factors[i];
        check(f.left.shares(compiled.terms[1].factors[i].left) &&
                  f.right.shares(compiled.terms[1].factors[i].right),
              "share repeated factors");
    }
    rejects([&] { compile_local(m); });
    m.sites[0] = full;
    const auto other = compile_local(m, {}, true, false);
    for (int i = 0; i < 24 * 24; ++i)
        check(compiled.terms[0].column(i) == other.terms[0].column(i), "full vs compact exchange");
    Matrix v = Matrix::Identity(24, 24);
    v(3, 4) = Complex(0, 1e-35L);
    LocalMatrix saved(v);
    v.setZero();
    check(saved.sparse() && saved.nonzeros() == 25 && saved(3, 4) == Complex(0, 1e-35L),
          "small entries and ownership");
    check(!LocalMatrix(Matrix::Ones(24, 24)).sparse(), "dense fallback");
}
int main() {
    check_shared_factors();
    check_local_symmetry();
    check_column_sums();
    Block rung;
    rung.spins.resize(2);
    rung.internal_bonds.push_back({0, 1, {}, Tensor::Identity()});
    OperatorModel m;
    m.sites = {rung.compile()};
    for (int l = 0; l < 2; l++)
        for (int r = 0; r < 2; r++)
            m.exchange(0, l, 0, r, {1}, Tensor::Identity());
    auto c = compile_local(m);
    check(c.physical_spins == 2 && c.frames[0].retained.size() == 3, "singlet/triplet");
    check(std::abs(c.frames[0].energies[0] + .75L) < 1e-15L, "rung energy");
    check(c.terms.size() == 1 && c.terms[0].factors.size() == 12, "aggregate four links");
    auto dense = c.terms[0].dense(8192);
    for (int i : {0, 1, 2, 3, 4, 8, 12})
        check(dense.col(i).norm() < 1e-15L, "cancellation");
    Eigen::SelfAdjointEigenSolver<Matrix> es(dense);
    for (int i = 0; i < 16; ++i)
        check(std::abs(es.eigenvalues()[i] - (i == 0   ? -2
                                              : i < 4  ? -1
                                              : i < 11 ? 0
                                                       : 1)) < 1e-14L,
              "exchange channels");
    rejects([&] { compile_local(m, ExcitationSpace{{{1}}}); });
    rejects([&] { c.terms[0].dense(200); });
    Model spins;
    spins.atoms.resize(2);
    spins.atoms[1].twice_spin = 2;
    spins.field = Vec3(0, 0, 1);
    Tensor j = Tensor::Random();
    spins.bonds.push_back({1, 0, {-1}, j});
    auto test = compile_local(OperatorModel::from_spins(spins));
    auto expect = exchange_matrix(spin_matrices(1), spin_matrices(2), j.transpose());
    check((test.terms[0].dense(8192) - expect).norm() < 1e-15L, "unequal oriented exchange");
    m.products = {{0, 0, {1}, "S0.x", "S0.y", Complex{0, 1}, ""}};
    rejects([&] { compile_local(m); });
    Block large = rung;
    for (auto &a : large.spins)
        a.twice_spin = 8;
    m.sites = {large.compile()};
    m.products.clear();
    m.exchange(0, 0, 0, 1, {1}, Tensor::Identity());
    auto big = compile_local(m);
    check(big.frames[0].rotation.rows() == 81, "large block");
    // Equal Sz components are the only connected components of this H0.
    const auto &u = big.frames[0].rotation;
    for (int j = 0; j < u.cols(); ++j) {
        int charge = -1;
        for (int i = 0; i < u.rows(); ++i)
            if (u(i, j) != Complex{}) {
                int q = i / 9 + i % 9;
                check(charge == -1 || charge == q, "mixed disconnected local sectors");
                charge = q;
            }
    }
    check((m.sites[0].h0 * u - u * big.frames[0].energies.asDiagonal()).norm() < 1e-14L,
          "component eigensolver residual");
    const auto &L = big.frames[0].total_spin;
    check(L.size() == 81 && L[0] == 0 && L[80] == 8, "spin vector certificate");
    auto bare = compile_local(m, {}, false, false);
    for (const auto &[name, op] : m.sites[0].operators) {
        Matrix v = big.rotate(0, op);
        check((v - bare.rotate(0, op)).norm() < 1e-14L, "spin vector selection residual");
        for (int row = 4; row < 81; ++row)
            check(v(row, 0) == Complex{}, "spin vector from singlet");
    }
    // A forbidden tiny entry in a user operator or H0 is still significant.
    Matrix custom = m.sites[0].operators.at("S0.x");
    custom(0, 80) = custom(80, 0) = 1e-24L;
    check(big.rotate(0, custom) == bare.rotate(0, custom), "custom operator preserved");
    m.sites[0].h0(0, 80) = m.sites[0].h0(80, 0) = 1e-24L;
    check(compile_local(m).frames[0].total_spin.empty(), "anisotropy disables vector rule");
    rejects([&] { big.terms[0].dense(1024 * 1024); });
    std::cout << "local algebra OK\n";
}
