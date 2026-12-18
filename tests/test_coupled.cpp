// A disconnected spectator must cancel at each power, even for a dressed vacuum.
#include "coupled.hpp"
#include <iostream>
#include <stdexcept>

using namespace glc;

namespace {
constexpr int order = 6;
FinitePair fragments(int count) {
    Model m;
    m.atoms.resize(2 * count);
    std::vector<Site> sites;
    for (int i = 0; i < 2 * count; ++i)
        sites.push_back({{}, i});
    Basis basis(m, sites, 256);
    std::vector<Real> e(basis.size);
    for (int i = 0; i < basis.size; ++i)
        for (int j = 0; j < 2 * count; ++j)
            e[i] += basis.digit(i, j);

    // Two-level sites within each fragment. Include complex vacuum dressing,
    // exchange and conversions. The source acts on the first fragment only.
    Matrix v = Matrix::Zero(4, 4);
    v(1, 0) = {.12L, .03L};
    v(2, 0) = {-.07L, .1L};
    v(3, 0) = {.13L, -.09L};
    v(2, 1) = {.21L, .12L};
    v(3, 1) = {.18L, .06L};
    v(3, 2) = {-.11L, -.08L};
    v = (v + v.adjoint()).eval();
    v(3, 3) = .05L;
    std::vector<Eigen::Triplet<Complex>> terms, probes;
    for (int i = 0; i < count; ++i)
        add_embedded(terms, basis, {sites[2 * i], sites[2 * i + 1]}, v);
    Matrix x = Matrix::Zero(2, 2);
    x(0, 1) = x(1, 0) = 1;
    add_embedded(probes, basis, {sites[0]}, x);
    add_embedded(probes, basis, {sites[0], sites[1]}, v);
    Sparse h(basis.size, basis.size), p(basis.size, basis.size);
    h.setFromTriplets(terms.begin(), terms.end());
    p.setFromTriplets(probes.begin(), probes.end());
    return experimental::finite_coupled(basis, e, h, order, {p});
}
void check(Real norm) {
    if (!(norm < 2e-14L))
        throw std::runtime_error(
            "mismatched spectator or boundary terms in centered coupled expansion");
}
// Reconstruct a spin-one neighbour explicitly. The active fragment has
// complex vacuum dressing, diagonal counterterms, and a nonuniform Ising
// coupling to the neighbour. Every occupation of that neighbour is fixed.
void check_exterior() {
    Model m;
    m.atoms.resize(3);
    m.atoms[2].twice_spin = 2;
    const Site i{{}, 0}, j{{}, 1}, f{{}, 2};
    Basis active(m, {i, j}, 256), full(m, {i, j, f}, 256);
    auto diagonal = [](const Basis &b, int fixed) {
        std::vector<Real> e(b.size);
        for (int k = 0; k < b.size; ++k) {
            int x = b.digit(k, 0), y = b.digit(k, 1);
            int n = fixed < 0 ? b.digit(k, 2) : fixed;
            e[k] = 1.1L * x + 1.2L * y + .13L * x * y + (1.05L + .14L * x - .09L * y) * n;
        }
        return e;
    };
    auto perturbation = [&](const Basis &b) {
        Matrix op = Matrix::Zero(4, 4);
        op(1, 0) = {.12L, .03L};
        op(2, 0) = {-.07L, .1L};
        op(3, 0) = {.13L, -.09L};
        op(2, 1) = {.21L, .12L};
        op(3, 2) = {-.11L, -.08L};
        op = (op + op.adjoint()).eval();
        op(0, 0) = .05L;
        op(1, 1) = -.08L;
        std::vector<Eigen::Triplet<Complex>> terms;
        add_embedded(terms, b, {i, j}, op);
        Sparse v(b.size, b.size);
        v.setFromTriplets(terms.begin(), terms.end());
        return v;
    };
    const auto ref =
        experimental::finite_coupled(full, diagonal(full, -1), perturbation(full), order, {});
    const auto v = perturbation(active);
    const auto base = experimental::finite_coupled(active, diagonal(active, 0), v, order, {});
    const auto trials = experimental::exterior_trials(active, diagonal(active, 0), v, order);
    const auto one =
        experimental::coupled_exterior(active, diagonal(active, 1), v, order, false, trials);
    const auto two =
        experimental::coupled_exterior(active, diagonal(active, 2), v, order, true, {});
    if (one.conversion[1].norm() < 1e-4L ||
        std::abs(one.single_block[2](0, 0) - one.vacuum.c[2]) < 1e-6L)
        throw std::runtime_error("ineffective coupled boundary test");
    // Pair rows of the explicit system are ij, if, jf, ff.
    for (int n = 0; n <= order; ++n) {
        const Real e0 = base.vacuum.c[n], ef = one.vacuum.c[n];
        check(std::abs(ref.hopping[n](2, 2) - (ef - e0)));
        check(std::abs(ref.single_block[n](2, 2) - (one.single_block[n](0, 0) - e0)));
        check((ref.conversion[n].block(1, 2, 2, 1) - one.conversion[n]).norm());
        check((ref.interaction[n].block(1, 1, 2, 2) - one.hopping[n] + base.hopping[n]).norm());
        check(std::abs(ref.interaction[n](3, 3) - (two.vacuum.c[n] - 2 * ef + e0)));
    }
}
} // namespace

int main() {
    check_exterior();
    const auto a = fragments(1), ab = fragments(2);
    if ((a.single_block[2] - a.hopping[2]).norm() < 1e-4L || a.conversion[1].norm() < .1L ||
        a.pair_transitions[0].norm() < .01L)
        throw std::runtime_error("ineffective spectator test");
    for (int n = 0; n <= order; ++n) {
        check(std::abs(ab.vacuum.c[n] - 2 * a.vacuum.c[n]));
        Matrix b = Matrix::Zero(4, 4), h = b, w = Matrix::Zero(6, 6), g = Matrix::Zero(6, 4);
        Matrix single = Matrix::Zero(4, 1), pair = Matrix::Zero(6, 1);
        single.topRows(2) = a.single_transitions[n];
        pair.topRows(1) = a.pair_transitions[n];
        // Lexicographic pair order 01, 02, 03, 12, 13, 23. All four cross
        // pairs must propagate independently with h, so W is zero on them.
        for (int k = 0; k < 2; ++k) {
            b.block(2 * k, 2 * k, 2, 2) = a.single_block[n];
            h.block(2 * k, 2 * k, 2, 2) = a.hopping[n];
            w(5 * k, 5 * k) = a.interaction[n](0, 0);
            g.block(5 * k, 2 * k, 1, 2) = a.conversion[n];
        }
        check((ab.hopping[n] - h).norm());
        check((ab.single_block[n] - b).norm());
        check((ab.conversion[n] - g).norm());
        check((ab.interaction[n] - w).norm());
        check((ab.single_transitions[n] - single).norm());
        check((ab.pair_transitions[n] - pair).norm());
    }
    std::cout << "disconnected spectator cancellation through order " << order << "\n";
}
