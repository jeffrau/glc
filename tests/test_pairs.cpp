#include "finite_kernels.hpp"
#include "pair_target.hpp"
#include "glc/pairs.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
using namespace glc;
namespace {
void small(Real x, const char *message, Real tol = 1e-12L) {
    if (!std::isfinite(x) || std::abs(x) > tol)
        throw std::runtime_error(std::string(message) + " residual " + std::to_string(double(x)));
}
struct Fixture {
    Model model;
    std::vector<Site> sites;
    std::vector<Real> energy;
    Matrix v;
    explicit Fixture(const std::vector<Real> &gap) {
        model.atoms.resize(gap.size());
        energy.resize(1 << gap.size());
        for (std::size_t i = 0; i < gap.size(); ++i) {
            sites.push_back({{}, int(i)});
            for (std::size_t x = 0; x < energy.size(); ++x)
                if (x & (1 << i))
                    energy[x] += gap[i];
        }
        v = Matrix::Zero(energy.size(), energy.size());
    }
    Basis basis() const {
        return {model, sites, 256};
    }
    void pauli(int flip, int z, Real coefficient = 1) {
        for (int x = 0; x < v.rows(); ++x)
            v(x ^ flip, x) += (x & z ? -coefficient : coefficient);
    }
    FinitePair solve(std::size_t order) const {
        return finite_pair(basis(), energy, v.sparseView(), order);
    }
};
// Independent finite-cell reference. The complete Hamiltonian has all
// sites active at once, so no frozen-state formulas or subset weights
// enter the reference side of this comparison.
void ising_cell(bool cycle) {
    Model m;
    m.field = Vec3(.16L, .21L, 3.4L);
    std::vector<Site> sites;
    for (int spin : {1, 2, 1, 3}) {
        sites.push_back({{}, int(sites.size())});
        auto &a = m.atoms.emplace_back();
        a.twice_spin = spin;
        a.g(2, 2) += .03L * sites.size();
    }
    m.atoms[1].onsite = Matrix::Zero(3, 3);
    m.atoms[1].onsite(2, 2) = .16L;
    Tensor j;
    j << -.21L, .07L, .08L, -.11L, -.16L, .06L, .02L, -.07L, -.32L;
    m.bonds = {{0, 1, {}, j}, {2, 1, {}, j.transpose()}, {2, 3, {}, .7L * j}};
    if (cycle)
        m.bonds.push_back({3, 0, {}, .32L * j});
    Reference ref{Reference::Kind::Ising,
                  {Vec3::UnitZ(), Vec3(.6L, 0, .8L), Vec3::UnitZ(), Vec3(0, -.28L, .96L)}};
    std::vector<Observable> probes = {spin_observable(m, Vec3::UnitY()),
                                      bond_observable(m, {1}, j)};
    auto p = prepare_zero_temperature(m, {}, ref);
    Basis basis(m, sites, 256);
    std::vector<Sparse> ops;
    for (auto &q : probes)
        ops.push_back(sparse_support_observable(prepare_zero_temperature(m, q, ref), basis));
    Cluster all;
    for (int i = 0; i < int(p.terms.size()); ++i)
        all.push_back({i, {}});
    const int order = 4;
    auto full = finite_pair(basis, reference_energies(p, basis),
                            sparse_cluster_operator(p, all, basis), order, std::move(ops));
    Limits l;
    auto linked = two_particle(m, probes[1], ref, order, l, {}, probes);
    if (!linked.pairs.ising_energy || !linked.pairs.compact_frozen || linked.pairs.full_solves)
        throw std::runtime_error("missing compact Ising solve");
    if (!linked.pairs.one_frozen_solves || !linked.pairs.two_frozen_solves)
        throw std::runtime_error("missing exterior correction");
    auto type = [&](int row) {
        auto [a, b] = full.pairs[row];
        return PairType{a, b, {}};
    };
    for (int n = 0; n <= order; ++n) {
        auto at = [&](const auto &table, const auto &k) {
            auto it = table.find(k);
            return it == table.end() ? Complex{} : it->second[n];
        };
        small(
            std::abs(linked.ground.energy.c[n] - full.vacuum.c[n] - (n ? 0 : p.background_energy)),
            "Ising vacuum");
        small(std::abs(linked.ground.expectation.c[n] - full.vacuum_transitions[n](0, 1)),
              "Ising static probe");
        for (int i = 0; i < int(sites.size()); ++i) {
            for (int k = 0; k < int(sites.size()); ++k)
                small(std::abs(at(linked.ground.hopping, HoppingKey{i, k, {}}) -
                               full.hopping[n](i, k)),
                      "Ising singles");
            for (int k = 0; k < 2; ++k) {
                Complex z = 0;
                for (const auto &[key, c] : linked.ground.transitions[k].amplitudes)
                    if (key.a == i)
                        z += c[n];
                small(std::abs(z - full.single_transitions[n](i, k)), "Ising single transition");
            }
        }
        for (int i = 0; i < int(full.pairs.size()); ++i) {
            for (int k = 0; k < int(full.pairs.size()); ++k)
                small(std::abs(at(linked.pairs.coefficients, PairKey{type(i), type(k), {}}) -
                               full.interaction[n](i, k)),
                      "Ising pair interaction");
            for (int k = 0; k < 2; ++k) {
                Complex z = 0;
                for (const auto &[key, c] : linked.pairs.transitions[k])
                    if (key.row == type(i))
                        z += c[n];
                small(std::abs(z - full.pair_transitions[n](i, k)), "Ising pair transition");
            }
        }
    }
}

void disconnected() {
    // X1 Z2 + X1 X2 + X3 Z4. Omitting the single-sector correction leaves a
    // false transfer between fragments at order three (section 6).
    Fixture f({1, 1, 1.5L, 1});
    f.pauli(1, 2);
    f.pauli(3, 0);
    f.pauli(4, 8);
    Fixture left({1, 1}), right({1.5L, 1});
    left.pauli(1, 2);
    left.pauli(3, 0);
    right.pauli(1, 2);
    // A probe on A must have zero matrix elements to pairs involving B.
    auto local = [](const Fixture &fragment) {
        Matrix xx = Matrix::Zero(fragment.v.rows(), fragment.v.cols());
        for (int x = 0; x < xx.rows(); ++x)
            xx(x ^ 3, x) = 1;
        return finite_pair(fragment.basis(), fragment.energy, fragment.v.sparseView(), 6,
                           {xx.sparseView()});
    };
    auto all = local(f), a = local(left), b = right.solve(6);
    for (int n = 0; n <= 6; ++n) {
        Matrix h = Matrix::Zero(4, 4), w = Matrix::Zero(6, 6);
        h.topLeftCorner(2, 2) = a.hopping[n];
        h.bottomRightCorner(2, 2) = b.hopping[n];
        w(0, 0) = a.interaction[n](0, 0);
        w(5, 5) = b.interaction[n](0, 0);
        small((h - all.hopping[n]).norm(), "disconnected singles");
        small((w - all.interaction[n]).norm(), "disconnected pairs");
        Matrix expected = Matrix::Zero(6, 1);
        expected(0, 0) = a.pair_transitions[n](0, 0);
        small((all.pair_transitions[n] - expected).norm(), "disconnected local pair probe");
    }
}
void resonance() {
    Fixture f({1, 1, 2});
    f.pauli(5, 0);
    f.pauli(2, 4);
    bool rejected = false;
    try {
        f.solve(1);
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("two-particle resonance") != std::string::npos;
    }
    if (!rejected)
        throw std::runtime_error("missed indirect resonance");
    // Same energies with a number-conserving exchange are safe.
    f.v.setZero();
    for (int i : {1, 2})
        f.v(i, 4) = f.v(4, i) = 1;
    f.solve(4);
}
void complex_exchange() {
    Fixture f({1, 1.1L, 1.2L, 1.3L});
    f.pauli(1, 2, .47L);
    f.pauli(3, 0, -.63L);
    f.pauli(6, 0, .25L);
    f.pauli(4, 8, .51L);
    f.pauli(12, 0, -.36L);
    f.pauli(2, 1, .41L);
    auto original = f.solve(6);
    Vector phase(16);
    for (int x = 0; x < 16; ++x)
        phase[x] = std::polar(1.L, .17L * x);
    f.v = (phase.asDiagonal() * f.v * phase.conjugate().asDiagonal()).eval();
    auto basis = f.basis();
    Sparse v = f.v.sparseView();
    auto energy = finite_ground(f.energy, v, {}, 6, false, true).first;
    Matrix q = Matrix::Zero(16, 16), y = q;
    for (int x = 0; x < 16; ++x) {
        q(x ^ 9, x) = 1;
        q(x ^ 2, x) = .3L;
        y(x ^ 6, x) = Complex(0, x & 2 ? -1 : 1);
    }
    Matrix id = Matrix::Identity(16, 16);
    std::vector<Sparse> probes{q.sparseView(), y.sparseView(), id.sparseView()};
    auto actual = finite_pair(basis, f.energy, v, 6, probes);
    auto old = finite_response(basis, f.energy, v, energy, 6, probes);
    Matrix f2 = Matrix::Zero(6, probes.size());
    constexpr Real lambda = .015L;
    Matrix block = Matrix::Zero(6, 6);
    Real power = 1;
    for (int n = 0; n <= 6; ++n) {
        const auto &h = actual.hopping[n];
        small((h - old.hopping[n]).norm(), "existing one-particle kernel");
        small((actual.single_transitions[n] - old.transitions[n]).norm(), "single probe kernel");
        small(actual.pair_transitions[n].col(2).norm(), "identity cancellation");
        f2 += power * actual.pair_transitions[n];
        const auto &w = actual.interaction[n];
        small((w - w.adjoint()).norm(), "pair Hermiticity");
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < 6; ++b) {
                auto [i, j] = actual.pairs[a];
                auto [k, l] = actual.pairs[b];
                auto factor = phase[(1 << i) + (1 << j)] * std::conj(phase[(1 << k) + (1 << l)]);
                small(std::abs(w(a, b) - factor * original.interaction[n](a, b)),
                      "local phase covariance");
                block(a, b) += power * (w(a, b) + (i == k ? h(j, l) : 0) + (i == l ? h(j, k) : 0) +
                                        (j == k ? h(i, l) : 0) + (j == l ? h(i, k) : 0));
            }
        power *= lambda;
    }
    Matrix direct = lambda * f.v;
    for (int x = 0; x < 16; ++x)
        direct(x, x) += f.energy[x];
    Eigen::SelfAdjointEigenSolver<Matrix> full(direct), pair(block);
    small((pair.eigenvalues().array() - full.eigenvalues().segment(5, 6).array() +
           full.eigenvalues()[0])
              .matrix()
              .norm(),
          "pair excitation energies", 1e-10L);
    // Compare entire complex response tensors, eliminating arbitrary ED phases.
    Matrix applied(16, probes.size());
    for (std::size_t j = 0; j < probes.size(); ++j)
        applied.col(j) = probes[j] * full.eigenvectors().col(0);
    for (int i = 0; i < 6; ++i) {
        Matrix a = full.eigenvectors().col(5 + i).adjoint() * applied;
        Matrix b = pair.eigenvectors().col(i).adjoint() * f2;
        small((a.adjoint() * a - b.adjoint() * b).norm(), "exact pair probe tensor", 1e-9L);
    }
}
// After folding a chain into a cell with two sublattices, reconstruct the
// physical site coordinates for each entry, including within-cell pairs.
void chain(int period) {
    Model m;
    m.atoms.resize(period);
    m.field[0] = 2;
    for (int i = 0; i < period; ++i) {
        m.atoms[i].position[0] = Real(i) / period;
        Tensor exchange = Tensor::Zero();
        exchange(2, 2) = -4;
        m.bonds.push_back({i, (i + 1) % period, {(i + 1) / period, 0, 0}, exchange});
    }
    auto result = two_particle(m, {}, 6);
    if (result.pairs.clusters != std::size_t(period * 6) || result.pairs.largest_pair_block != 21)
        throw std::runtime_error("wrong chain cluster count or maximum block size");
    small(result.pairs.forbidden_weight_residual, "chain forbidden orders");
    // Coefficients of a crossing hop from the exact free-fermion dispersion.
    auto factor = [](int n) {
        Real f = 1;
        for (int j = 0; j < n; ++j)
            f *= (j - 0.5L) / (j + 1);
        return f;
    };
    int seen = 0;
    for (const auto &[key, c] : result.pairs.coefficients) {
        auto separation = [&](const PairType &t) { return period * t.relative[0] + t.b - t.a; };
        int a = separation(key.column), b = separation(key.row);
        int shift = period * key.displacement[0] + key.column.a - key.row.a;
        if (a <= 0 || b <= 0)
            throw std::runtime_error("invalid pair ordering");
        int d = a + b;
        for (int n = 0; n <= 6; ++n) {
            Real expected = 0;
            if (std::abs(2 * shift + a - b) == d && d <= n && (n - d) % 2 == 0) {
                expected = -4 * factor((n + d) / 2) * factor((n - d) / 2);
                ++seen;
            }
            small(std::abs(c[n] - expected), "Ising crossing coefficient");
        }
    }
    if (seen != period * 44)
        throw std::runtime_error("missing Ising crossing coefficient");
    auto original = zero_temperature(m, {}, Reference{}, 6, {}, true);
    for (const auto &[key, values] : original.hopping)
        for (int n = 0; n <= 6; ++n)
            small(std::abs(values[n] - result.ground.hopping.at(key)[n]), "Ising single hopping");
}

void xxz() {
    Model m;
    m.atoms.resize(1);
    m.field[2] = 2;
    Tensor j = Tensor::Zero();
    j.diagonal() << -.5L, -.5L, -1;
    m.bonds.push_back({0, 0, {1, 0, 0}, j});
    auto result = two_particle(m, {}, 6);
    PairType nearest{0, 0, {1, 0, 0}};
    if (result.pairs.coefficients.size() != 1)
        throw std::runtime_error("unexpected interaction range");
    auto &w = result.pairs.coefficients.at({nearest, nearest, {}});
    auto &h = result.ground.hopping;
    for (int n = 0; n <= 6; ++n) {
        small(std::abs(w[n] - (n == 1 ? -1.L : 0.L)), "XXZ nearest-neighbor interaction");
        small(std::abs(h.at({0, 0, {}})[n] - (n == 0   ? 2.L
                                              : n == 1 ? 1.L
                                                       : 0.L)),
              "XXZ onsite cost");
        small(std::abs(h.at({0, 0, {1, 0, 0}})[n] - (n == 1 ? -.25L : 0.L)), "XXZ hopping");
    }
    m.bonds.clear();
    auto free = two_particle(m, {}, 2);
    if (!free.pairs.coefficients.empty())
        throw std::runtime_error("noninteracting pair");
    small(std::abs(free.ground.hopping.at({0, 0, {}})[0] - 2.L), "isolated flip");
}

#ifdef GLC_HAVE_OPENMP
// Compare native long-double tables before serialization, including a
// double occupation, a bond root, a static insertion and complex exchange.
void parallel_pairs() {
    Model m;
    m.dimension = 2;
    m.atoms.resize(2);
    m.atoms[1].twice_spin = 2;
    m.atoms[1].position = Vec3(.5L, .5L, 0);
    m.field[2] = 2;
    Tensor j;
    j << -.55L, .08L, .15L, -.07L, -.15L, .11L, .13L, -.12L, -1;
    for (int x : {0, -1})
        for (int y : {0, -1})
            m.bonds.push_back({0, 1, {x, y, 0}, j});
    auto q = spin_observable(m, Vec3::UnitX());
    std::vector<Observable> probes{bond_observable(m, {0}, j), spin_observable(m, Vec3::UnitY())};
    for (bool share : {true, false}) {
        Limits limits;
        limits.reuse_response = share;
        auto serial = two_particle(m, q, 2, limits, {}, probes);
        limits.threads = 4;
        limits.worker_batch_size = 5;
        auto parallel = two_particle(m, q, 2, limits, {}, probes);
        auto &x = serial.ground, &y = parallel.ground;
        if (x.energy.c != y.energy.c || x.expectation.c != y.expectation.c ||
            x.hopping != y.hopping || serial.pairs.coefficients != parallel.pairs.coefficients ||
            serial.pairs.transitions != parallel.pairs.transitions ||
            serial.pairs.forbidden_weight_residual != parallel.pairs.forbidden_weight_residual ||
            x.transitions.size() != probes.size() || y.transitions.size() != probes.size())
            throw std::runtime_error("parallel mixed-spin series changed");
        for (std::size_t i = 0; i < probes.size(); ++i)
            if (x.transitions[i].amplitudes != y.transitions[i].amplitudes)
                throw std::runtime_error("parallel mixed-spin probe changed");
    }
}
#endif

void pair_spectra() {
    Model m;
    m.atoms.resize(1);
    m.field[2] = 2;
    Tensor j = Tensor::Zero();
    j.diagonal() << -.5L, -.5L, -1;
    m.bonds.push_back({0, 0, {1, 0, 0}, j});
    Tensor tensor = Tensor::Zero();
    tensor.diagonal() << 1, -1, 0;
    auto probe = bond_observable(m, {0}, tensor);
    auto r = two_particle(m, {}, 4, {}, {}, {probe});
    for (Real q : {0.L, .123L, .25L, .5L, 1.25L}) {
        auto p = pair_spectrum(m, r, Vec3(q, 0, 0), 1, {.cutoff = 48, .mesh = 64});
        Real t = .5L * std::cos(std::numbers::pi_v<Real> * q);
        if (p.continuum.size() != 1 || p.candidates.size() != 1 ||
            p.candidates[0].status != "bound")
            throw std::runtime_error("expected XXZ pole");
        const auto &c = p.candidates.front();
        small(c.energy - (5 - t * t), "XXZ pole");
        if (q == 0)
            small(p.mesh_change, "nested mesh exact edges");
        if (!p.response || p.response->groups.front().multiplicity != 1 || c.box_index != 0)
            throw std::runtime_error("missing XXZ spectral weight");
        const auto &response = *p.response;
        small(response.sum_rule_residual, "XXZ spectral sum");
        small(std::abs(response.total_tensor(0, 0) - .25L), "XXZ integrated intensity");
        small(std::abs(response.groups[0].tensor(0, 0) - (1 - t * t) / 4), "XXZ pole weight");
        Real continuum = 0;
        for (std::size_t i = 1; i < response.groups.size(); ++i)
            continuum += response.groups[i].tensor(0, 0).real();
        small(continuum - t * t / 4, "XXZ continuum weight");
        small(p.continuum[0][0] - (6 - 2 * std::abs(t)), "XXZ lower edge");
        small(p.continuum[0][1] - (6 + 2 * std::abs(t)), "XXZ upper edge");
        small(c.edge_distance - std::pow(1 - std::abs(t), 2), "XXZ binding");
        small(c.residual, "XXZ Ritz residual");
        small(c.leakage, "XXZ outside residual");
        small(c.boundary_probability, "XXZ boundary");
        if (!c.cutoff_shift || p.comparison_cutoff != 32)
            throw std::runtime_error("missing box convergence check");
        small(*c.cutoff_shift, "XXZ cutoff drift");
    }
    auto short_box = pair_spectrum(m, r, Vec3(.5L, 0, 0), 1, {.cutoff = 1});
    if (short_box.candidates.size() != 1 || short_box.candidates[0].status != "unresolved")
        throw std::runtime_error("classified a level from just one separation");
    auto bare = pair_spectrum(m, r, Vec3::Zero(), 1, {.cutoff = 6, .order = 0});
    if (!bare.candidates.empty() || bare.continuum.size() != 1)
        throw std::runtime_error("unexpected zeroth-order pole");
    small(bare.continuum.front()[0] - 4, "XXZ truncation");
    if (!bare.response || bare.response->groups.size() != 1 ||
        bare.response->groups[0].multiplicity != 6)
        throw std::runtime_error("zeroth-order degeneracy");
    small(std::abs(bare.response->groups[0].tensor(0, 0) - .25L), "degenerate projection");
    m.bonds[0].exchange.diagonal() << -1.L, -1.L, -1.L;
    auto threshold = two_particle(m, {}, 3);
    if (!pair_spectrum(m, threshold, Vec3::Zero(), 1, {.cutoff = 32}).candidates.empty())
        throw std::runtime_error("spurious pole at binding threshold");

    // Repulsive interaction and a complex right-to-left hop, also translate
    // the whole neighboring pair. Both phases have a measurable sign.
    PairResult synthetic;
    synthetic.ground.hopping[{0, 0, {}}] = {3};
    Complex t(.2L, .1L);
    synthetic.ground.hopping[{0, 0, {1, 0, 0}}] = {t};
    synthetic.ground.hopping[{0, 0, {-1, 0, 0}}] = {std::conj(t)};
    PairType a{0, 0, {1, 0, 0}};
    synthetic.pairs.coefficients[{a, a, {}}] = {1.2L};
    synthetic.pairs.coefficients[{a, a, {1, 0, 0}}] = {Complex(0, .1L)};
    synthetic.pairs.coefficients[{a, a, {-1, 0, 0}}] = {Complex(0, -.1L)};
    for (Real q : {-.25L, .25L}) {
        auto p = pair_spectrum(m, synthetic, Vec3(q, 0, 0), 1, {.cutoff = 40});
        Real k = 2 * std::numbers::pi_v<Real> * q;
        Real hop = 2 * std::real(t * std::polar(1.L, k / 2)), w = 1.2L - .2L * std::sin(k);
        if (p.candidates.size() != 1 || p.candidates.front().status != "antibound")
            throw std::runtime_error("missing repulsive pole");
        small(p.candidates.front().energy - (6 + w + hop * hop / w), "complex anchor shift");
        small(p.continuum.front()[0] - (6 - 2 * std::abs(hop)), "nonreciprocal minimum", 1e-10L);
        small(p.continuum.front()[1] - (6 + 2 * std::abs(hop)), "nonreciprocal maximum", 1e-10L);
    }
}

void pole_coefficients() {
    Model m;
    m.atoms.resize(1);
    m.field[2] = 2;
    Tensor j = Tensor::Zero(), q = Tensor::Zero();
    j.diagonal() << -.5L, -.5L, -1;
    q.diagonal() << 1, -1, 0;
    m.bonds.push_back({0, 0, {1, 0, 0}, j});
    auto r = two_particle(m, {}, 6, {}, {}, {bond_observable(m, {0}, q)});
    PairType a{0, 0, {1, 0, 0}};
    // A polynomial boundary attraction lambda*(-1+c*lambda) has
    // E=4+lambda*(2+w+t^2/w), W=(1-(t/w)^2)/4, w=-1+c*lambda.
    Real c = .4L;
    r.pairs.coefficients.at({a, a, {}})[2] = c;
    for (Real k : {0.L, .17L, .5L, 1.17L}) {
        auto s = pair_bound_series(m, r, Vec3(k, 0, 0), {.cutoff = 64, .mesh = 64});
        if (s.shells.size() != 1 || s.shells[0].poles.size() != 1 || s.splitting_order != 1)
            throw std::runtime_error("missing polynomial boundary pole");
        const auto &p = s.shells[0].poles[0];
        if (p.energy.size() != 7 || p.tensor.size() != 6 || p.status != "bound")
            throw std::runtime_error("incorrect energy or weight order");
        Real t = .5L * std::cos(std::numbers::pi_v<Real> * k);
        small(p.energy[0] - 4, "bare pair energy");
        for (int n = 0; n <= 5; ++n) {
            Real power = t * t * std::pow(c, n);
            small(p.energy[n + 1] - ((n == 0 ? 1 : n == 1 ? c : 0) - power), "pole coefficient");
            small(std::abs(p.tensor[n](0, 0) - ((n == 0 ? 1 : 0) - (n + 1) * power) / 4),
                  "pole weight");
        }
    }
    auto short_box = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 7, .fixed_cutoff = true});
    if (!short_box.shells[0].poles.empty() || short_box.shells[0].rejected.empty())
        throw std::runtime_error("accepted a poorly converged series");
    auto grown = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 7});
    if (grown.cutoff <= 7 || grown.cutoff_history.front() != 7 || grown.cutoff_limited ||
        grown.shells[0].poles.size() != 1 || !grown.shells[0].rejected.empty())
        throw std::runtime_error("failed to expand a short pair box");
    const auto &pole = grown.shells[0].poles.front();
    small(pole.energy[6] + .25L * std::pow(c, 5), "adaptive pole energy", 1e-7L);
    small(std::abs(pole.tensor[5](0, 0) + 6 * .25L * std::pow(c, 5) / 4),
          "adaptive pole intensity", 1e-7L);
    auto limited = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 7, .max_dimension = 9});
    if (!limited.cutoff_limited || limited.cutoff_history != std::vector<int>{7, 9} ||
        !limited.shells[0].poles.empty() || limited.shells[0].rejected.empty())
        throw std::runtime_error("pair radius did not respect the last admissible dimension");
    // A first-order source determines the tensor through N+1.
    for (auto &[key, f] : r.pairs.transitions[0]) {
        std::rotate(f.rbegin(), f.rbegin() + 1, f.rend());
        f[0] = 0;
    }
    auto delayed = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 64});
    const auto &w = delayed.shells.at(0).poles.at(0).tensor;
    if (w.size() != 8)
        throw std::runtime_error("lost delayed probe order");
    small(std::abs(w[6](0, 0) + 5 * .25L * std::pow(c, 4) / 4), "delayed weight");
    small(std::abs(w[7](0, 0) + 6 * .25L * std::pow(c, 5) / 4), "last delayed weight");
    m.bonds[0].exchange.diagonal() << -1, -1, -1;
    auto threshold = two_particle(m, {}, 3);
    auto at_edge = pair_bound_series(m, threshold, Vec3::Zero());
    if (!at_edge.shells[0].poles.empty() || at_edge.cutoff_history.size() != 1)
        throw std::runtime_error("series at a continuum threshold");
    // Small boxes can conceal a shallow pole entirely, without a rejection.
    m.bonds[0].exchange.diagonal() << -.8L, -.8L, -1;
    auto weak = two_particle(m, {}, 3);
    auto hidden = pair_bound_series(m, weak, Vec3::Zero(), {.cutoff = 2, .fixed_cutoff = true});
    auto recovered = pair_bound_series(m, weak, Vec3::Zero(), {.cutoff = 2});
    if (!hidden.shells[0].poles.empty() || recovered.shells[0].poles.size() != 1)
        throw std::runtime_error("shallow pole search failed");
    small(recovered.shells[0].poles[0].energy[1] - .36L, "shallow pole", 1e-7L);
}

void multiband_poles() {
    Model m;
    m.atoms.resize(2);
    m.dimension = 2;
    PairResult r;
    r.pairs.order = 4;
    r.ground.hopping[{0, 0, {}}] = {2, 0, 0, 0, 0};
    r.ground.hopping[{1, 1, {}}] = {3, 0, 0, 0, 0};
    PairType a{0, 0, {1, 0, 0}}, b{0, 1, {}};
    r.pairs.coefficients[{a, a, {}}] = {0, -1, 0, 0, 0};
    // Two different bare energies mixed by a complex first-order element.
    r.pairs.coefficients[{a, b, {}}] = {0, Complex(0, .5L), 0, 0, 0};
    r.pairs.coefficients[{b, a, {}}] = {0, Complex(0, -.5L), 0, 0, 0};
    auto s = pair_bound_series(m, r, Vec3(.21L, .17L, 0), {.cutoff = 3, .mesh = 8});
    if (s.shells.size() != 3 || s.shells[0].poles.size() != 1)
        throw std::runtime_error("missing multiband pole");
    auto &p = s.shells[0].poles[0];
    Real exact[] = {4, -1, -.25L, .25L, -.1875L};
    for (int i = 0; i <= 4; ++i)
        small(p.energy[i] - exact[i], "virtual shell mixing");
    r.pairs.coefficients.clear();
    r.pairs.coefficients[{b, b, {}}] = {0, 1, 0, 0, 0};
    auto gap = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 2, .mesh = 8});
    if (gap.shells.at(1).poles.at(0).status != "in_gap")
        throw std::runtime_error("incorrect internal gap classification");
    r.ground.hopping[{1, 1, {}}] = {2, 1, 0, 0, 0};
    r.ground.hopping[{0, 0, {}}] = {2, 1, 0, 0, 0};
    r.pairs.coefficients[{b, b, {}}] = {0, 0, 1, 0, 0};
    auto second = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 2, .mesh = 8});
    if (second.splitting_order != 2 || second.shells.at(0).poles.at(0).status != "antibound" ||
        second.shells[0].poles[0].energy != std::vector<Real>({4, 2, 1, 0, 0}))
        throw std::runtime_error("scalar lower-order terms");
    r.pairs.coefficients[{a, a, {}}] = {0, 0, 1, 0, 0};
    auto multiple = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 2, .mesh = 8});
    auto &x = multiple.shells.at(0);
    if (x.poles.size() != 1 || x.poles[0].multiplicity != 2 || !x.rejected.empty() ||
        x.poles[0].energy != std::vector<Real>({4, 2, 1, 0, 0}))
        throw std::runtime_error("isolated multiplet was not preserved");
    r.pairs.coefficients[{a, b, {}}] = {0, 0, 0, Complex(0, .25L), 0};
    r.pairs.coefficients[{b, a, {}}] = {0, 0, 0, Complex(0, -.25L), 0};
    auto split = pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 2, .mesh = 8});
    const auto &branches = split.shells[0].poles;
    if (branches.size() != 2 || branches[0].splitting_order != 3 || branches[0].vector_order != 1)
        throw std::runtime_error("incorrect delayed pair splitting");
    small(branches[0].energy[3] + .25L, "lower complex pair splitting");
    small(branches[1].energy[3] - .25L, "upper complex pair splitting");
    r.pairs.coefficients.clear();
    if (pair_bound_series(m, r, Vec3::Zero(), {.cutoff = 2, .mesh = 8}).splitting_order)
        throw std::runtime_error("invented splitting");
}

// Solve two disconnected fluctuating fragments as a single finite problem,
// with both copies of the selected bare level degenerate. This deliberately
// bypasses the linked enumerator, which skips disconnected supports.
void isolated_disconnected() {
    auto solve = [](int dimers) {
        Fixture f(std::vector<Real>(2 * dimers, 2));
        pair_detail::Target target;
        target.energy = 3;
        for (int k = 0; k < dimers; ++k) {
            int shift = 2 * k;
            target.types.insert({shift, shift + 1, {}});
            for (int x = 0; x < int(f.energy.size()); ++x)
                if (((x >> shift) & 3) == 3)
                    f.energy[x] -= 1;
            f.pauli(1 << shift, 0, .13L);
            f.pauli(2 << shift, 0, -.22L);
            f.pauli(3 << shift, 0, .31L);
        }
        Matrix probe = Matrix::Zero(f.v.rows(), f.v.cols());
        for (int x = 0; x < f.v.rows(); ++x)
            probe(x ^ 1, x) = Complex(0, (x & 1) ? -1 : 1);
        PairInteraction stats;
        return target.active(f.basis(), f.energy, f.v.sparseView(), 6, {probe.sparseView()}, stats);
    };
    auto one = solve(1), both = solve(2);
    for (int n = 0; n <= 6; ++n) {
        small(std::abs(both.vacuum.c[n] - 2 * one.vacuum.c[n]), "disconnected vacuum");
        small((both.interaction[n] - one.interaction[n](0, 0) * Matrix::Identity(2, 2)).norm(),
              "disconnected shell");
        small(std::abs(both.pair_transitions[n](0, 0) - one.pair_transitions[n](0, 0)),
              "disconnected local probe");
        small(std::abs(both.pair_transitions[n](1, 0)), "disconnected remote probe");
    }
}

void graded_single_ion() {
    Model m;
    auto &site = m.atoms.emplace_back();
    site.twice_spin = 2;
    site.onsite = Matrix::Identity(3, 3);
    site.onsite(1, 1) = 0;
    // Easy plane: a unique nonpolarized vacuum and two excited states
    // with identical energy. Only a supplied convention distinguishes them.
    bool rejected = false;
    try {
        resolve_particle_grading(m);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("nonpolarized axial vacuum was graded automatically");
    Matrix number = Matrix::Zero(3, 3);
    number.diagonal() << 2, 0, 1;
    auto r = two_particle(m, {}, Reference{}, 0, {}, {}, {}, {number});
    const auto &f = r.grading.at(0);
    Matrix sorted = Matrix::Zero(3, 3);
    sorted.diagonal() << 0, 1, 2;
    small((f.basis.adjoint() * number * f.basis - sorted).norm(), "explicit number eigenbasis");
    small(std::abs(r.ground.hopping.at({0, 0, {}}).at(0) - 1.L), "single ion gap");
    PairType t{0, 0, {}};
    small(std::abs(r.pairs.coefficients.at({t, t, {}}).at(0) + 1.L), "bare double");
    number(0, 0) = std::numeric_limits<Real>::infinity();
    try {
        resolve_particle_grading(m, {number});
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("nonfinite particle number accepted");
}

void separate_bands() {
    Model m;
    m.dimension = 2;
    m.atoms.resize(2);
    PairResult blocks;
    blocks.ground.hopping[{0, 0, {}}] = {1};
    blocks.ground.hopping[{1, 1, {}}] = {2.5L};
    PairType a{0, 1, {}};
    blocks.pairs.coefficients[{a, a, {}}] = {.5L};
    auto p = pair_spectrum(m, blocks, Vec3(.1L, .2L, 0), 1, {.cutoff = 2, .mesh = 8});
    if (p.continuum.size() != 3 || p.box_energies.size() != 49 || p.candidates.size() != 1 ||
        p.candidates[0].status != "in_gap")
        throw std::runtime_error("internal continuum gap lost");
    small(p.candidates.front().energy - 4, "within-cell pair");
    small(p.continuum[1][0] - 3.5L, "mixed-band continuum");
    m.dimension = 3;
    auto q = pair_spectrum(m, blocks, Vec3::Zero(), 1, {.cutoff = 1, .mesh = 4});
    if (q.box_energies.size() != 53)
        throw std::runtime_error("three-dimensional box");
}
} // namespace
int main() {
    isolated_disconnected();
    ising_cell(false);
    ising_cell(true);
    disconnected();
    resonance();
    complex_exchange();
    chain(1);
    chain(2);
    xxz();
#ifdef GLC_HAVE_OPENMP
    parallel_pairs();
#endif
    pair_spectra();
    graded_single_ion();
    separate_bands();
    pole_coefficients();
    multiband_poles();
    std::cout << "Finite and linked pair checks passed\n";
}
