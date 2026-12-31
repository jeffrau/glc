#include "affine_observable.hpp"
#include "exact_zero.hpp"
#include "finite_kernels.hpp"
#include "glc/entropy.hpp"
#include "glc/expansions.hpp"
#include "glc/pade.hpp"
#include "reference_diagonal.hpp"
#include "site_corners.hpp"
#include "site_measurements.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_product.hpp"
#include "thermal_response.hpp"
#include "thermal_spin_flip.hpp"
#include "thermal_sum.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
using namespace glc;
static int checks = 0;
static void near(Real a, Real b, Real tolerance, const char *message) {
    ++checks;
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tolerance) {
        std::cerr << message << ": got " << double(a) << ", expected " << double(b) << '\n';
        throw std::runtime_error(message);
    }
}
static void coefficients(const Series &s, std::initializer_list<Real> expected, Real tol = 1e-11L) {
    std::size_t n = 0;
    for (auto x : expected) {
        if (n >= s.c.size())
            throw std::runtime_error("missing coefficient");
        near(s.c[n++], x, tol, "series coefficient");
    }
}
static Model heisenberg(int dim, int twice_spin = 1) {
    Model m;
    m.dimension = dim;
    Atom a;
    a.twice_spin = twice_spin;
    m.atoms = {a};
    for (int k = 0; k < dim; ++k) {
        Bond b;
        b.displacement[k] = 1;
        b.exchange = Tensor::Identity();
        m.bonds.push_back(b);
    }
    return m;
}
static Model tfim(int dim) {
    auto m = heisenberg(dim);
    m.field << 2, 0, 0;
    for (auto &b : m.bonds) {
        b.exchange.setZero();
        b.exchange(2, 2) = -4;
    }
    return m;
}
static Series band_series(const GroundResult &r, Real q) {
    Series s(r.energy.order());
    for (const auto &[key, c] : r.hopping) {
        Complex phase =
            std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * q * key.displacement[0]));
        for (std::size_t n = 0; n < c.size(); ++n)
            s.c[n] += (phase * c[n]).real();
    }
    return s;
}
static Model neel() {
    Model m;
    m.dimension = 2;
    m.atoms.resize(2);
    m.lattice << 1, 1, 0, 1, -1, 0, 0, 0, 1;
    m.atoms[1].position << .5, .5, 0;
    for (Cell d : {Cell{0, 0, 0}, Cell{-1, -1, 0}, Cell{0, -1, 0}, Cell{-1, 0, 0}}) {
        Bond b;
        b.b = 1;
        b.displacement = d;
        b.exchange = Tensor::Identity();
        m.bonds.push_back(b);
    }
    return m;
}
static void algebra() {
    auto s = spin_matrices(2);
    near((s[0] * s[1] - s[1] * s[0] - Complex(0, 1) * s[2]).norm(), 0, 1e-16L, "spin algebra");
    coefficients(Series{-0.L, 2e-12L, 3e-12L}.shifted(-1), {2e-12L, 3e-12L}, 0);
    for (Real x : {Real(5e-13L), std::numeric_limits<Real>::quiet_NaN()}) {
        try {
            Series{0, x, 2, 3}.shifted(-2);
            throw std::runtime_error("negative shift discarded a nonzero coefficient");
        } catch (const std::invalid_argument &) {
            ++checks;
        }
    }
    Series f{1, 1, 1, 1, 1};
    auto p = pade(f, 0, 1);
    near(p.evaluate(.2), 1.25, 1e-14L, "Pade geometric");
    Series moment{.5, 0, -1.L / 16, 0, -7.L / 256, 0, -35.L / 2048};
    auto d = dlog_pade(moment, 1, 2);
    near(d.evaluate(.3), -.3L / (4 * (1 - .09L)), 1e-13L, "Dlog ordered TFIM moment");
    bool rejected = false;
    try {
        p.evaluate(1);
    } catch (const std::exception &) {
        rejected = true;
    }
    near(rejected, 1, 0, "Pade pole rejection");
    Series exponential{1, 1, .5L, 1.L / 6, 1.L / 24};
    auto exp_fit = differential_approximant(exponential, 0, 0, 0);
    near(exp_fit.evaluate(1), std::exp(1.L), 2e-9L, "differential exponential integration");
    Series square_root{1, .7L, -.125L, .0625L, -5.L / 128};
    auto differential = differential_approximant(square_root, 1, 0, 1);
    near(differential.evaluate(1), std::sqrt(2.L) + .2L, 2e-9L,
         "inhomogeneous differential approximant");
    near(differential.evaluate(-.5L), std::sqrt(.5L) - .1L, 2e-9L,
         "negative-direction differential integration");
    near(differential.evaluate(1, 1e-12L, 1e-14L), std::sqrt(2.L) + .2L, 3e-11L,
         "differential integration convergence");
    bool singular = false;
    try {
        differential.evaluate(-1);
    } catch (const std::runtime_error &) {
        singular = true;
    }
    near(singular, 1, 0, "differential singularity rejection");
    Series leading{0, 0, 1, 1, 1, 1, 1};
    auto dl = dlog_pade(leading, 0, 1);
    near(dl.evaluate(.2), 10 + 1.25, 1e-13L, "Dlog origin power");
    PadeAnalysisOptions poles;
    poles.dlog = true;
    poles.positive = true;
    poles.residue_sign = -1;
    auto chosen = dl.select_pole(poles);
    near(chosen.status == "selected", 1, 0, "Dlog simple pole selection");
    near(chosen.residue.value().real(), -1, 1e-14L, "Dlog signed residue");
    near(dl.pole_diagnostics(poles).at(0).order, 4, 0, "Dlog input power");
    auto consensus = pade_analysis(leading, poles).consensus;
    near(consensus.status == "stable", 1, 0, "Dlog agreement across fits");
    near(consensus.position.value().real(), 1, 1e-14L, "Dlog consensus position");
    near(consensus.by_order.size(), 3, 0, "Dlog distinct order count");
    poles.residue_sign = 1;
    near(dl.select_pole(poles).status == "no_candidate", 1, 0, "Dlog sign filter");
}
static void thermal() {
    auto square = heisenberg(2);
    auto q = spin_observable(square, Vec3::UnitZ());
    auto r = high_temperature(square, q, 5);
    // Schmidt, Lohmann, Richter, PRB 84 104443, Appendix B, r=3/4, J2=0.
    coefficients(r.energy, {0, -3.L / 8, -3.L / 32, 7.L / 128, 25.L / 512});
    coefficients(r.heat_capacity, {0, 0, 3.L / 8, 3.L / 16, -21.L / 128, -25.L / 128});
    coefficients(r.susceptibility, {0, 1.L / 4, -1.L / 4, 1.L / 8, -1.L / 24});
    auto x = spin_observable(square, Vec3::UnitX());
    x.name = "X";
    q.name = "Z";
    auto xz = spin_observable(square, Vec3(1, 0, 1));
    xz.name = "X+Z";
    auto tensor = thermal_response(square, {q, x, xz}, 5);
    if (tensor.names != std::vector<std::string>{"Z", "X", "X+Z"})
        throw std::runtime_error("lost thermal channel order");
    for (std::size_t k = 0; k < r.susceptibility.c.size(); ++k) {
        near(tensor.susceptibilities[1][0].c[k], 0, 1e-13L, "isotropic off-diagonal");
        near(tensor.susceptibilities[0][2].c[k], r.susceptibility.c[k], 1e-13L,
             "mixed derivative normalization");
        near(tensor.susceptibilities[2][2].c[k], 2 * r.susceptibility.c[k], 1e-13L,
             "diagonal derivative normalization");
    }
    auto chain = heisenberg(1);
    auto c = high_temperature(chain, spin_observable(chain, Vec3::UnitZ()), 5);
    coefficients(c.heat_capacity, {0, 0, 3.L / 16, 3.L / 32, -15.L / 256, -15.L / 256});
    coefficients(c.susceptibility, {0, 1.L / 4, -1.L / 8, 0, 1.L / 96});
    auto spinone = heisenberg(2, 2);
    auto s = high_temperature(spinone, spin_observable(spinone, Vec3::UnitZ()), 3);
    coefficients(s.heat_capacity, {0, 0, 8.L / 3, 4.L / 3});
    coefficients(s.susceptibility, {0, 2.L / 3, -16.L / 9});
    Model local;
    local.atoms.resize(1);
    local.field << 2, 0, 0;
    auto l = high_temperature(local, spin_observable(local, Vec3::UnitZ()), 6);
    coefficients(l.energy, {0, -1, 0, 1.L / 3, 0, -2.L / 15});
    coefficients(l.susceptibility, {0, 1.L / 4, 0, -1.L / 12, 0, 1.L / 30});
    auto l16 = high_temperature(local, spin_observable(local, Vec3::UnitZ()), 16);
    // H=-sigma_x: e=-tanh(beta), chi_z=tanh(beta)/4, independently known.
    coefficients(l16.energy,
                 {0, -1, 0, 1.L / 3, 0, -2.L / 15, 0, 17.L / 315, 0, -62.L / 2835, 0,
                  1382.L / 155925, 0, -21844.L / 6081075, 0, 929569.L / 638512875},
                 1e-14L);
    for (std::size_t n = 0; n < l16.energy.c.size(); ++n)
        near(l16.susceptibility.c[n], -l16.energy.c[n] / 4, 1e-14L,
             "sixteenth-order local transverse susceptibility");
    auto doubled = neel();
    auto n = high_temperature(doubled, {}, 3);
    for (std::size_t k = 0; k < n.energy.c.size(); ++k)
        near(n.energy.c[k] / 2, r.energy.c[k], 1e-11L, "unit-cell normalization");
    Model dimer;
    dimer.atoms.resize(2);
    Bond b;
    b.b = 1;
    b.exchange = Tensor::Identity();
    dimer.bonds = {b};
    auto dr = high_temperature(dimer, bond_observable(dimer, {0}, Tensor::Identity()), 4);
    for (std::size_t k = 0; k < dr.energy.c.size(); ++k)
        near(dr.energy.c[k], dr.expectation.c[k], 1e-12L, "bond source equals dimer energy");
}
static void thermal_sparse_assembly() {
    // The legacy full-matrix path supplies an independent assembly and sector check.
    Model m;
    m.atoms.resize(3);
    m.atoms[0].twice_spin = 2;
    m.atoms[2].twice_spin = 2;
    auto spin = spin_matrices(2);
    m.atoms[0].onsite = .13L * (spin[2] * spin[2]);
    for (auto [a, b] : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 0}}) {
        Bond bond;
        bond.a = a;
        bond.b = b;
        bond.exchange << .7L, .12L, -.08L, -.12L, .7L, .04L, .08L, .04L, 1.1L;
        m.bonds.push_back(bond);
    }
    Limits dense, sparse;
    dense.sector_blocks = false;
    dense.kernel_cache_bytes = 0;
    sparse.kernel_cache_bytes = 0;
    for (bool tilted : {false, true}) {
        m.field = tilted ? Vec3(.1L, .2L, .3L) : Vec3::Zero();
        auto q = spin_observable(m, tilted ? Vec3(.2L, .5L, -.1L) : Vec3::UnitZ(), {1, -.3L, .8L});
        auto a = high_temperature(m, q, 5, dense);
        auto b = high_temperature(m, q, 5, sparse);
        for (auto pair :
             {std::pair{&a.log_partition, &b.log_partition}, std::pair{&a.energy, &b.energy},
              std::pair{&a.expectation, &b.expectation},
              std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-12L,
                     "sparse mixed-spin thermal assembly");
    }
    auto square = heisenberg(2, 2);
    auto q = spin_observable(square, Vec3::UnitZ());
    auto a = high_temperature(square, q, 4, dense);
    auto b = high_temperature(square, q, 4, sparse);
    for (std::size_t n = 0; n < a.log_partition.c.size(); ++n)
        near(a.log_partition.c[n], b.log_partition.c[n], 1e-12L,
             "spin-one conserved thermal sectors");
    for (std::size_t n = 0; n < a.susceptibility.c.size(); ++n)
        near(a.susceptibility.c[n], b.susceptibility.c[n], 1e-12L,
             "spin-one conserved susceptibility sectors");
}
static void thermal_general_spin_bridges() {
    for (int twice_spin : {2, 4}) {
        Model m;
        m.atoms.resize(3);
        for (auto &atom : m.atoms)
            atom.twice_spin = twice_spin;
        for (auto [a, b] : {std::pair{0, 1}, std::pair{1, 2}}) {
            Bond bond;
            bond.a = a;
            bond.b = b;
            bond.exchange << .7L, .12L, -.08L, -.12L, .9L, .04L, .08L, .04L, 1.1L;
            m.bonds.push_back(bond);
        }
        Limits plain, pruned;
        plain.selection_rules = false;
        plain.kernel_cache_bytes = pruned.kernel_cache_bytes = 0;
        auto spin = spin_matrices(twice_spin);
        Real S = Real(twice_spin) / 2;
        Matrix quad =
            spin[2] * spin[2] - S * (S + 1) / 3 * Matrix::Identity(twice_spin + 1, twice_spin + 1);
        for (int source_kind = 0; source_kind < 3; ++source_kind) {
            auto q = spin_observable(m, Vec3(.2L, .5L, -.1L), {1, -.3L, .8L});
            if (source_kind == 1)
                for (auto &op : q.onsite)
                    op = quad;
            if (source_kind == 2) {
                q = spin_observable(m, Vec3::Zero());
                int d = twice_spin + 1;
                for (int a = 0; a < d; ++a)
                    for (int b = 0; b < d; ++b)
                        for (int c = 0; c < d; ++c)
                            for (int e = 0; e < d; ++e)
                                q.bonds[0](a + d * b, c + d * e) = quad(a, c) * quad(b, e);
            }
            auto raw = high_temperature(m, q, 6, plain);
            auto fast = high_temperature(m, q, 6, pruned);
            for (auto pair : {std::pair{&raw.log_partition, &fast.log_partition},
                              std::pair{&raw.energy, &fast.energy},
                              std::pair{&raw.expectation, &fast.expectation},
                              std::pair{&raw.susceptibility, &fast.susceptibility}})
                for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                    near(pair.first->c[n], pair.second->c[n], 1e-10L,
                         "general-spin thermal bridge pruning and bond fallback");
        }
        // Exercise evaluation-time bridge pruning independently of the stronger
        // prefix bound, which may remove this whole support before evaluation.
        Limits bridge_only = pruned;
        bridge_only.thermal_leaf_components = false;
        auto low_order = high_temperature(m, {}, 3, bridge_only);
        near(low_order.clusters_pruned > 0, 1, 0, "general-spin bridge pruning active");
    }
}
static void thermal_graph_reuse() {
    auto compare = [](const ThermalResult &a, const ThermalResult &b) {
        for (auto pair :
             {std::pair{&a.log_partition, &b.log_partition}, std::pair{&a.energy, &b.energy},
              std::pair{&a.expectation, &b.expectation},
              std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-10L,
                     "thermal colored graph vs independent matrix/subset path");
    };
    Limits graph, matrix, direct;
    graph.max_states = matrix.max_states = direct.max_states = 729;
    matrix.thermal_graphs = false;
    direct.kernel_cache_bytes = 0;
    direct.thermal_connected_subsets = false;
    direct.thermal_exact_zeros = false;
    direct.thermal_compensated_sums = false;
    direct.thermal_half_powers = false;
    direct.thermal_sparse_weights = false;
    for (int twice_spin : {1, 2}) {
        auto m = heisenberg(2, twice_spin);
        auto q = spin_observable(m, Vec3::UnitZ());
        auto g = high_temperature(m, q, 6, graph);
        compare(g, high_temperature(m, q, 6, matrix));
        compare(g, high_temperature(m, q, 6, direct));
        near(g.cache.hits > 0, 1, 0, "thermal graph weights reused");
    }
    Model m;
    m.atoms.resize(3);
    m.atoms[0].twice_spin = 2;
    m.atoms[2].twice_spin = 2;
    m.atoms[1].g(0, 2) = .2L;
    m.field << .17L, -.23L, .31L;
    auto spin = spin_matrices(2);
    m.atoms[0].onsite = .13L * (spin[2] * spin[2]);
    for (auto [a, b] : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 0}}) {
        Bond bond;
        bond.a = a;
        bond.b = b;
        bond.exchange << .7L, .12L, -.08L, -.12L, .9L, .04L, .08L, .04L, 1.1L;
        m.bonds.push_back(bond);
    }
    for (int kind = 0; kind < 3; ++kind) {
        auto q = kind == 0   ? Observable{}
                 : kind == 1 ? spin_observable(m, Vec3(.2L, .5L, -.1L), {1, -.3L, .8L})
                             : bond_observable(m, {0, 2}, m.bonds[0].exchange);
        compare(high_temperature(m, q, 5, graph), high_temperature(m, q, 5, direct));
    }
    auto square = heisenberg(2);
    square.bonds[0].exchange << .7L, .12L, -.08L, -.12L, .9L, .04L, .08L, .04L, 1.1L;
    square.bonds[1].exchange = square.bonds[0].exchange.transpose().eval();
    auto q = bond_observable(square, {0}, Tensor::Identity());
    compare(high_temperature(square, q, 5, graph), high_temperature(square, q, 5, direct));
}
static void thermal_sparse_weight_storage() {
    auto m = heisenberg(2);
    auto q = spin_observable(m, Vec3::UnitZ());
    const int modes = spglib_available() ? 3 : 1;
    for (int mode = 0; mode < modes; ++mode) {
        Limits dense, sparse;
        dense.thermal_sparse_weights = false;
        dense.use_symmetry = sparse.use_symmetry = mode != 0;
        dense.thermal_orbits = sparse.thermal_orbits = mode != 2;
        auto a = high_temperature(m, q, 6, dense);
        auto b = high_temperature(m, q, 6, sparse);
        near(a.log_partition.c == b.log_partition.c, 1, 0, "sparse weight exact energy");
        near(a.expectation.c == b.expectation.c, 1, 0, "sparse weight exact moment");
        near(a.susceptibility.c == b.susceptibility.c, 1, 0, "sparse weight exact response");
        near(a.stored_cluster_weights, a.cluster_orbits, 0, "dense map keeps all weights");
        near(a.omitted_zero_weights, 0, 0, "dense map omits none");
        near(b.stored_cluster_weights + b.omitted_zero_weights, b.cluster_orbits, 0,
             "sparse map preserves inventory accounting");
        if (mode == 0 || (mode == 1 && b.symmetry.operations > 1)) {
            near(b.sparse_weights, 1, 0, "sparse weight path enabled");
            near(b.omitted_zero_weights > 0, 1, 0, "exact zero weights omitted");
        } else {
            near(b.sparse_weights, 0, 0, "legacy representative lookup retains full map");
            near(b.omitted_zero_weights, 0, 0, "symmetry fallback keeps zero representatives");
        }
    }
}
static void thermal_leaf_component_bound() {
    for (int twice_spin : {1, 2}) {
        auto m = heisenberg(2, twice_spin);
        auto q = spin_observable(m, Vec3::UnitZ());
        Limits before, after;
        before.thermal_leaf_components = false;
        before.max_states = after.max_states = 729;
        auto a = high_temperature(m, q, 6, before);
        auto b = high_temperature(m, q, 6, after);
        near(b.cluster_orbits < a.cluster_orbits, 1, 0, "leaf geometry removes impossible prefixes");
        for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                          std::pair{&a.expectation, &b.expectation},
                          std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-12L,
                     "leaf geometry preserves spin-half and higher-spin traces");
    }
}
static void thermal_extended_order() {
    Model m;
    m.atoms.resize(1);
    m.field = Vec3(0, 0, 2);
    auto q = spin_observable(m, Vec3::UnitZ());
    auto result = high_temperature(m, q, 32);
    // Independent partition function for H=-2Sz: Z/2=cosh(beta).
    Series partition(32, 1);
    Real inverse_factorial = 1;
    for (std::size_t n = 1; n <= 32; ++n) {
        inverse_factorial /= n;
        if (n % 2 == 0) partition.c[n] = inverse_factorial;
    }
    auto exact = logarithm(partition);
    exact.c[0] = std::log(2.L);
    for (std::size_t n = 0; n <= 32; ++n)
        near(result.log_partition.c[n], exact.c[n], 1e-18L,
             "thermal order32 isolated-spin exact partition function");
    bool rejected = false;
    try { high_temperature(m, q, 33); }
    catch (const std::invalid_argument &) { rejected = true; }
    near(rejected, 1, 0, "thermal cap remains explicit");
}
static void thermal_pendant_cycle_weight() {
    for (int length : {3, 4})
        for (int twice_spin : {1, 2}) {
            Model m;
            m.atoms.resize(length + 1);
            for (auto &a : m.atoms) a.twice_spin = twice_spin;
            for (int edge = 0; edge <= length; ++edge) {
                Bond b;
                b.a = edge == length ? 0 : edge;
                b.b = edge == length ? length : (edge + 1) % length;
                b.exchange << .3L + .1L * edge, .07L, -.11L,
                              .02L, .7L - .03L * edge, .13L,
                              -.08L, .09L, .5L + .04L * edge;
                m.bonds.push_back(b);
            }
            Limits direct, analytic;
            direct.thermal_pendant_cycle_weights = false;
            direct.max_states = analytic.max_states = 1000;
            const std::size_t order = length + 2;
            auto a = high_temperature(m, {}, order, direct);
            auto b = high_temperature(m, {}, order, analytic);
            near(a.pendant_cycle_embeddings, 0, 0, "pendant-cycle full matrix control");
            near(b.pendant_cycle_embeddings, 1, 0, "pendant-cycle analytic leading coefficient active");
            for (std::size_t n = 0; n <= order; ++n)
                near(a.log_partition.c[n], b.log_partition.c[n], 1e-13L,
                     "pendant-cycle leading weight against full finite matrix");
            auto higher = high_temperature(m, {}, order + 1, analytic);
            near(higher.pendant_cycle_embeddings, 0, 0,
                 "pendant-cycle beyond leading order retains general kernel");
        }
}
static void thermal_fixed_support() {
    // Exposed ends of the same instance count once. Two translates of
    // the same bond are distinct. Fixed roots do not carry a beta power.
    auto m = heisenberg(1);
    auto p = prepare_high_temperature(m, spin_observable(m, Vec3::UnitZ()));
    auto terms = thermal_metadata(p);
    const Instance edge{1, {}}, next{1, {1, 0, 0}}, left{0, {}}, right{0, {2, 0, 0}};
    auto check = [&](Cluster c, std::size_t first, std::size_t markers = 0) {
        near(thermal_reduced_minimum(p, c, terms, markers), first, 0, "fixed thermal support");
    };
    check({edge}, 2);
    check({edge, next}, 4);
    check({edge, next, left}, 4);
    check({edge, next, left}, 3, 1);
    check({edge, next, left, right}, 2, 2);
    check({left}, 0, 1);
    check({left}, 2);
    // Nonzero partial trace on just one end. Three states on the fast leg.
    Matrix q = Matrix::Zero(6, 6);
    q.diagonal() << 1, 0, -1, 1, 0, -1;
    near(thermal_traceless(q, 1, 3), 1, 0, "trace out first leg");
    near(thermal_traceless(q, 3, 2), 0, 0, "trace out second leg");
    q(0, 3) = Complex(0, 1);
    q(3, 0) = Complex(0, -1);
    near(thermal_traceless(q, 1, 3), 0, 0, "imaginary partial trace");
    // Rounded cancellation must not certify a structural zero.
    Matrix a = Matrix::Zero(3, 3);
    const Real big = std::ldexp(1.L, std::numeric_limits<Real>::digits + 4);
    a.diagonal() << big, -big, 1;
    near(thermal_traceless(a), 0, 0, "inexact trace cancellation");
    a.diagonal() << big, 0, -big;
    near(thermal_traceless(a), 1, 0, "exact trace cancellation");
}

static void thermal_sector_sums() {
    // Three scalar blocks. A normal left-to-right sum loses the middle state.
    const Real big = std::ldexp(3.L, std::numeric_limits<Real>::digits + 4);
    Model m;
    m.atoms.resize(1);
    m.atoms[0].twice_spin = 2;
    Matrix a = Matrix::Zero(3, 3);
    a.diagonal() << big, 1, -big;
    m.atoms[0].onsite = a;
    auto q = spin_observable(m, Vec3::UnitZ());
    q.onsite[0] = a;
    Limits l;
    l.selection_rules = false;
    l.thermal_exact_zeros = false; // isolate trace accumulation from cleanup
    for (bool half : {true, false}) {
        l.thermal_half_powers = half;
        for (bool scalar : {true, false}) {
            l.thermal_scalar_sources = scalar;
            const auto t = high_temperature(m, q, 2, l);
            near(t.energy.c[0], 1.L / 3, 1e-16L, "compensated energy trace");
            near(t.expectation.c[0], 1.L / 3, 1e-16L, "compensated source trace");
        }
        const auto t = thermal_response(m, {q}, 2, l);
        near(t.energy.c[0], 1.L / 3, 1e-16L, "compensated batch energy");
        near(t.expectations[0].c[0], 1.L / 3, 1e-16L, "compensated batch derivative");
    }
    thermal_detail::TraceCorrection<Complex> correction(0, true);
    std::vector<Complex> row(1);
    for (Complex x : {Complex(big, -big), Complex(1, 2), Complex(-big, big)})
        correction.add(row, 0, x);
    correction.finish(row);
    near(std::abs(row[0] - Complex(1, 2)), 0, 0, "complex trace components");
}

static void thermal_underflow_zero_guards() {
    const Real tiny = std::sqrt(std::numeric_limits<Real>::denorm_min()) / 4;
    if (tiny == 0) return;
    near(tiny > 0 && tiny * tiny == 0, 1, 0, "representable coefficient with underflowed square");
    Model isolated;
    isolated.atoms.resize(1);
    isolated.atoms[0].onsite = tiny * Matrix::Identity(2, 2);
    auto one = high_temperature(isolated, {}, 4);
    near(one.energy.c[0] / tiny, 1, 1e-18L, "tiny identity energy retained in thermal preparation");
    Model m;
    m.atoms.resize(4);
    for (auto [a, b] : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 0}, std::pair{0, 3}}) {
        Bond bond;
        bond.a = a; bond.b = b; bond.exchange = Tensor::Identity();
        m.bonds.push_back(bond);
    }
    auto q = bond_observable(m, {0, 1, 2, 3}, tiny * Tensor::Identity());
    auto result = high_temperature(m, q, 5);
    near(result.pendant_cycle_embeddings, 0, 0, "tiny nonzero bond probe excludes analytic pendant guard");
    for (std::size_t n = 0; n < result.energy.c.size(); ++n)
        near(result.expectation.c[n] / tiny, result.energy.c[n], 1e-13L,
             "tiny energy-proportional probe retains every representable linear response");
}
static void thermal_bicyclic_weight() {
    for (bool figure_eight : {false, true}) {
        Model m;
        m.atoms.resize(figure_eight ? 5 : 4);
        for (auto &a : m.atoms) a.twice_spin = 2;
        const std::vector<std::pair<int, int>> links = figure_eight
            ? std::vector<std::pair<int, int>>{{0,1},{1,2},{2,0},{0,3},{3,4},{4,0}}
            : std::vector<std::pair<int, int>>{{0,1},{0,2},{1,2},{0,3},{1,3}};
        for (auto [a, b] : links) {
            Bond bond; bond.a = a; bond.b = b;
            bond.exchange << .7L, .1L, -.05L, -.02L, .9L, .04L, .03L, -.08L, 1.1L;
            m.bonds.push_back(bond);
        }
        Limits direct, analytic;
        direct.thermal_bicyclic_weights = false;
        direct.max_states = analytic.max_states = 1000;
        auto a = high_temperature(m, {}, links.size(), direct);
        auto b = high_temperature(m, {}, links.size(), analytic);
        near(a.bicyclic_embeddings, 0, 0, "bicyclic direct finite-matrix control");
        near(b.bicyclic_embeddings, 1, 0, "leading bicyclic formula active");
        for (std::size_t n = 0; n < a.log_partition.c.size(); ++n)
            near(a.log_partition.c[n], b.log_partition.c[n], 1e-12L,
                 "leading bicyclic coefficient against independent finite recursion");
        Limits reduced = analytic;
        reduced.max_states = figure_eight ? 81 : 27;
        auto small = high_temperature(m, {}, links.size(), reduced);
        near(small.log_partition.c.back(), b.log_partition.c.back(), 0,
             "bicyclic formula avoids the largest Hilbert space");
        reduced.thermal_bicyclic_weights = false;
        bool rejected = false;
        try { high_temperature(m, {}, links.size(), reduced); }
        catch (const std::runtime_error &) { rejected = true; }
        near(rejected, 1, 0, "disabled bicyclic shortcut retains explicit state limit");
        auto higher = high_temperature(m, {}, links.size() + 1, analytic);
        near(higher.bicyclic_embeddings, 0, 0, "bicyclic beyond leading order uses general kernel");
    }
}
static void thermal_spin_reversal() {
    // Explicit orthonormal transformation, independent of the sparse shortcut.
    for (int n = 1; n <= 8; ++n) {
        Matrix seed = Matrix::Zero(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                seed(i, j) = Complex(Real((i + 2) * (j + 1)) / 32,
                                     Real(i * i - j * j) / 64);
        Matrix hermitian = (seed + seed.adjoint()).eval();
        Matrix h(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                h(i, j) = hermitian(i, j) + hermitian(n - 1 - i, n - 1 - j);
        Sparse sparse = h.sparseView();
        Model model;
        model.atoms.resize(1);
        model.atoms[0].twice_spin = n - 1;
        Prepared p;
        p.model = &model;
        Term term{-1, {{{}, 0}}, h, h};
        auto reversal = symmetry_detail::TraceAction::reversal(p, false);
        near(reversal.signs(term, h).even, 1, 0, "exact centrosymmetric guard");
        auto blocks = thermal_reversal_blocks(sparse);
        for (int sign = 0; sign < 2; ++sign) {
            const int reduced = (n + (sign == 0 ? 1 : 0)) / 2;
            Matrix u = Matrix::Zero(n, reduced);
            for (int col = 0; col < reduced; ++col) {
                if (col == n - 1 - col) u(col, col) = 1;
                else {
                    u(col, col) = 1 / std::sqrt(2.L);
                    u(n - 1 - col, col) = (sign == 0 ? 1 : -1) / std::sqrt(2.L);
                }
            }
            Matrix expected = u.adjoint() * h * u;
            near((Matrix(blocks[sign]) - expected).norm(), 0, 1e-16L,
                 "parity blocks against explicit orthonormal basis");
        }
    }
    Limits plain, fast;
    plain.thermal_spin_flip = false;
    plain.max_states = fast.max_states = 1024;
    auto compare = [&](const Model &m, const Observable &q, int order) {
        auto a = high_temperature(m, q, order, plain), b = high_temperature(m, q, order, fast);
        for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                          std::pair{&a.expectation, &b.expectation},
                          std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t k = 0; k < pair.first->c.size(); ++k)
                near(pair.first->c[k], pair.second->c[k], 1e-13L,
                     "spin reversal preserves all source moments");
        near(a.spin_flip_reused_embeddings + a.spin_flip_split_embeddings, 0, 0,
             "disabled reversal retains finite components");
        return std::pair{a, b};
    };
    auto [plain_chain, fast_chain] = compare(heisenberg(1, 2), {}, 6);
    near(fast_chain.spin_flip_reused_embeddings > 0, 1, 0, "paired thermal components reused");
    near(fast_chain.spin_flip_split_embeddings > 0, 1, 0, "self-mapped components split");
    near(fast_chain.largest_thermal_block < plain_chain.largest_thermal_block, 1, 0,
         "spin reversal lowers largest dense thermal block");
    Model onsite;
    onsite.atoms.resize(1); onsite.atoms[0].twice_spin = 2;
    auto spin = spin_matrices(2);
    onsite.atoms[0].onsite = spin[2] * spin[2] + .375L * spin[0];
    auto q = spin_observable(onsite, Vec3::UnitX());
    q.onsite[0] += (spin[2] * spin[2]).eval();
    auto [a, b] = compare(onsite, q, 8);
    near(b.spin_flip_split_embeddings, 1, 0, "noncommuting even probe retains parity split");
    auto odd = spin_observable(onsite, Vec3::UnitZ());
    auto [c, d] = compare(onsite, odd, 8);
    near(d.spin_flip_reused_embeddings + d.spin_flip_split_embeddings, 0, 0,
         "odd noncommuting probe excludes reversal reuse");
    const Real tiny = std::sqrt(std::numeric_limits<Real>::denorm_min()) / 4;
    if (tiny != 0) {
        Matrix tiny_odd = tiny * spin[2];
        auto p = prepare_high_temperature(onsite, odd);
        auto reversal = symmetry_detail::TraceAction::reversal(p, false);
        auto signs = reversal.signs(p.terms.front(), tiny_odd);
        near(signs.even, 0, 0, "underflowed squared norm cannot hide odd probe");
        near(signs.odd, 1, 0, "finite entries determine the source sign");
    }
}
static void thermal_trace_plan() {
    // A longitudinal field on B breaks both candidates. A cluster omitting
    // that term still obeys R. A source-free bond also allows block reuse.
    Model m;
    m.atoms.resize(2);
    m.atoms[0].field = Vec3::UnitX();
    m.atoms[1].field = std::ldexp(1.L, -90) * Vec3::UnitZ();
    m.bonds.push_back({0, 1, {}, Tensor::Identity()});
    auto p = prepare_high_temperature(m, spin_observable(m, Vec3::UnitZ()));
    Limits limits;
    thermal_detail::TracePlan plan(p, nullptr, limits);
    const Cluster bond{{2}}, a{{0}, {2}}, both{{0}, {1}, {2}};
    near(plan.scalar(bond).split_blocks, 1, 0, "absent source retains block splitting");
    near(plan.scalar(a).odd_trace, 1, 0, "unbroken subset has odd trace");
    near(plan.scalar(a).split_blocks, 0, 0, "odd source couples opposite blocks");
    near(plan.scalar(both).odd_trace, 0, 0, "tiny field forbids trace shortcut");
    near(plan.scalar(both).split_blocks, 0, 0, "tiny field forbids block splitting");
    // Changing the input after preparation must not affect the stored plan.
    p.terms[1].h.setZero();
    near(plan.scalar(both).odd_trace, 0, 0, "signs belong to the prepared model");
    thermal_detail::TracePlan unbroken(p, nullptr, limits);
    near(unbroken.forbidden.front(), 1, 0, "whole-model zero at preparation");
    near(unbroken.scalar(bond).split_blocks, 1, 0, "globally odd, absent on bond");

    // Use the existing dense action as an independent reference for
    // permutations with complex phases on unequal dimensions.
    SymmetryAction u;
    u.frame = {Matrix::Zero(2, 2), Matrix::Identity(3, 3)};
    u.frame[0](0, 1) = Complex(0, 1);
    u.frame[0](1, 0) = Complex(0, -1);
    u.frame[1](1, 1) = -1;
    const auto &term = p.terms[2];
    Matrix seed(6, 6);
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 6; ++i)
            seed(i, j) = Complex(i + j, i - j);
    for (bool anti : {false, true}) {
        u.anti = anti;
        if (anti)
            u.frame[0] = Matrix::Identity(2, 2);
        const auto action = symmetry_detail::TraceAction::exact(u).value();
        auto image = symmetry_detail::operate(seed, term.sites, u);
        const auto even = action.signs(term, seed + image);
        const auto odd = action.signs(term, seed - image);
        near(even.even && !even.odd, 1, 0, "exact action on even operator");
        near(odd.odd && !odd.even, 1, 0, "exact action on odd operator");
        const auto mixed = action.signs(term, seed);
        near(mixed.even || mixed.odd, 0, 0, "mixed operator is unclassified");
    }
    u.frame[0](1, 0) = std::ldexp(1.L, -90);
    near(symmetry_detail::TraceAction::exact(u).has_value(), 0, 0,
         "near permutation is not an exact certificate");
}

static void thermal_known_weight_prefixes() {
    Model path;
    path.atoms.resize(3);
    for (auto &atom : path.atoms) atom.twice_spin = 2;
    for (int i = 0; i < 2; ++i) {
        Bond bond; bond.a = i; bond.b = i + 1; bond.exchange = Tensor::Identity();
        path.bonds.push_back(bond);
    }
    auto prepared = prepare_high_temperature(path, {});
    Cluster support{{0, {}}, {1, {}}};
    near(thermal_minimum_order(prepared, support), 4, 0,
         "source-free two-bridge support needs four insertions");
    for (std::size_t n = 2; n <= 6; ++n)
        near(thermal_can_contribute(prepared, support, n), n >= 4, 0,
             "minimum-order bound agrees with retained pruning predicate");
    auto endpoint_probe = spin_observable(path, Vec3::UnitZ(), {1, 0, 1});
    auto with_probe = prepare_high_temperature(path, endpoint_probe);
    Cluster response;
    for (std::size_t i = 0; i < with_probe.terms.size(); ++i) response.push_back({int(i), {}});
    near(thermal_minimum_order(with_probe, response), 4, 0,
         "two endpoint insertions permit singly used bridges");
    path.atoms[0].onsite = spin_matrices(2)[0];
    auto onsite = prepare_high_temperature(path, {});
    Cluster bonds_only{{1, {}}, {2, {}}};
    near(thermal_minimum_order(onsite, bonds_only), 2, 0,
         "onsite Hamiltonian retains conservative generic bound");
    Limits raw, cleaned;
    raw.max_states = cleaned.max_states = 1024;
    raw.thermal_known_prefixes = false;
    raw.thermal_order_bound_zeros = false;
    raw.thermal_path_weights = false;
    raw.thermal_exact_zeros = false;
    raw.selection_rules = cleaned.selection_rules = false;
    auto compare = [&](const Model &m, const Observable &q, std::size_t order) {
        auto a = high_temperature(m, q, order, raw), b = high_temperature(m, q, order, cleaned);
        for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                          std::pair{&a.expectation, &b.expectation},
                          std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-12L,
                     "known prefix preserves finite coefficients at later orders");
        near(b.analytic_prefix_embeddings > 0, 1, 0, "known prefixes retained in general kernels");
        near(b.analytic_prefix_relative_residual <= 1e-9L, 1, 0,
             "prefix cancellation diagnostic retains original integrity threshold");
    };
    path.atoms[0].onsite.resize(0, 0);
    compare(path, endpoint_probe, 7);
    for (int twice_spin : {1, 2})
        for (int topology = 0; topology < 3; ++topology) {
            Model m;
            m.atoms.resize(topology == 2 ? 5 : 4);
            for (auto &atom : m.atoms) atom.twice_spin = twice_spin;
            std::vector<std::pair<int, int>> links = topology == 0
                ? std::vector<std::pair<int, int>>{{0,1},{1,2},{2,3},{3,0}}
                : topology == 1 ? std::vector<std::pair<int, int>>{{0,1},{1,2},{2,0},{0,3}}
                : std::vector<std::pair<int, int>>{{0,1},{1,2},{2,0},{0,3},{3,4},{4,0}};
            for (auto [a, b] : links) {
                Bond bond; bond.a = a; bond.b = b;
                bond.exchange << .5L, .125L, 0, -.0625L, .75L, .25L, 0, -.125L, 1;
                m.bonds.push_back(bond);
            }
            compare(m, {}, links.size() + 2);
        }
}
static void thermal_scalar_source() {
    Limits fast, plain;
    plain.thermal_scalar_sources = false;
    fast.max_states = plain.max_states = 729;
    auto compare = [&](const Model &m, const Observable &q) {
        auto a = high_temperature(m, q, 6, plain);
        auto b = high_temperature(m, q, 6, fast);
        for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                          std::pair{&a.expectation, &b.expectation},
                          std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-11L,
                     "scalar sector source vs full noncommuting recurrence");
    };
    for (int twice_spin : {1, 2}) {
        auto m = heisenberg(2, twice_spin);
        compare(m, spin_observable(m, Vec3::UnitZ()));
    }
    Model dimer;
    dimer.atoms.resize(2);
    dimer.atoms[0].twice_spin = 2;
    Bond bond;
    bond.b = 1;
    bond.exchange = Tensor::Identity();
    dimer.bonds = {bond};
    dimer.field = Vec3(0, 0, .3L);
    compare(dimer, spin_observable(dimer, Vec3::UnitZ()));
    // These sources are not constant in the Hamiltonian components and must
    // retain the full noncommuting source recurrence.
    compare(dimer, spin_observable(dimer, Vec3(.2L, .4L, .7L)));
    compare(dimer, spin_observable(dimer, Vec3::UnitZ(), {1, -.3L}));
}
static void shared_enumeration() {
    auto m = heisenberg(2);
    auto probe = spin_observable(m, Vec3::UnitZ());
    auto p = prepare_high_temperature(m, probe);
    Limits baseline;
    baseline.thermal_defer_sources = false;
    baseline.parallel_enumeration = false;
    EnumerationStats original;
    using Events = std::vector<std::pair<std::size_t, std::size_t>>;
    Events reference;
    auto serial = enumerate_clusters(p, 7, baseline, [&](auto n, auto k) {
        reference.emplace_back(n, k);
    }, false, false, nullptr, {}, {.stats = &original});
    near(!baseline.max_clusters && original.inventory_peak_bytes > 0, 1, 0,
         "count optional and measured inventory");
    for (bool defer : {false, true}) {
        Limits l;
#ifdef GLC_HAVE_OPENMP
        l.threads = 4;
#endif
        l.thermal_defer_sources = defer;
        l.max_clusters = serial.size();
        EnumerationStats data;
        Events events;
        auto result = enumerate_clusters(p, 7, l, [&](auto n, auto k) {
            events.emplace_back(n, k);
        }, false, false, nullptr, {}, {.stats = &data});
        near(result == serial && events == reference, 1, 0, "ordered thermal inventory");
        near(data.deferred_sources, defer, 0, "onsite scheduling decision");
        near(data.candidates < original.candidates, defer, 0, "fewer thermal extensions");
#ifdef GLC_HAVE_OPENMP
        near(data.workers > 1, 1, 0, "parallel frontier reached");
#endif
        auto by_memory = l;
        by_memory.max_clusters.reset();
        by_memory.max_support_workspace_bytes = data.inventory_peak_bytes;
        near(enumerate_clusters(p, 7, by_memory) == serial, 1, 0, "inclusive inventory budget");
        --by_memory.max_support_workspace_bytes;
        bool exhausted = false;
        try {
            enumerate_clusters(p, 7, by_memory);
        } catch (const std::length_error &e) {
            exhausted = std::string(e.what()).find("max_support_workspace_bytes") != std::string::npos;
        }
        near(exhausted, 1, 0, "shared byte limit before publication");
        l.max_clusters = serial.size() - 1;
        bool capped = false;
        try {
            enumerate_clusters(p, 7, l);
        } catch (const std::runtime_error &e) {
            capped = std::string(e.what()).find("max_clusters") != std::string::npos;
        }
        near(capped, 1, 0, "cluster limit counts unique representatives");
    }
    Limits l;
#ifdef GLC_HAVE_OPENMP
    l.threads = 3;
#endif
    EnumerationStats data;
    auto plain = enumerate_clusters(p, 7, l, {}, false, false, nullptr,
                                    [](const Cluster &) { return true; }, {.stats = &data});
    near(plain == serial && data.workers == 1 && !data.deferred_sources, 1, 0,
         "arbitrary filter keeps serial order and unrestricted parents");
    bool propagated = false;
    try {
        enumerate_clusters(p, 7, l, {}, false, false, nullptr, [](const Cluster &c) {
            if (c.size() == 6)
                throw std::runtime_error("injected filter failure");
            return true;
        }, {.concurrent_filter = true});
    } catch (const std::runtime_error &e) {
        propagated = std::string(e.what()) == "injected filter failure";
    }
    near(propagated, 1, 0, "worker filter exception propagates");
    // A general inventory can contain independent markers at the same site.
    // They can form a two-term cluster on their own. Keep the full route.
    p.terms.push_back(p.terms.front());
    auto full = enumerate_clusters(p, 4, baseline);
    auto fallback = enumerate_clusters(p, 4, l, {}, false, false, nullptr, {}, {.stats = &data});
    near(!data.deferred_sources && full == fallback, 1, 0, "coincident marker fallback");
}

static void thermal_power_product() {
    // Exercise both sides of the sparse multiplication threshold with
    // complex, non-Hermitian right factors, including a tiny nonzero column.
    for (int size : {8, 16, 31}) {
        Matrix left = Matrix::Zero(size, size), right = Matrix::Zero(size, size);
        for (int i = 0; i < size; ++i) {
            left(i, i) = 1;
            left((i + 1) % size, i) = Complex(.2L, -.3L);
            left((i + 2) % size, i) = Complex(-.7L, .1L);
            if (i % 3 != 0)
                right(i, 2) = Complex(i, .75L);
            right(i, 4) = Complex(.25L, i);
        }
        right(0, 0) = std::numeric_limits<Real>::min();
        const Sparse h = exact_sparse(left);
        Matrix result = Matrix::Ones(size, size);
        thermal_detail::advance_power(h, right, result);
        Matrix expected = h * right;
        near((result.array() == expected.array()).all(), 1, 0, "exact thermal sparse product");
        near(result(0, 0) == right(0, 0), 1, 0, "tiny thermal product retained");
    }
}
static void thermal_parallel() {
#ifdef GLC_HAVE_OPENMP
    for (bool symmetry : {false, spglib_available()}) {
        auto m = heisenberg(2, 2);
        auto q = spin_observable(m, Vec3::UnitZ());
        Limits one, many;
        one.max_states = many.max_states = 729;
        one.use_symmetry = many.use_symmetry = symmetry;
        many.threads = 3;
        auto a = high_temperature(m, q, 6, one);
        auto b = high_temperature(m, q, 6, many);
        near(a.log_partition.c == b.log_partition.c, 1, 0, "deterministic parallel thermal energy");
        near(a.expectation.c == b.expectation.c, 1, 0,
             "deterministic parallel thermal expectation");
        near(a.susceptibility.c == b.susceptibility.c, 1, 0,
             "deterministic parallel thermal susceptibility");
        near(b.worker_threads, 3, 0, "thermal worker count reported");
        many.max_states = 2;
        bool worker_error = false;
        try {
            high_temperature(m, q, 4, many);
        } catch (const std::runtime_error &) {
            worker_error = true;
        }
        near(worker_error, 1, 0, "thermal worker errors propagate");
    }
#endif
}
static void binary_reference_diagonal() {
    Model m;
    m.atoms.resize(2);
    m.field = Vec3(.17L, -.23L, .71L);
    Bond a;
    a.b = 1;
    a.exchange << -.7L, .13L, -.08L, -.04L, .31L, .19L, .07L, -.11L, -.83L;
    Bond b = a;
    b.a = 1;
    b.b = 0;
    b.displacement = {1, 0, 0};
    b.exchange *= .37L;
    m.bonds = {a, b};
    Reference ref;
    ref.kind = Reference::Kind::Ising;
    ref.axes = {Vec3::UnitZ(), Vec3::UnitX()};
    for (bool mixed : {false, true}) {
        m.atoms[0].twice_spin = mixed ? 2 : 1;
        auto prepared = prepare_zero_temperature(m, {}, ref);
        Basis basis(m, {{{}, 0}, {{}, 1}, {{1, 0, 0}, 0}, {{1, 0, 0}, 1}}, 100);
        // A spin-half support may still touch a higher-spin frozen neighbor.
        Basis half_only(m, {{{}, 1}}, 100);
        Site frozen_higher{{}, 0};
        for (bool outside : {false, true}) {
            auto fast =
                reference_energies(prepared, half_only, outside ? &frozen_higher : nullptr, true);
            auto direct =
                reference_energies(prepared, half_only, outside ? &frozen_higher : nullptr, false);
            for (std::size_t i = 0; i < fast.size(); ++i)
                near(fast[i], direct[i], 1e-15L, "binary support with higher-spin frozen neighbor");
        }
        Site frozen{{-1, 0, 0}, 1};
        for (bool outside : {false, true}) {
            auto fast = reference_energies(prepared, basis, outside ? &frozen : nullptr, true);
            auto direct = reference_energies(prepared, basis, outside ? &frozen : nullptr, false);
            for (std::size_t i = 0; i < fast.size(); ++i)
                near(fast[i], direct[i], 1e-15L, "binary diagonal recurrence and frozen boundary");
        }
    }
}
static void ising_corner_certificate() {
    // Every nonempty subset of two adjacent cells. Enumerate ALL physical
    // levels, independently of the compact two-level index and mask traversal.
    std::mt19937 rng(735281);
    std::vector<Site> line{{{}, 0}, {{}, 1}, {{1, 0, 0}, 0}, {{1, 0, 0}, 1}};
    int stable = 0, unstable = 0, tied = 0;
    for (int sample = 0; sample < 160; ++sample) {
        Model m;
        m.atoms.resize(2);
        for (auto &a : m.atoms)
            a.twice_spin = 1 + rng() % 5;
        auto draw = [&]() { return Real(int(rng() % 13) - 6) / 4; };
        auto add = [&](int a, int b, int shift) {
            Bond bond;
            bond.a = a;
            bond.b = b;
            bond.displacement = {shift, 0, 0};
            bond.exchange(2, 2) = draw();
            bond.exchange(1, 2) = draw();
            bond.exchange(0, 1) = draw();
            m.bonds.push_back(bond);
        };
        add(0, 1, 0);
        add(1, 0, 1);
        add(0, 0, 1);
        add(1, 1, -1);
        Reference ref;
        ref.kind = Reference::Kind::Ising;
        ref.axes = {Vec3::UnitZ(), Vec3::UnitZ()};
        ref.auxiliary_field = {draw(), draw()};
        auto full = prepare_zero_temperature(m, {}, ref);
        Model indexing;
        auto bounded = bounded_spin_sites(m, ref, 3, false, indexing);
        detail::IsingCorners capped(bounded, {}), ordinary(full, {});
        for (unsigned mask = 1; mask < 16; ++mask) {
            std::vector<Site> active;
            for (int k = 0; k < 4; ++k)
                if (mask & (1u << k))
                    active.push_back(line[k]);
            Basis basis(m, active, 1296);
            auto diagonal = reference_energies(full, basis, nullptr, false);
            Real gap = *std::min_element(diagonal.begin() + 1, diagonal.end());
            near(capped.certifies(active), gap > 0, 0, "signed physical corner proof");
            near(ordinary.certifies(active), gap > 0, 0, "signed full-level corner proof");
            stable += gap > 0;
            unstable += gap < 0;
            tied += gap == 0;
        }
    }
    near(stable > 0 && unstable > 0 && tied > 0, true, 0, "all corner decisions exercised");

    // An approximately accepted image must not hide a small reversed
    // gap. This also exercises the guard against a change of physical spin
    // when both truncated levels would have the same dimension.
    Model m;
    m.atoms.resize(2);
    for (auto &a : m.atoms)
        a.twice_spin = 6;
    Reference ref;
    ref.kind = Reference::Kind::Ising;
    ref.axes = {Vec3::UnitZ(), Vec3::UnitZ()};
    ref.auxiliary_field = {1.e-13L, -1.e-13L};
    Model idx;
    auto p = bounded_spin_sites(m, ref, 3, false, idx);
    SymmetryInfo sym;
    sym.operations.emplace_back().basis_map = {1, 0};
    near(detail::IsingCorners(p, {}).certifies({line[0]}), true, 0, "tiny isolated gap");
    near(detail::IsingCorners(p, sym).certifies({line[0]}), false, 0, "unsafe image gap");
    ref.auxiliary_field[1] = ref.auxiliary_field[0];
    p = bounded_spin_sites(m, ref, 3, false, idx);
    near(detail::IsingCorners(p, sym).certifies({line[0]}), true, 0, "exact image");
    p.onsite[0](1, 1) = p.onsite[0](0, 0);
    near(detail::IsingCorners(p, {}).certifies({line[0]}), false, 0, "assembled diagonal residual");
    m.atoms[1].twice_spin = 7;
    ref.auxiliary_field[1] *= 6.L / 7.L;
    p = bounded_spin_sites(m, ref, 3, false, idx);
    near(detail::IsingCorners(p, sym).certifies({line[0]}), false, 0, "unequal physical spins");
}

static void reference_diagonal_certificate() {
    // Compare retained-state costs with the independent full mixed-radix sum.
    auto compare = [](const Model &m, const Reference &ref, const std::vector<Site> &sites,
                      bool expected) {
        auto prepared = prepare_zero_temperature(m, {}, ref);
        Basis basis(m, sites, 1000);
        ReferenceDiagonal costs(prepared, basis);
        near(costs.certified, expected, 0, "reference certificate classification");
        auto direct = reference_energies(prepared, basis, nullptr, false);
        std::vector<int> states;
        for (int state = basis.size - 1; state >= 0; --state)
            states.push_back(state);
        const auto retained = costs.values(basis, states);
        Real maximum = 0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            near(retained[i], direct[states[i]], 1e-16L,
                 "retained reference diagonal agrees with full direct sum");
            maximum = std::max(maximum, direct[states[i]]);
            if (costs.certified && states[i])
                near(direct[states[i]] >= costs.lower_bound, 1, 0,
                     "certificate lower bound covers every nonvacuum state");
        }
        if (costs.certified)
            near(maximum <= costs.upper_bound, 1, 0, "certificate upper bound covers spectrum");
    };
    Reference ref;
    ref.kind = Reference::Kind::Ising;
    ref.axes = {Vec3::UnitZ()};
    for (int spin : {1, 2, 4}) {
        Model m = tfim(1);
        m.atoms[0].twice_spin = spin;
        for (Real hz : {0.L, .3L, -.1L}) {
            m.field[2] = hz;
            compare(m, ref, {{{}, 0}, {{1, 0, 0}, 0}}, hz >= 0);
        }
    }
    Model mixed;
    mixed.dimension = 1;
    mixed.atoms.resize(2);
    mixed.atoms[0].twice_spin = 2;
    mixed.atoms[1].twice_spin = 1;
    Bond bond;
    bond.b = 1;
    bond.exchange(2, 2) = -1;
    Bond reversed = bond;
    reversed.a = 1;
    reversed.b = 0;
    reversed.displacement = {1, 0, 0};
    mixed.bonds = {bond, reversed};
    ref.axes = {Vec3::UnitZ(), Vec3::UnitZ()};
    compare(mixed, ref, {{{}, 1}}, true); // binary support, higher-spin exterior
    compare(mixed, ref, {{{}, 0}}, true); // mixed-radix support, reversed boundary
    compare(mixed, ref, {{{}, 0}, {{}, 1}, {{1, 0, 0}, 0}}, true);
    mixed.bonds.clear();
    mixed.field = Vec3::UnitZ();
    mixed.atoms[0].g *= 1e-16L;
    compare(mixed, ref, {{{}, 0}, {{}, 1}}, false); // tiny relative gap
    mixed.field.setZero();
    compare(mixed, ref, {{{}, 0}, {{}, 1}}, false); // hidden degeneracy
    mixed.field = -Vec3::UnitZ();
    compare(mixed, ref, {{{}, 0}, {{}, 1}}, false); // unstable vacuum
}
static void reference_observable_identity() {
    const int edge = std::numeric_limits<Real>::max_exponent - 2;
    near(reference_observable_coefficient(std::ldexp(1.L, edge), 6,
                                         -std::ldexp(1.L, -edge - 4)),
         5.L / 16, 0, "scaled observable product avoids intermediate overflow");
    Model m;
    m.atoms.resize(1);
    m.atoms[0].twice_spin = 2;
    m.atoms[0].onsite = Matrix::Zero(3, 3);
    m.atoms[0].onsite.diagonal() << 0, 3, 7;
    auto q = spin_observable(m, Vec3::Zero());
    q.onsite[0].diagonal() << 0, 1, (1.L / 3) * 7;
    near(affine_reference_observable(m, q).has_value(), 0, 0,
         "rounded product must not certify nonaffine observable");
    m.atoms[0].onsite.diagonal() << std::ldexp(1.L, -70), 1, 2;
    q.onsite[0].diagonal() << 0, 1, 2;
    near(affine_reference_observable(m, q).has_value(), 0, 0,
         "rounded diagonal differences must not certify nonaffinity");
    m.atoms[0].onsite.diagonal() << 0, 3, 6;
    near(*affine_reference_observable(m, q), 1.L / 3, 0,
         "exact rational common slope is accepted");
    m.atoms[0].onsite(0, 1) = std::ldexp(1.L, -43);
    q.onsite[0] = -m.atoms[0].onsite;
    near(affine_reference_observable(m, q).has_value(), 0, 0,
         "approximately Hermitian inputs retain full observable recursion");
    m.atoms[0].onsite(0, 1) = 0;
    const int extreme = std::numeric_limits<Real>::max_exponent * 3 / 4;
    m.atoms[0].onsite.diagonal() << 0, std::ldexp(1.L, extreme), std::ldexp(2.L, extreme);
    q.onsite[0].diagonal() << 0, std::ldexp(1.L, -extreme), std::ldexp(2.L, -extreme);
    near(affine_reference_observable(m, q).has_value(), 0, 0,
         "underflowed affine factor retains full observable recursion");
    m.atoms[0].onsite.diagonal() << 0, 3, 6;
    q.onsite[0] = 5 * Matrix::Identity(3, 3);
    near(*affine_reference_observable(m, q), 0, 0, "constant observable slope");

    m.atoms.resize(2);
    m.atoms[1].twice_spin = 1;
    m.atoms[0].onsite = Matrix::Identity(3, 3) / 16;
    m.field = Vec3(.375L, -.25L, 1.25L);
    m.atoms[0].g << 1.25L, .125L, 0, 0, .75L, .125L, 0, 0, 1;
    m.atoms[1].g << .75L, 0, .125L, .125L, 1.25L, 0, 0, 0, 1;
    Bond a;
    a.b = 1;
    a.exchange << .25L, .125L, -.0625L, -.125L, .375L, .0625L,
                  .0625L, -.125L, .5L;
    Bond b = a;
    b.a = 1;
    b.b = 0;
    b.displacement = {1, 0, 0};
    b.exchange *= .5L;
    m.bonds = {a, b};
    q = spin_observable(m, Vec3::Zero());
    for (std::size_t i = 0; i < m.atoms.size(); ++i) {
        const auto h = onsite_hamiltonian(m, i);
        q.onsite[i] = -.5L * h + Real(i + 1) / 8 * Matrix::Identity(h.rows(), h.cols());
    }
    near(*affine_reference_observable(m, q), -.5L, 0, "mixed-spin complete onsite identity");
    Limits fast, direct;
    fast.max_states = direct.max_states = 512;
    direct.reference_observable_identity = false;
    for (bool excitations : {false, true}) {
        auto x = zero_temperature(m, q, {}, 3, fast, excitations);
        auto y = zero_temperature(m, q, {}, 3, direct, excitations);
        near(x.observable_from_reference_energy, 1, 0, "reference identity reported");
        near(y.observable_from_reference_energy, 0, 0, "direct observable comparison mode");
        for (std::size_t n = 0; n <= 3; ++n) {
            near(x.energy.c[n], y.energy.c[n], 1e-15L, "identity preserves energy");
            near(x.expectation.c[n], y.expectation.c[n], 1e-15L,
                 "identity agrees with full normalized expectation");
        }
        near(x.hopping.size(), y.hopping.size(), 0, "identity preserves hopping support");
        for (const auto &[key, values] : x.hopping)
            for (std::size_t n = 0; n < values.size(); ++n)
                near(std::abs(values[n] - y.hopping.at(key)[n]), 0, 1e-15L,
                     "identity preserves hopping coefficients");
    }
    auto wrong = q;
    wrong.onsite[1] *= 2;
    near(affine_reference_observable(m, wrong).has_value(), 0, 0,
         "different sublattice slopes retain direct recursion");
    wrong = q;
    wrong.bonds[0](0, 0) = 1e-30L;
    near(affine_reference_observable(m, wrong).has_value(), 0, 0,
         "nonzero bond probe is never ignored");
    wrong = q;
    wrong.onsite[0](1, 1) += 1e-17L;
    near(affine_reference_observable(m, wrong).has_value(), 0, 0,
         "small nonaffinity is not rounded away");
}
static void entropy_continuation() {
    coefficients(power(Series{1, 1, 0, 0, 0}, .5L), {1, .5L, -.125L, .0625L, -5.L / 128});
    coefficients(reversion(Series{0, 1, 1, 0, 0, 0, 0}), {0, 1, -1, 2, -5, 14, -42});
    coefficients(compose(Series{1, 2, 3, 0}, Series{0, 1, 1, 0}), {1, 2, 5, 6});
    for (int alpha : {1, 2}) {
        Series logz = alpha == 1 ? Series{1, 0, .5L, 0, -1.L / 8, 0, 1.L / 16, 0, -5.L / 128}
                                : Series{1, 0, .25L, 1.L / 12, 0, -1.L / 48, -7.L / 576, 0, 11.L / 2304};
        for (Real shift : {0.L, 1.25L}) {
            logz.c[1] = -shift;
            auto entropy = entropy_energy_series(logz);
            near(entropy.order(), logz.order(), 0, "entropy transform preserves highest order");
            auto regularizer = entropy_regularizer(logz, shift - 1, alpha);
            for (std::size_t n = 0; n <= regularizer.order(); ++n)
                near(regularizer.c[n], n == 0 ? 1 : n == 1 ? -alpha : 0, 1e-14L,
                     "independent synthetic entropy regularizer is exactly linear");
            auto fit = entropy_pade(logz, shift - 1, alpha, 1, 0);
            for (Real y : {-.95L, -.8L, -.5L, -.1L, -.01L}) {
                const Real exact_s = alpha == 1 ? std::sqrt(1 - y * y)
                                               : std::cbrt((1 + y) * (1 + y) * (1 - 2 * y));
                const Real exact_t = alpha == 1 ? -exact_s / y
                                               : -std::cbrt((1 + y) * (1 - 2 * y) * (1 - 2 * y)) / (2 * y);
                const Real exact_c = alpha == 1 ? y * y * exact_s : 2 * y * y * exact_s;
                const auto point = fit.evaluate_energy(shift + y);
                near(point.entropy, exact_s, 1e-14L, "analytic entropy continuation");
                near(point.temperature, exact_t, 1e-12L, "analytic temperature continuation");
                near(point.heat_capacity, exact_c, 1e-14L, "analytic heat-capacity continuation");
                near(point.free_energy, shift + y - exact_t * exact_s, 1e-12L,
                     "analytic free-energy continuation");
            }
            near(fit.low_temperature_amplitude(), alpha == 1 ? 1 : 8.L / 3, 1e-14L,
                 "independent low-temperature amplitude");
            bool rejected = false;
            try { fit.evaluate_energy(shift); } catch (const std::domain_error &) { rejected = true; }
            near(rejected, 1, 0, "infinite-temperature endpoint is not finite T");
        }
    }
}
static void ground_vacuum_sector() {
    std::vector<Real> diagonal{0, 2, 3, 4, 5, 6};
    Matrix dense_v = Matrix::Zero(6, 6);
    for (auto [a, b] : {std::pair{0, 2}, std::pair{2, 5}, std::pair{1, 3}, std::pair{3, 4}}) {
        dense_v(a, b) = Complex(.3L, .07L * (a + 1));
        dense_v(b, a) = std::conj(dense_v(a, b));
    }
    for (bool general_probe : {false, true}) {
        Matrix dense_q = Matrix::Zero(6, 6);
        for (int a = 0; a < 6; ++a) {
            dense_q(a, a) = Real(a) / 7;
            for (int b = a + 1; b < 6; ++b)
                if (general_probe) {
                    dense_q(a, b) = Complex(.03L * (a + 1), -.02L * b);
                    dense_q(b, a) = std::conj(dense_q(a, b));
                }
        }
        Sparse v = dense_v.sparseView(), q = dense_q.sparseView();
        auto full = finite_ground(diagonal, v, q, 10, true, false);
        auto reduced = finite_ground(diagonal, v, q, 10, true, true);
        for (std::size_t n = 0; n <= 10; ++n) {
            near(full.first.c[n], reduced.first.c[n], 1e-15L, "vacuum sector ground energy");
            near(full.second.c[n], reduced.second.c[n], 1e-15L,
                 "vacuum sector preserves general observable");
        }
    }
}
static void thermal_real_arithmetic() {
    Limits real, complex;
    real.max_states = complex.max_states = 729;
    complex.thermal_real_arithmetic = false;
    complex.thermal_half_powers = false;
    for (int twice_spin : {1, 2}) {
        auto m = heisenberg(2, twice_spin);
        for (bool tilted : {false, true}) {
            if (tilted)
                m.field = Vec3(.1L, .2L, -.3L);
            auto q = spin_observable(m, tilted ? Vec3(.2L, .5L, .3L) : Vec3::UnitZ());
            const int order = tilted ? 4 : 6;
            auto a = high_temperature(m, q, order, real);
            auto b = high_temperature(m, q, order, complex);
            for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                              std::pair{&a.expectation, &b.expectation},
                              std::pair{&a.susceptibility, &b.susceptibility}})
                for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                    near(pair.first->c[n], pair.second->c[n], 1e-11L,
                         "real thermal arithmetic and complex fallback");
        }
    }
}
static void thermal_leading_path() {
    auto compare = [](const Model &model, const Observable &q, int order) {
        Limits fast, raw;
        fast.max_states = raw.max_states = 4096;
        raw.thermal_path_weights = false;
        auto a = high_temperature(model, q, order, raw);
        auto b = high_temperature(model, q, order, fast);
        for (auto pair : {std::pair{&a.log_partition, &b.log_partition},
                          std::pair{&a.expectation, &b.expectation},
                          std::pair{&a.susceptibility, &b.susceptibility}})
            for (std::size_t n = 0; n < pair.first->c.size(); ++n)
                near(pair.first->c[n], pair.second->c[n], 1e-11L,
                     "leading thermal path vs full linked trace calculation");
    };
    for (int twice_spin : {1, 2}) {
        auto chain = heisenberg(1, twice_spin);
        compare(chain, spin_observable(chain, Vec3::UnitZ()), twice_spin == 1 ? 10 : 6);
    }
    Model mixed;
    mixed.atoms.resize(3);
    mixed.atoms[1].twice_spin = 2;
    for (auto [a, b] : {std::pair{0, 1}, std::pair{2, 1}}) {
        Bond bond;
        bond.a = a;
        bond.b = b;
        bond.exchange << .7L, .12L, -.08L, -.12L, .9L, .04L, .08L, .04L, 1.1L;
        mixed.bonds.push_back(bond);
    }
    auto q = spin_observable(mixed, Vec3(.2L, -.5L, .3L), {1, 0, -.7L});
    compare(mixed, q, 4);
    compare(mixed, q, 5);
    for (auto &op : q.onsite)
        op.diagonal().array() += .37L;
    compare(mixed, q, 4);
    compare(mixed, q, 5);
    Model quadrupoles;
    quadrupoles.atoms.resize(2);
    for (auto &atom : quadrupoles.atoms)
        atom.twice_spin = 2;
    Bond qp;
    qp.b = 1;
    qp.exchange = Tensor::Identity();
    quadrupoles.bonds.push_back(qp);
    auto qq = spin_observable(quadrupoles, Vec3::UnitZ());
    for (auto &op : qq.onsite)
        op = (op * op - (2.L / 3) * Matrix::Identity(3, 3)).eval();
    compare(quadrupoles, qq, 4);
    Bond closing;
    closing.a = 2;
    closing.b = 0;
    closing.exchange << .3L, -.11L, .07L, .06L, .8L, -.03L, -.08L, .04L, 1.2L;
    mixed.bonds.push_back(closing);
    compare(mixed, {}, 3);
    compare(mixed, {}, 4);
    mixed.atoms.resize(4);
    mixed.atoms[3].twice_spin = 2;
    mixed.bonds.pop_back();
    closing.b = 3;
    mixed.bonds.push_back(closing);
    closing.a = 3;
    closing.b = 0;
    mixed.bonds.push_back(closing);
    compare(mixed, {}, 4);
    compare(mixed, {}, 5);
    mixed.bonds[0].exchange.row(2).setZero();
    compare(mixed, {}, 5);
}
static void ground() {
    auto chain = tfim(1);
    Reference high;
    auto r = zero_temperature(chain, spin_observable(chain, Vec3::UnitX()), high, 4, {}, true);
    coefficients(r.energy, {-1, 0, -1.L / 4, 0, -1.L / 64});
    coefficients(r.expectation, {.5L, 0, -1.L / 8, 0, -3.L / 128});
    coefficients(band_series(r, 0), {2, -2, 0, 0, 0});
    coefficients(band_series(r, .25), {2, 0, 1, 0, -1.L / 4});
    Reference ordered;
    ordered.kind = Reference::Kind::Ising;
    ordered.axes = {Vec3::UnitZ()};
    auto o = zero_temperature(chain, spin_observable(chain, Vec3::UnitZ()), ordered, 6);
    coefficients(o.energy, {-1, 0, -1.L / 4, 0, -1.L / 64, 0, -1.L / 256});
    coefficients(o.expectation, {.5L, 0, -1.L / 16, 0, -7.L / 256, 0, -35.L / 2048});
    auto square = tfim(2);
    auto sr = zero_temperature(square, {}, high, 4, {}, true);
    coefficients(sr.energy, {-1, 0, -.5L, 0, -15.L / 32});
    Series gap(sr.energy.order());
    for (const auto &[key, c] : sr.hopping)
        for (std::size_t n = 0; n < c.size(); ++n)
            gap.c[n] += c[n].real();
    coefficients(gap, {2, -4, -2, -3, -9.L / 2});
    auto nm = neel();
    ordered.axes = {Vec3::UnitZ(), -Vec3::UnitZ()};
    auto nr =
        zero_temperature(nm, spin_observable(nm, Vec3::UnitZ(), {1, -1}), ordered, 2, {}, true);
    coefficients(.5L * nr.energy, {-.5L, 0, -1.L / 6});
    coefficients(.5L * nr.expectation, {.5L, 0, -1.L / 9});
    // Zheng, Oitmaa, Hamer PRB 71 184440 Table I, order lambda^2.
    for (auto e : excitation_bands(nm, nr, Vec3::Zero(), .1))
        near(e, 2 - 5.L / 3 * .01L, 1e-10L, "Neel gap at pi,pi");
    for (auto e : excitation_bands(nm, nr, Vec3(.5, .5, 0), .1))
        near(e, 2 + 1.L / 3 * .01L, 1e-10L, "Neel gap at pi,0");
}
static void compare_ground(const GroundResult &a, const GroundResult &b) {
    near(a.energy.order(), b.energy.order(), 0, "matching ground orders");
    for (std::size_t n = 0; n < a.energy.c.size(); ++n) {
        near(a.energy.c[n], b.energy.c[n], 1e-11L, "optimized energy");
        near(a.expectation.c[n], b.expectation.c[n], 1e-11L, "optimized observable");
    }
    std::set<HoppingKey> keys;
    for (const auto &[key, value] : a.hopping)
        keys.insert(key);
    for (const auto &[key, value] : b.hopping)
        keys.insert(key);
    for (const auto &key : keys)
        for (std::size_t n = 0; n < a.energy.c.size(); ++n) {
            Complex left = 0, right = 0;
            if (auto i = a.hopping.find(key); i != a.hopping.end())
                left = i->second[n];
            if (auto i = b.hopping.find(key); i != b.hopping.end())
                right = i->second[n];
            near(std::abs(left - right), 0, 1e-11L, "optimized hopping");
        }
}
static void reference_field_site_energy() {
    Model m = heisenberg(1, 3);
    m.field << 2, -3, 1;
    m.atoms.front().field = Vec3(.2L, .7L, -.5L);
    m.atoms.front().g(1, 2) = .22L;
    m.bonds.front().exchange(0, 2) = .3L;
    m.bonds.front().exchange(2, 1) = -.1L;
    Reference ref;
    ref.fields = {Vec3(.1L, -.3L, 1.3L)};
    Limits automatic;
    auto energy = zero_temperature(m, {}, ref, 4, automatic, false);
    near(energy.used_sites, 1, 0, "reference field defaults to site energy");
    near(energy.indexed_levels.at(0), 2, 0, "reference field uses bounded levels");
    auto interactions = automatic;
    interactions.automatic_reference_field_sites = false;
    auto control = zero_temperature(m, {}, ref, 4, interactions, false);
    near(control.used_sites, 0, 0, "reference field forced interaction clusters");
    compare_ground(energy, control);
    auto unrestricted = automatic;
    unrestricted.automatic_site_levels = false;
    compare_ground(energy, zero_temperature(m, {}, ref, 4, unrestricted, false));
    // A site override replaces the uniform field before multiplication by g.
    m.field = *m.atoms.front().field;
    m.atoms.front().field.reset();
    compare_ground(energy, zero_temperature(m, {}, ref, 4, interactions, false));
}
static void wide_product_addresses() {
    auto m = heisenberg(1);
    m.field[2] = 2;
    m.bonds[0].exchange(2, 2) = -1;
    Reference ref;
    ref.kind = Reference::Kind::Ising;
    ref.axes = {Vec3::UnitZ()};
    auto p = prepare_zero_temperature(m, {}, ref);
    std::vector<Site> line;
    for (int i = 0; i < 62; ++i)
        line.push_back({{i, 0, 0}, 0});
    product_layout binary(m, line, {});
    near(binary.size == (product_id{1} << 62), true, 0, "last binary product");
    const auto high = binary.strides.back();
    auto cost = ReferenceDiagonal(p, binary).values(
        binary, std::vector<product_id>{0, 1, high, high + 1, high + high / 2});
    near(cost[0], 0, 0, "binary vacuum");
    near(cost[1], 3, 0, "binary single");
    near(cost[2], 3, 0, "high binary single");
    near(cost[3], 6, 0, "high binary spectators");
    near(cost[4], 5, 0, "high binary neighbours");
    bool refused = false;
    try {
        Basis dense(m, line, Limits{});
    } catch (const std::overflow_error &) {
        refused = true;
    }
    near(refused, true, 0, "full basis retains its row limit");
    line.push_back({{62, 0, 0}, 0});
    refused = false;
    try {
        product_layout too_large(m, line, {});
    } catch (const std::overflow_error &) {
        refused = true;
    }
    near(refused, true, 0, "product size must fit signed 64 bits");

    // Unequal radices. At the last site even the first step exceeds 32 bits.
    line.resize(18);
    m.atoms[0].twice_spin = 3;
    m.atoms.push_back(m.atoms[0]);
    m.atoms[1].twice_spin = 5;
    for (int i = 1; i < 18; i += 2)
        line[i].basis = 1;
    product_layout mixed(m, line, {});
    product_id addr = 0;
    for (int i = 0; i < 18; ++i)
        addr += (mixed.dims[i] - 1) * mixed.strides[i];
    near(addr == mixed.size - 1, true, 0, "last mixed-radix address");
    const auto drop = -5 * mixed.strides.back() - 3 * mixed.strides[0];
    near(drop < -(product_id{1} << 32), true, 0, "wide negative offset");
    for (int i = 0; i < 18; ++i)
        near(mixed.digit(addr + drop, i), i == 0 || i == 17 ? 0 : mixed.dims[i] - 1,
             0, "mixed-radix two-site update");

    // Only the final site has a resonance, at a level which is not visited.
    // Its first flip has the same low 32 bits as the vacuum.
    m.atoms[0].twice_spin = 15;
    line.resize(9);
    for (auto &site : line)
        site.basis = 0;
    line.back().basis = 1;
    product_layout layout(m, line, {});
    Prepared diag;
    for (int d : {16, 6}) {
        Matrix h = Matrix::Zero(d, d);
        for (int k = 0; k < d; ++k)
            h(k,k) = k;
        diag.onsite.push_back(h);
    }
    near(ReferenceDiagonal(diag, layout).certifies_sites(layout, true), 1, 0,
         "separated wide singles");
    diag.onsite.back()(5,5) = 1;
    auto resonant = ReferenceDiagonal(diag, layout);
    near(resonant.certifies_sites(layout, false), 1, 0, "resonance above stable vacuum");
    near(resonant.certifies_sites(layout, true), 0, 0, "hidden high-address resonance");
    diag.onsite.back()(5,5) = -1;
    near(ReferenceDiagonal(diag, layout).certifies_sites(layout, false), 0, 0,
         "hidden high-address instability");

    // A two-row wavefunction on non-adjacent product addresses. Q_0 Q_8
    // joins the vacuum and the pair, whereas each single flip leaves the
    // retained set. With gap two and coupling one the linear term is -1.
    site_rows rows;
    rows.labels = {0, layout.strides.back() + 1};
    rows.sparse = {{0, 0}, {rows.labels.back(), 1}};
    for (int d : {16, 6}) {
        Matrix q = Matrix::Zero(d, d);
        q(0, 1) = q(1, 0) = 1;
        diag.q_onsite.push_back(q);
    }
    Sparse pair(2, 2);
    pair.insert(0, 1) = 1;
    pair.insert(1, 0) = 1;
    pair.makeCompressed();
    std::vector<Vector> means;
    auto cov = finite_onsite_covariance(diag, layout, rows, {0, 2}, pair, 2, means);
    near(cov[1](0, 8).real(), -1, 1e-16L, "wide shifted covariance");
    near(cov[1](0, 1).real(), 0, 0, "distinct low-address covariance");
}

static void site_reference_certificate() {
    Reference z;
    z.kind = Reference::Kind::Ising;
    z.axes = {Vec3::UnitZ()};
    // On this chain both occupied boundary sites can minimize the boundary
    // costs at level 1, but the internal bond is cheapest at levels (2,2).
    // The bound touches the magnon even though the true spectrum is separated.
    Model chain = heisenberg(1, 2);
    chain.bonds[0].exchange.diagonal() = Vec3(-.4L, -.2L, -1);
    Basis two(chain, {{{}, 0}, {{1, 0, 0}, 0}}, 9);
    auto p = prepare_zero_temperature(chain, {}, z);
    ReferenceDiagonal costs(p, two);
    auto exact = reference_energies(p, two, nullptr, false);
    near(exact[1], 2, 1e-16L, "one flip with frozen boundary");
    for (int i : {2, 4, 5, 6, 7, 8})
        near(exact[i] > exact[1], 1, 0, "strict separation despite loose bound");
    near(costs.certifies_sites(two, false), 1, 0, "chain static bound");
    near(costs.certifies_sites(two, true), 0, 0, "incompatible minima must not certify");
    Limits sites;
    sites.site_clusters = true;
    sites.max_states = 4096;
    auto fallback = zero_temperature(chain, {}, z, 4, sites, true);
    near(fallback.full_reference_screens > 0, 1, 0, "inconclusive bounds trigger screening");
    near(fallback.certified_reference_clusters + fallback.full_reference_screens,
         fallback.batched_kernels, 0, "all graph evaluations accounted for");
    auto direct = sites;
    direct.compact_states = false;
    compare_ground(fallback, zero_temperature(chain, {}, z, 4, direct, true));
    auto strict = sites;
    strict.require_site_certificate = true;
    bool rejected = false;
    try {
        zero_temperature(chain, {}, z, 4, strict, true);
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("site reference certificate failed") !=
                   std::string::npos;
    }
    near(rejected, 1, 0, "required proof fails on inconclusive bounds");

    // The C++ API accepts preassembled physical matrices. Check both
    // the signed diagonal and a transverse entry outside the level index.
    auto large = chain;
    large.atoms[0].twice_spin = 5;
    auto q = spin_observable(large, Vec3::UnitZ());
    auto force = strict;
    force.site_level_bound = true;
    auto measured = zero_temperature(large, q, z, 4, force, false);
    near(measured.indexed_levels == std::vector<int>{2}, 1, 0, "bounded diagonal insertion");
    auto full = sites;
    full.automatic_site_levels = false;
    auto control = zero_temperature(large, q, z, 4, full, false);
    for (int n = 0; n <= 4; ++n)
        near(measured.expectation.c[n], control.expectation.c[n], 1e-14L, "full spin insertion");
    q.onsite[0](4, 5) = q.onsite[0](5, 4) = 1e-25L;
    rejected = false;
    try {
        zero_temperature(large, q, z, 4, force, false);
    } catch (const std::invalid_argument &e) {
        rejected = std::string(e.what()).find("diagonal observable") != std::string::npos;
    }
    near(rejected, 1, 0, "omitted transverse transition must disqualify the bound");

    // Ignoring the omitted (2S,2S) state would falsely certify this chain.
    chain.atoms[0].twice_spin = 100;
    strict.site_level_bound = true;
    rejected = false;
    try {
        zero_temperature(chain, {}, z, 3, strict, true);
    } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("site reference certificate failed") !=
                   std::string::npos;
    }
    near(rejected, 1, 0, "bound must include omitted fully reversed pairs");

    // A level-2 state on A can coincide with a level-1 state on B. The
    // absolute energy scale must not change which near resonances are rejected.
    Model mixed;
    mixed.atoms.resize(2);
    mixed.atoms[0].twice_spin = 2;
    z.axes.push_back(Vec3::UnitZ());
    Basis ab(mixed, {{{}, 0}, {{}, 1}}, 6);
    for (Real field : {1e-16L, 1.L, 1e16L}) {
        mixed.field = field * Vec3::UnitZ();
        for (Real shift : {-1e-5L, -1e-14L, 0.L, 1e-14L, .25L}) {
            mixed.atoms[1].g(2, 2) = 2 + shift;
            auto prepared = prepare_zero_temperature(mixed, {}, z);
            ReferenceDiagonal d(prepared, ab);
            near(d.certifies_sites(ab, false), 1, 0, "stable mixed-spin vacuum");
            near(d.certifies_sites(ab, true), shift == -1e-5L, 0,
                 "higher level versus unequal one-particle energies");
        }
    }

    // Cross-check every successful proof against a direct sum over the whole
    // spectrum, including negative terms, mixed dimensions and both bond orders.
    mixed.atoms[1].g(2, 2) = 1.1L;
    Bond forward, reverse;
    forward.b = 1;
    reverse.a = 1;
    reverse.displacement = {1, 0, 0};
    Basis four(mixed, {{{}, 0}, {{}, 1}, {{1, 0, 0}, 0}, {{1, 0, 0}, 1}}, 36);
    int certified = 0, inconclusive = 0;
    for (Real h : {-1.L, 0.L, .7L, 3.L, 12.L})
        for (Real j : {-1.L, .35L, 1.L})
            for (Real k : {-.8L, 0.L, .4L}) {
                mixed.field = h * Vec3::UnitZ();
                forward.exchange(2, 2) = j;
                reverse.exchange(2, 2) = k;
                mixed.bonds = {forward, reverse};
                auto prepared = prepare_zero_temperature(mixed, {}, z);
                ReferenceDiagonal d(prepared, four);
                const auto all = reference_energies(prepared, four, nullptr, false);
                for (bool excitation : {false, true}) {
                    if (!d.certifies_sites(four, excitation)) {
                        ++inconclusive;
                        continue;
                    }
                    ++certified;
                    Real highest = 0;
                    if (excitation)
                        for (int i : four.strides)
                            highest = std::max(highest, all[i]);
                    for (int i = 1; i < four.size; ++i) {
                        const bool single = std::find(four.strides.begin(), four.strides.end(), i)
                                            != four.strides.end();
                        near(all[i] > (single ? 0 : highest), 1, 0,
                             "certified mixed-spin reference agrees with exact spectrum");
                    }
                }
            }
    near(certified > 0 && inconclusive > 0, 1, 0, "mixed-spin proof and fallback exercised");
}
static void graph_color_exchange_symmetry() {
    std::size_t entries = 0;
    for (auto [j, k] : {std::pair{-0.7346030408261172, -0.6784971425208968},
                        std::pair{-0.6784971425208967, -0.7346030408261172}}) {
        auto m = heisenberg(2, 2);
        for (int axis = 0; axis < 2; ++axis) {
            m.bonds[axis].exchange = Real(j) * Tensor::Identity();
            m.bonds[axis].exchange(axis, axis) += Real(k);
        }
        Reference r;
        r.kind = Reference::Kind::Ising;
        r.axes = {Vec3::UnitX()};
        Limits cached;
        cached.site_clusters = true;
        cached.max_states = 243;
        auto result = zero_temperature(m, {}, r, 4, cached, true);
        Limits uncached = cached;
        uncached.kernel_cache_bytes = 0;
        auto direct = zero_temperature(m, {}, r, 4, uncached, true);
        compare_ground(result, direct);
        near(result.cache.hits > 0, 1, 0, "symmetric compass graph cache reused");
        if (entries)
            near(result.cache.entries, entries, 0,
                 "compass graph colors independent of angle roundoff");
        entries = result.cache.entries;
    }
}
static void optimizations() {
    Limits plain;
    plain.kernel_cache_bytes = 0;
    plain.selection_rules = false;
    plain.sector_blocks = false;
    plain.parity_bloch = false;
    auto chain = tfim(1);
    Reference field;
    auto q = spin_observable(chain, Vec3::UnitX());
    auto baseline = zero_temperature(chain, q, field, 4, plain, true);
    auto optimized = zero_temperature(chain, q, field, 4, {}, true);
    compare_ground(baseline, optimized);
    auto square = heisenberg(2);
    auto moment = spin_observable(square, Vec3::UnitZ());
    auto h0 = high_temperature(square, moment, 4, plain), h1 = high_temperature(square, moment, 4);
    for (std::size_t n = 0; n < h0.log_partition.c.size(); ++n)
        near(h0.log_partition.c[n], h1.log_partition.c[n], 1e-12L, "optimized trace");
    for (std::size_t n = 0; n < h0.susceptibility.c.size(); ++n)
        near(h0.susceptibility.c[n], h1.susceptibility.c[n], 1e-12L, "optimized response");
    near(h1.cache.hits > 0, 1, 0, "trace cache reused");
    Limits tiny;
    tiny.kernel_cache_bytes = 100;
    auto bounded = high_temperature(square, moment, 3, tiny);
    near(bounded.cache.bytes <= tiny.kernel_cache_bytes, 1, 0,
         "cache stays within accounted budget");
    Model triangle;
    triangle.atoms.resize(3);
    for (auto [a, b] : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 0}}) {
        Bond bond;
        bond.a = a;
        bond.b = b;
        bond.exchange << 1, .2, -.1, -.2, .7, .3, .1, .3, 1.4;
        triangle.bonds.push_back(bond);
    }
    for (bool field_present : {false, true}) {
        triangle.field = field_present ? Vec3(.1, .2, .3) : Vec3::Zero();
        auto tq = spin_observable(triangle, Vec3(.2, .3, .5));
        auto raw = high_temperature(triangle, tq, 6, plain);
        auto fast = high_temperature(triangle, tq, 6);
        for (std::size_t n = 0; n < raw.log_partition.c.size(); ++n)
            near(raw.log_partition.c[n], fast.log_partition.c[n], 1e-12L,
                 "frustrated DM trace pruning");
        for (std::size_t n = 0; n < raw.susceptibility.c.size(); ++n)
            near(raw.susceptibility.c[n], fast.susceptibility.c[n], 1e-12L,
                 "frustrated DM source pruning");
    }
    auto nm = neel();
    Reference ising;
    ising.kind = Reference::Kind::Ising;
    ising.axes = {Vec3::UnitZ(), -Vec3::UnitZ()};
    auto staggered = spin_observable(nm, Vec3::UnitZ(), {1, -1});
    auto n0 = zero_temperature(nm, staggered, ising, 2, plain, true),
         n1 = zero_temperature(nm, staggered, ising, 2, {}, true);
    compare_ground(n0, n1);
    auto n4 = zero_temperature(nm, staggered, ising, 4, {}, true);
    // Independently derived fourth-order RS coefficients; also match OHZ Table 5.1.
    coefficients(.5L * n4.energy, {-.5L, 0, -1.L / 6, 0, 1.L / 1080});
    coefficients(.5L * n4.expectation, {.5L, 0, -1.L / 9, 0, -4.L / 225});
    // Source-rounded fourth-order magnon coefficients, PRB 71 184440 Table I.
    for (auto e : excitation_bands(nm, n4, Vec3::Zero(), 1))
        near(e, 2 - 5.L / 3 + .3171296296L, 1e-9L, "fourth-order Neel pi,pi");
    for (auto e : excitation_bands(nm, n4, Vec3(.5, .5, 0), 1))
        near(e, 2 + 1.L / 3 - .09953703704L, 1e-9L, "fourth-order Neel pi,0");
    for (auto e : excitation_bands(nm, n4, Vec3(.5, 0, 0), 1))
        near(e, 2 + 1.L / 3 + .05324074074L, 1e-9L, "fourth-order Neel pi/2,pi/2");
    near(n4.clusters < 9528, 1, 0, "prefix bounds reduce cluster generation");
    if (spglib_available()) {
        auto info = infer_permutation_symmetries(prepare_high_temperature(square, moment));
        near(info.operations.size(), 8, 0, "square permutation group");
        near(info.rejected["translation_subspace"] > 0, 1, 0,
             "reject rotations out of periodic plane");
        Limits symmetric;
        symmetric.use_symmetry = true;
        auto hs = high_temperature(square, moment, 4, symmetric);
        for (std::size_t n = 0; n < h0.log_partition.c.size(); ++n)
            near(h0.log_partition.c[n], hs.log_partition.c[n], 1e-12L, "symmetry-reduced trace");
        for (std::size_t n = 0; n < h0.susceptibility.c.size(); ++n)
            near(h0.susceptibility.c[n], hs.susceptibility.c[n], 1e-12L,
                 "symmetry-reduced response");
        near(hs.symmetry.clusters_reused > 0, 1, 0, "symmetry reduces trace work");
        auto ns = zero_temperature(nm, staggered, ising, 4, symmetric, true);
        compare_ground(n4, ns);
        near(ns.symmetry.clusters_reused > 0, 1, 0, "symmetry reduces excitation work");
        auto reference_group =
            infer_permutation_symmetries(prepare_zero_temperature(nm, {}, ising));
        near(reference_group.rejected["reference_basis"] > 0, 1, 0,
             "reference-breaking translations rejected");
        for (const auto &op : reference_group.operations)
            near(op.basis_map[0], 0, 0, "Neel reference preserved");
        auto anis = square;
        anis.bonds[1].exchange *= 2;
        auto reduced = infer_permutation_symmetries(prepare_high_temperature(anis, {}));
        near(reduced.operations.size(), 4, 0, "bond anisotropy reduces group");
        near(reduced.rejected["exchange_tensor"] > 0, 1, 0, "tensor-breaking operations rejected");
        auto bondq = bond_observable(square, {0}, Tensor::Identity());
        auto source_group = infer_permutation_symmetries(prepare_high_temperature(square, bondq));
        near(source_group.operations.size(), 4, 0, "observable reduces group");
        near(source_group.rejected["observable"] > 0, 1, 0, "source-breaking operations rejected");
        Model alternating;
        alternating.atoms.resize(2);
        alternating.atoms[1].position << .5, 0, 0;
        alternating.atoms[1].g *= 2;
        auto ggroup = infer_permutation_symmetries(prepare_high_temperature(alternating, {}));
        near(ggroup.rejected["g_tensor"] > 0, 1, 0, "g-tensor-breaking translations rejected");
    }
}
static void new_backends() {
    Reference ordered;
    ordered.kind = Reference::Kind::Ising;
    ordered.axes = {Vec3::UnitZ()};
    auto model = tfim(2);
    model.field = Vec3(1, 0, 0);
    for (auto &b : model.bonds)
        b.exchange(2, 2) = -1;
    auto q = spin_observable(model, Vec3::UnitZ());
    Limits limits;
    limits.max_states = 65536;
    auto small = zero_temperature(model, q, ordered, 6);
    auto rectangles = ising_rectangles(model, q, ordered, 14, limits);
    for (std::size_t n = 0; n <= 6; ++n) {
        near(small.energy.c[n], rectangles.energy.c[n], 1e-13L, "rectangle versus clusters energy");
        near(small.expectation.c[n], rectangles.expectation.c[n], 1e-13L,
             "rectangle versus clusters moment");
    }
    // Dusuel et al. PRB81 064412 Eq27, exact conversion to S operators.
    coefficients(rectangles.energy,
                 {-.5L, 0, -1.L / 8, 0, -1.L / 384, 0, -1.L / 6144, 0, -181.L / 3538944, 0,
                  -1388129.L / 254803968000, 0, -67647506447.L / 25684239974400000.L, 0,
                  -707258321166713.L / 2588971389419520000000.L},
                 1e-16L);
    auto transverse =
        ising_rectangles(model, spin_observable(model, Vec3::UnitX()), ordered, 13, limits);
    for (std::size_t n = 0; n <= 13; ++n)
        near(transverse.expectation.c[n], -Real(n + 1) * rectangles.energy.c[n + 1], 1e-14L,
             "rectangle field derivative");
    Model compass = heisenberg(2);
    for (auto &b : compass.bonds)
        b.exchange = -Tensor::Identity();
    compass.bonds[0].exchange(0, 0) -= 1;
    compass.bonds[1].exchange(1, 1) -= 1;
    ordered.axes = {Vec3::UnitX()};
    auto cq = spin_observable(compass, Vec3::UnitX());
    Limits full;
    full.automatic_ising_sites = false;
    full.parity_bloch = false;
    auto direct = zero_temperature(compass, cq, ordered, 4, full, true);
    full.parity_bloch = true;
    auto fast = zero_temperature(compass, cq, ordered, 4, full, true);
    compare_ground(fast, zero_temperature(compass, cq, ordered, 4, {}, true));
    compare_ground(direct, fast);
    Limits sites;
    sites.site_clusters = true;
    sites.max_states = 512;
    sites.use_symmetry = spglib_available();
    auto induced = zero_temperature(compass, cq, ordered, 4, sites, true);
    compare_ground(direct, induced);
    near(induced.forbidden_weight_residual < 1e-12L, 1, 0, "induced-site cancellation bound");
    near(induced.cache.hits > 0, 1, 0, "graph isomorphism reuse");
    Limits reference_sites = sites;
    reference_sites.site_graphs = false;
    reference_sites.compact_states = false;
    compare_ground(induced, zero_temperature(compass, cq, ordered, 4, reference_sites, true));
    Limits uncached = sites;
    uncached.kernel_cache_bytes = 0;
    compare_ground(induced, zero_temperature(compass, cq, ordered, 4, uncached, true));
#ifdef GLC_HAVE_OPENMP
    Limits parallel = sites;
    parallel.threads = 3;
    auto threaded = zero_temperature(compass, cq, ordered, 4, parallel, true);
    compare_ground(induced, threaded);
    near(induced.energy.c == threaded.energy.c, 1, 0, "deterministic parallel energy");
    near(induced.hopping == threaded.hopping, 1, 0, "deterministic parallel hopping");
    parallel.max_states = 2;
    bool worker_error = false;
    try {
        zero_temperature(compass, cq, ordered, 3, parallel, true);
    } catch (const std::runtime_error &) {
        worker_error = true;
    }
    near(worker_error, 1, 0, "parallel worker errors propagate to caller");
#endif
    // Higher spins use the same support bound for pair-step perturbations.
    // Check independent interaction-cluster subtraction, uncached site solves,
    // and the exactly polarized Heisenberg ferromagnet.
    for (int twice_spin : {2, 4}) {
        Model higher = compass;
        higher.atoms[0].twice_spin = twice_spin;
        auto hq = spin_observable(higher, Vec3::UnitX());
        Limits generic;
        generic.max_states = 4096;
        Limits hs = sites;
        hs.max_states = 4096;
        compare_ground(zero_temperature(higher, hq, ordered, 2, generic, true),
                       zero_temperature(higher, hq, ordered, 2, hs, true));
        auto reference = hs;
        reference.site_graphs = false;
        reference.compact_states = false;
        compare_ground(zero_temperature(higher, hq, ordered, 3, reference, true),
                       zero_temperature(higher, hq, ordered, 3, hs, true));
        auto full_states = hs;
        full_states.compact_states = false;
        auto certified = zero_temperature(higher, {}, ordered, 4, hs, true);
        near(certified.certified_reference_clusters > 0 && certified.full_reference_screens == 0,
             1, 0, "every higher-spin compass graph certified");
        compare_ground(zero_temperature(higher, {}, ordered, 4, full_states, true), certified);
        auto screened = hs;
        screened.reference_certificate = false;
        auto explicit_scan = zero_temperature(higher, {}, ordered, 4, screened, true);
        near(explicit_scan.full_reference_screens, certified.batched_kernels, 0,
             "forced screening visits every graph");
        compare_ground(explicit_scan, certified);
        auto indexed = hs;
        indexed.site_level_bound = indexed.require_site_certificate = true;
        indexed.max_states = 1024; // 4^5, smaller than the spin-two 5^5
        compare_ground(certified, zero_temperature(higher, {}, ordered, 4, indexed, true));
        compare_ground(zero_temperature(higher, {}, ordered, 4, hs, false),
                       zero_temperature(higher, {}, ordered, 4, indexed, false));
        for (auto &bond : higher.bonds)
            bond.exchange = -Tensor::Identity();
        const Real spin = twice_spin / 2.L;
        auto ferro = zero_temperature(higher, hq, ordered, 3, hs, true);
        near(ferro.energy.c[0], -2 * spin * spin, 1e-12L, "higher-spin FM energy");
        near(ferro.expectation.c[0], spin, 1e-12L, "higher-spin FM moment");
        for (std::size_t n = 1; n <= 3; ++n) {
            near(ferro.energy.c[n], 0, 1e-12L, "higher-spin FM energy corrections");
            near(ferro.expectation.c[n], 0, 1e-12L, "higher-spin FM moment corrections");
        }
        for (const Vec3 k : {Vec3::Zero().eval(), Vec3(.5L, 0, 0), Vec3(.2L, .3L, 0)}) {
            const Real lambda = .37L;
            const Real exact = 4 * spin - 2 * spin * lambda *
                                              (std::cos(2 * std::acos(-1.L) * k[0]) +
                                               std::cos(2 * std::acos(-1.L) * k[1]));
            near(excitation_bands(higher, ferro, k, lambda)[0], exact, 1e-11L,
                 "higher-spin exact FM magnon");
        }
    }
    // Complex oriented bonds, unequal local gaps and nonuniform source weights
    // exercise all numerical graph colors, beyond the homogeneous compass case.
    Model colored;
    colored.atoms.resize(2);
    colored.atoms[1].position = Vec3(.5, 0, 0);
    colored.atoms[1].g(2, 2) = 1.4L;
    colored.field = Vec3(0, 0, 1.2L);
    Bond left;
    left.b = 1;
    left.exchange << -.7L, .08L, 0, -.04L, -.4L, 0, 0, 0, -1.L;
    Bond right;
    right.a = 1;
    right.displacement = {1, 0, 0};
    right.exchange << -.3L, -.02L, 0, .09L, -.5L, 0, 0, 0, -.8L;
    colored.bonds = {left, right};
    Reference zref;
    zref.kind = Reference::Kind::Ising;
    zref.axes = {Vec3::UnitZ(), Vec3::UnitZ()};
    Limits colored_limits = sites;
    colored_limits.use_symmetry = false;
    Limits colored_reference = reference_sites;
    colored_reference.use_symmetry = false;
    for (auto observable : {spin_observable(colored, Vec3::UnitZ(), {1, -.3L}),
                            bond_observable(colored, {0}, left.exchange)})
        compare_ground(zero_temperature(colored, observable, zref, 4, colored_reference, true),
                       zero_temperature(colored, observable, zref, 4, colored_limits, true));

    // Unequal local dimensions also test orientation reversal of graph colors.
    colored.atoms[0].twice_spin = 2;
    colored_limits.max_states = 4096;
    Limits mixed_generic;
    mixed_generic.max_states = 4096;
    for (auto observable : {spin_observable(colored, Vec3::UnitZ(), {1, -.3L}),
                            bond_observable(colored, {0}, left.exchange)})
        compare_ground(zero_temperature(colored, observable, zref, 2, mixed_generic, true),
                       zero_temperature(colored, observable, zref, 2, colored_limits, true));

    auto antiferro = neel();
    Reference neel_reference;
    neel_reference.kind = Reference::Kind::Ising;
    neel_reference.axes = {Vec3::UnitZ(), -Vec3::UnitZ()};
    auto staggered = spin_observable(antiferro, Vec3::UnitZ(), {1, -1});
    compare_ground(zero_temperature(antiferro, staggered, neel_reference, 2, {}, true),
                   zero_temperature(antiferro, staggered, neel_reference, 2, sites, true));
    // A triangle has odd transition cycles; compact storage must retain the
    // general (ungraded) Bloch path, including nonzero odd energy coefficients.
    Model cyclic;
    cyclic.atoms.resize(3);
    cyclic.field = Vec3(0, 0, 1);
    for (auto endpoints : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 0}}) {
        Bond edge;
        edge.a = endpoints.first;
        edge.b = endpoints.second;
        edge.exchange << -.5L, .07L, 0, -.02L, -.3L, 0, 0, 0, -1;
        cyclic.bonds.push_back(edge);
    }
    Reference cyclic_reference;
    cyclic_reference.kind = Reference::Kind::Ising;
    cyclic_reference.axes.assign(3, Vec3::UnitZ());
    auto cyclic_q = spin_observable(cyclic, Vec3::UnitZ(), {1, .7L, -.4L});
    auto cyclic_full = zero_temperature(cyclic, cyclic_q, cyclic_reference, 4, full, true);
    auto cyclic_fast =
        zero_temperature(cyclic, cyclic_q, cyclic_reference, 4, colored_limits, true);
    compare_ground(cyclic_full, cyclic_fast);
    near(std::abs(cyclic_fast.energy.c[3]) > 1e-7L, 1, 0,
         "odd cycles retain odd energy coefficients");
    // A four-spin finite problem whose one-particle state is resonant with
    // three flips at second order. Storage reduction must not hide the pole.
    Model resonant;
    resonant.atoms.resize(4);
    resonant.field = Vec3::UnitZ();
    resonant.atoms[0].g(2, 2) = 2;
    resonant.atoms[1].g(2, 2) = .5L;
    resonant.atoms[2].g(2, 2) = .5L;
    Bond hop;
    hop.b = 1;
    hop.exchange(0, 0) = hop.exchange(1, 1) = .2L;
    Bond diagonal;
    diagonal.a = 1;
    diagonal.b = 2;
    diagonal.exchange(2, 2) = -1;
    Bond pair;
    pair.a = 2;
    pair.b = 3;
    pair.exchange(0, 0) = .2L;
    pair.exchange(1, 1) = -.2L;
    resonant.bonds = {hop, diagonal, pair};
    Reference rr;
    rr.kind = Reference::Kind::Ising;
    rr.axes.assign(4, Vec3::UnitZ());
    auto rp = prepare_zero_temperature(resonant, {}, rr);
    Basis rb(resonant, {{{}, 0}, {{}, 1}, {{}, 2}, {{}, 3}}, 16);
    Cluster rc;
    for (std::size_t i = 0; i < rp.terms.size(); ++i)
        rc.push_back({int(i), {}});
    auto rd = reference_energies(rp, rb);
    auto rv = sparse_cluster_operator(rp, rc, rb);
    auto re = finite_ground(rd, rv, Sparse{}, 2, false).first;
    for (bool compact : {false, true}) {
        Limits rl;
        rl.compact_states = compact;
        bool rejected = false;
        try {
            finite_hopping(rb, rd, rv, re, 2, rl, HoppingMethod::projective);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        near(rejected, 1, 0, "compact storage preserves resonance diagnostics");
    }
    // An omitted state at distance two is degenerate with the vacuum.
    // Radius-one storage at order two must preserve the full-solver rejection.
    Model hidden_vacuum;
    hidden_vacuum.atoms.resize(2);
    for (auto &atom : hidden_vacuum.atoms)
        atom.twice_spin = 2;
    Bond hidden_pair;
    hidden_pair.b = 1;
    hidden_pair.exchange.diagonal() = Vec3(.2L, -.2L, -1.L);
    hidden_vacuum.bonds.push_back(hidden_pair);
    Reference hidden_reference;
    hidden_reference.kind = Reference::Kind::Ising;
    hidden_reference.axes.assign(2, Vec3::UnitZ());
    for (bool compact : {false, true}) {
        Limits hidden_limits;
        hidden_limits.site_clusters = true;
        hidden_limits.compact_states = compact;
        bool rejected = false;
        try {
            zero_temperature(hidden_vacuum, {}, hidden_reference, 2, hidden_limits, false);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        near(rejected, 1, 0, "matrix-free basis preserves hidden vacuum resonance");
    }
    // Exact FM Heisenberg vacuum and one-magnon dispersion.
    for (auto &b : compass.bonds)
        b.exchange = -Tensor::Identity();
    auto fm = zero_temperature(compass, cq, ordered, 4, {}, true);
    coefficients(fm.energy, {-.5L, 0, 0, 0, 0});
    coefficients(fm.expectation, {.5L, 0, 0, 0, 0});
    for (Vec3 k : {Vec3::Zero().eval(), Vec3(.3, .2, 0), Vec3(.5, .5, 0)}) {
        auto e = excitation_bands(compass, fm, k, 1);
        near(e[0],
             2 - std::cos(2 * std::numbers::pi_v<Real> * k[0]) -
                 std::cos(2 * std::numbers::pi_v<Real> * k[1]),
             1e-12L, "exact FM magnon");
    }
    // Independent exact diagonalization of a four-spin compass plaquette.
    for (Real angle : {Real(0), std::numbers::pi_v<Real> / 4}) {
        Model plaquette;
        plaquette.atoms.resize(4);
        Vec3 axis(std::cos(angle), std::sin(angle), 0);
        plaquette.field = .7L * axis;
        for (auto edge : {std::array<int, 3>{0, 1, 0}, {2, 3, 0}, {0, 2, 1}, {1, 3, 1}}) {
            Bond b;
            b.a = edge[0];
            b.b = edge[1];
            b.exchange = -Tensor::Identity();
            b.exchange(edge[2], edge[2]) -= 1;
            plaquette.bonds.push_back(b);
        }
        Reference reference;
        reference.kind = Reference::Kind::Ising;
        reference.axes.assign(4, axis);
        auto observable = spin_observable(plaquette, axis);
        auto expansion = zero_temperature(plaquette, observable, reference, 4, {}, true);
        auto prepared = prepare_zero_temperature(plaquette, observable, reference);
        Basis basis(plaquette, {{{}, 0}, {{}, 1}, {{}, 2}, {{}, 3}}, 16);
        auto diagonal = reference_energies(prepared, basis);
        Matrix h0 = Matrix::Zero(16, 16);
        for (int i = 0; i < 16; ++i)
            h0(i, i) = diagonal[i] + prepared.background_energy;
        Cluster all;
        for (std::size_t i = 0; i < prepared.terms.size(); ++i)
            all.push_back({int(i), {}});
        const Real lambda = .003L;
        Matrix h = h0 + lambda * cluster_operator(prepared, all, basis);
        Eigen::SelfAdjointEigenSolver<Matrix> exact(h);
        near(expansion.energy.evaluate(lambda), exact.eigenvalues()[0], 1e-11L,
             "compass plaquette ground versus ED");
        auto bands = excitation_bands(plaquette, expansion, Vec3::Zero(), lambda);
        for (std::size_t i = 0; i < bands.size(); ++i)
            near(bands[i], exact.eigenvalues()[i + 1] - exact.eigenvalues()[0], 1e-10L,
                 "compass plaquette bands versus ED");
    }
    Model kitaev;
    kitaev.dimension = 2;
    kitaev.atoms.resize(2);
    kitaev.field = Vec3(1, 1, 1).normalized();
    int axis_index = 0;
    for (Cell delta : {Cell{0, 0, 0}, Cell{-1, 0, 0}, Cell{0, -1, 0}}) {
        Bond b;
        b.b = 1;
        b.displacement = delta;
        b.exchange(axis_index, axis_index) = 1;
        kitaev.bonds.push_back(b);
        ++axis_index;
    }
    auto kr =
        zero_temperature(kitaev, spin_observable(kitaev, kitaev.field), Reference{}, 4, {}, true);
    coefficients(.5L * kr.energy, {-.5L, .125L, -1.L / 48, -1.L / 144, -.0022665895061689083L},
                 3e-12L);
    Series gap(4);
    for (std::size_t n = 0; n <= 4; ++n) {
        Matrix h = Matrix::Zero(2, 2);
        for (const auto &[key, c] : kr.hopping)
            h(key.a, key.b) += c[n];
        near((h - h.adjoint()).norm(), 0, 1e-12L, "Kitaev Gamma matrix Hermiticity");
        gap.c[n] = ((h(0, 0) + h(1, 1)) / 2.L - h(0, 1)).real();
        near(kr.expectation.c[n], (Real(n) - 1) * kr.energy.c[n], 1e-12L,
             "Kitaev magnetic field derivative");
    }
    coefficients(gap, {1, -1, 1.L / 12, 1.L / 24, .01003086419751L}, 3e-12L);
}
static void projective_additivity() {
    // Two internally interacting, complex, parity-breaking fragments. A plain
    // canonical P1 normalization fails this test even with exact subspaces.
    Model model;
    model.atoms.resize(4);
    auto pauli = spin_matrices(1);
    for (auto &op : pauli)
        op *= 2;
    constexpr std::size_t order = 6;
    struct Finite {
        Matrix h0, perturbation;
        Series energy;
        std::vector<Matrix> hopping, reference, transitions;
    };
    auto solve = [&](std::vector<Site> sites, bool blocks) {
        Basis basis(model, sites, 16);
        Matrix perturbation = Matrix::Zero(basis.size, basis.size);
        for (int fragment = 0; fragment < 2; ++fragment) {
            int a = 2 * fragment, b = a + 1;
            if (basis.index({{}, a}) < 0)
                continue;
            auto onsite = [&](int site, int axis, Real value) {
                perturbation += value * embed(basis, {{{}, site}}, pauli[axis]);
            };
            auto bond = [&](int left, int right, Real value) {
                Tensor exchange = Tensor::Zero();
                exchange(left, right) = value;
                perturbation +=
                    embed(basis, {{{}, a}, {{}, b}}, exchange_matrix(pauli, pauli, exchange));
            };
            if (fragment == 0) {
                onsite(a, 0, .19L);
                onsite(b, 1, .13L);
                bond(0, 2, .11L);
                bond(2, 1, -.07L);
                bond(0, 0, .09L);
            } else {
                onsite(a, 1, -.17L);
                onsite(b, 0, .08L);
                bond(1, 2, .12L);
                bond(2, 0, .05L);
                bond(1, 1, -.06L);
            }
        }
        std::vector<Real> diagonal(basis.size);
        Matrix h0 = Matrix::Zero(basis.size, basis.size);
        for (int i = 0; i < basis.size; ++i) {
            for (std::size_t a = 0; a < basis.sites.size(); ++a)
                diagonal[i] += (basis.sites[a].basis < 2 ? 2.L : 2.2L) * basis.digit(i, a);
            h0(i, i) = diagonal[i];
        }
        Sparse v = perturbation.sparseView(0.L, 0.L);
        auto energy = finite_ground(diagonal, v, Sparse{}, order, false).first;
        Limits limits;
        limits.sector_blocks = blocks;
        auto hopping = finite_hopping(basis, diagonal, v, energy, order, limits,
                                      HoppingMethod::projective);
        auto reference = finite_hopping(basis, diagonal, v, energy, order, limits,
                                        HoppingMethod::unitary);
        for (std::size_t a = 0; a < basis.sites.size(); ++a)
            hopping[0](a, a) = reference[0](a, a) = diagonal[basis.strides[a]];
        std::vector<Sparse> operators;
        for (int axis = 0; axis < 3; ++axis)
            for (auto site : basis.sites)
                operators.push_back(embed(basis, {site}, pauli[axis]).sparseView(0.L, 0.L));
        operators.push_back(Matrix(Matrix::Identity(basis.size, basis.size)).sparseView(0.L, 0.L));
        auto response = finite_response(basis, diagonal, v, energy, order, operators);
        for (std::size_t n = 0; n <= order; ++n)
            near((response.hopping[n] - hopping[n]).norm(), 0, 2e-15L,
                 "response uses same PCAT gauge");
        return Finite{h0, perturbation, energy, hopping, reference, response.transitions};
    };
    auto left = solve({{{}, 0}, {{}, 1}}, true);
    auto right = solve({{{}, 2}, {{}, 3}}, true);
    for (bool blocks : {false, true}) {
        auto both = solve({{{}, 0}, {{}, 1}, {{}, 2}, {{}, 3}}, blocks);
        for (std::size_t n = 0; n <= order; ++n) {
            Matrix expected = Matrix::Zero(4, 4);
            expected.topLeftCorner(2, 2) = left.hopping[n];
            expected.bottomRightCorner(2, 2) = right.hopping[n];
            near((both.hopping[n] - expected).norm(), 0, 2e-15L,
                 "projective disconnected fragment additivity");
            near((both.hopping[n] - both.hopping[n].adjoint()).norm(), 0, 2e-15L,
                 "projective coefficient Hermiticity");
            near(both.energy.c[n], left.energy.c[n] + right.energy.c[n], 2e-15L,
                 "disconnected dressed vacuum energy");
            Matrix expected_transition = Matrix::Zero(4, 13);
            for (int axis = 0; axis < 3; ++axis) {
                expected_transition.block(0, 4 * axis, 2, 2) =
                    left.transitions[n].block(0, 2 * axis, 2, 2);
                expected_transition.block(2, 4 * axis + 2, 2, 2) =
                    right.transitions[n].block(0, 2 * axis, 2, 2);
            }
            near((both.transitions[n] - expected_transition).norm(), 0, 2e-15L,
                 "complex probe disconnected additivity and identity cancellation");
        }
        for (const auto *problem : {&left, &right, &both}) {
            Real lambda = .04L;
            Matrix h = problem->hopping.back(), reference = problem->reference.back();
            for (std::size_t n = order; n-- > 0;) {
                h = lambda * h + problem->hopping[n];
                reference = lambda * reference + problem->reference[n];
            }
            Eigen::SelfAdjointEigenSolver<Matrix> pcat(h), unitary(reference);
            Eigen::SelfAdjointEigenSolver<Matrix> exact(problem->h0 +
                                                        lambda * problem->perturbation);
            for (int i = 0; i < h.rows(); ++i) {
                near(pcat.eigenvalues()[i], unitary.eigenvalues()[i], 1e-13L,
                     "projective versus unitary excitation spectrum");
                near(pcat.eigenvalues()[i], exact.eigenvalues()[i + 1] - exact.eigenvalues()[0],
                     1e-13L, "projective excitation versus exact diagonalization");
            }
        }
    }
}

static void projective_resonance() {
    // Single flip 2 and double flip (0,1) are degenerate. Onsite flipping
    // breaks parity; the diagonal 0--1 interaction prevents cancellation of
    // the two second-order paths through the 1--2 hopping perturbation.
    Model model;
    model.atoms.resize(3);
    Basis basis(model, {{{}, 0}, {{}, 1}, {{}, 2}}, 8);
    auto spin = spin_matrices(1);
    Tensor exchange = Tensor::Zero();
    exchange(0, 0) = exchange(1, 1) = .2L;
    Matrix dense = .2L * embed(basis, {{{}, 0}}, spin[0]) +
                   embed(basis, {{{}, 1}, {{}, 2}}, exchange_matrix(spin, spin, exchange));
    Sparse v = dense.sparseView(0.L, 0.L);
    std::vector<Real> diagonal(8);
    for (int i = 0; i < 8; ++i) {
        int a = basis.digit(i, 0), b = basis.digit(i, 1), c = basis.digit(i, 2);
        diagonal[i] = a + b + 2.3L * c + .3L * a * b;
    }
    auto ground = finite_ground(diagonal, v, Sparse{}, 2, false).first;
    for (bool blocks : {false, true}) {
        Limits limits;
        limits.sector_blocks = blocks;
        bool rejected = false;
        try {
            finite_hopping(basis, diagonal, v, ground, 2, limits, HoppingMethod::projective);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        near(rejected, 1, 0, "projective higher-order one-particle resonance");
    }
}

static void dynamics() {
    Model model;
    model.atoms.resize(2);
    model.atoms[1].position << .37L, 0, 0;
    model.atoms[1].g(2, 2) = 1.3L;
    model.field << .2L, .3L, 2;
    Bond bond;
    bond.b = 1;
    bond.exchange << .3L, .12L, .08L, -.1L, .4L, .07L, .05L, -.09L, .5L;
    model.bonds = {bond};
    auto compare_ed = [&](const Model &m, const Reference &reference,
                          const std::vector<Observable> &probes) {
        constexpr std::size_t order = 6;
        auto result = zero_temperature(m, {}, reference, order, {}, true, {}, probes);
        auto prepared = prepare_zero_temperature(m, {}, reference);
        Basis basis(m, {{{}, 0}, {{}, 1}}, 4);
        auto diagonal = reference_energies(prepared, basis);
        Matrix h0 = Matrix::Zero(4, 4);
        for (int i = 0; i < 4; ++i)
            h0(i, i) = diagonal[i];
        Cluster cluster;
        for (std::size_t i = 0; i < prepared.terms.size(); ++i)
            cluster.push_back({int(i), {}});
        Matrix v = sparse_cluster_operator(prepared, cluster, basis);
        Real lambda = .04L;
        Eigen::SelfAdjointEigenSolver<Matrix> exact(h0 + lambda * v);
        for (Real momentum : {0.L, .173L}) {
            auto spectrum = one_particle_spectrum(m, result, Vec3(momentum, 0, 0), lambda);
            std::vector<Vector> applied;
            for (const auto &probe : probes) {
                auto data = prepare_zero_temperature(m, probe, reference);
                Matrix q = Matrix::Zero(4, 4);
                for (int a = 0; a < 2; ++a)
                    q += std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * momentum *
                                                 m.atoms[a].position[0])) *
                         embed(basis, {{{}, a}}, data.q_onsite[a]) / std::sqrt(2.L);
                applied.push_back(q * exact.eigenvectors().col(0));
            }
            for (int band = 0; band < 2; ++band) {
                near(spectrum.energies[band],
                     exact.eigenvalues()[band + 1] - exact.eigenvalues()[0], 2e-11L,
                     "dynamical excitation energy versus ED");
                for (std::size_t a = 0; a < probes.size(); ++a)
                    for (std::size_t b = 0; b < probes.size(); ++b) {
                        auto left = exact.eigenvectors().col(band + 1).dot(applied[a]);
                        auto right = exact.eigenvectors().col(band + 1).dot(applied[b]);
                        near(std::abs(spectrum.band_tensors[band](a, b) - std::conj(left) * right),
                             0, 2e-11L, "complex spectral tensor versus ED");
                    }
            }
        }
        return result;
    };
    std::vector<Observable> probes{spin_observable(model, Vec3::UnitY()),
                                   spin_observable(model, Vec3::UnitZ(), {1, .6L}),
                                   spin_observable(model, Vec3(.3L, .7L, .2L), {}, true)};
    Reference reference;
    compare_ed(model, reference, probes);
    reference.kind = Reference::Kind::Ising;
    reference.axes.assign(2, Vec3::UnitZ());
    compare_ed(model, reference, probes);
    // Only site 0 has a perturbation. The local probe on the frozen site 1
    // still acquires an overlap correction through the diagonal Ising bond.
    model.atoms[1].g(0, 0) = model.atoms[1].g(1, 1) = 0;
    model.bonds[0].exchange.setZero();
    model.bonds[0].exchange(2, 2) = -.4L;
    auto spectator_probe = spin_observable(model, Vec3::UnitX(), {0, 1});
    auto spectator = compare_ed(model, reference, {spectator_probe});
    auto weights = one_particle_spectrum(model, spectator, Vec3::Zero(), .04L);
    near(std::abs(weights.total_tensor_series[2](0, 0)) > 1e-8L, 1, 0,
         "inactive Ising probe has nonzero dressed overlap correction");
    // Two perturbed leaves meet only at an unperturbed probe spin. The
    // spectator overlap is a product, so a fourth-order mixed contribution
    // survives even though the active Hamiltonian supports are disconnected.
    Model star;
    star.atoms.resize(3);
    star.field << .8L, .3L, 2;
    star.atoms[1].g(0, 0) = star.atoms[1].g(1, 1) = 0;
    for (int leaf : {0, 2}) {
        Bond edge;
        edge.a = leaf;
        edge.b = 1;
        edge.exchange(2, 2) = -1;
        star.bonds.push_back(edge);
    }
    Reference star_reference;
    star_reference.kind = Reference::Kind::Ising;
    star_reference.axes.assign(3, Vec3::UnitZ());
    auto center = spin_observable(star, Vec3::UnitX(), {0, 1, 0});
    auto joined = zero_temperature(star, {}, star_reference, 6, {}, true, {}, {center});
    auto star_data = prepare_zero_temperature(star, center, star_reference);
    Basis star_basis(star, {{{}, 0}, {{}, 1}, {{}, 2}}, 8);
    Cluster active;
    for (std::size_t t = 0; t < star_data.terms.size(); ++t)
        active.push_back({int(t), {}});
    auto star_diagonal = reference_energies(star_data, star_basis);
    auto star_v = sparse_cluster_operator(star_data, active, star_basis);
    auto star_e = finite_ground(star_diagonal, star_v, Sparse{}, 6, false).first;
    std::vector<Sparse> star_probes;
    for (auto site : star_basis.sites)
        star_probes.push_back(
            embed(star_basis, {site}, star_data.q_onsite[site.basis]).sparseView(0.L, 0.L));
    auto direct_response =
        finite_response(star_basis, star_diagonal, star_v, star_e, 6, star_probes);
    for (std::size_t n = 0; n <= 6; ++n) {
        Matrix embedded = Matrix::Zero(3, 3);
        for (const auto &[key, coefficient] : joined.transitions[0].amplitudes)
            embedded(key.a, key.b) += coefficient[n];
        near((embedded - direct_response.transitions[n]).norm(), 0, 1e-13L,
             "external probe joins disconnected fluctuation supports");
    }
    // Per-site normalization for a two-spin translation cell and a degenerate
    // one-particle manifold; only the sum over its bands is invariant.
    Model independent;
    independent.atoms.resize(2);
    independent.field = 2 * Vec3::UnitZ();
    auto local = spin_observable(independent, Vec3::UnitX());
    auto free = zero_temperature(independent, {}, Reference{}, 0, {}, true, {}, {local});
    auto free_spectrum = one_particle_spectrum(independent, free, Vec3::Zero(), 0);
    near(free_spectrum.total_tensor_series[0](0, 0).real(), .25L, 1e-15L,
         "spectral per-site normalization");
    near((free_spectrum.band_tensors[0] + free_spectrum.band_tensors[1])(0, 0).real(), .25L, 1e-15L,
         "degenerate spectral sum");
    // A spin-one local excitation has |<1|Sx|0>|^2=S/2.
    independent.atoms.resize(1);
    independent.atoms[0].twice_spin = 2;
    local = spin_observable(independent, Vec3::UnitX());
    auto spin_one = zero_temperature(independent, {}, Reference{}, 0, {}, true, {}, {local});
    near(one_particle_spectrum(independent, spin_one, Vec3::Zero(), 0).band_tensors[0](0, 0).real(),
         .5L, 1e-15L, "spin-one local spectral weight");
    // Site exchange must also transport the unequal probe weights.
    if (spglib_available()) {
        Model alternating;
        alternating.atoms.resize(2);
        alternating.atoms[1].position << .5L, 0, 0;
        alternating.field = 2 * Vec3::UnitZ();
        Bond first, second;
        first.b = 1;
        second.a = 1;
        second.displacement[0] = 1;
        first.exchange(0, 0) = second.exchange(0, 0) = -1;
        alternating.bonds = {first, second};
        auto unequal = spin_observable(alternating, Vec3::UnitX(), {1, 2});
        auto raw = zero_temperature(alternating, {}, Reference{}, 3, {}, true, {}, {unequal});
        Limits symmetric;
        symmetric.use_symmetry = true;
        auto reduced =
            zero_temperature(alternating, {}, Reference{}, 3, symmetric, true, {}, {unequal});
        for (Real q : {0.L, .173L, .5L}) {
            auto a = one_particle_spectrum(alternating, raw, Vec3(q, 0, 0), .2L);
            auto b = one_particle_spectrum(alternating, reduced, Vec3(q, 0, 0), .2L);
            for (std::size_t n = 0; n <= 3; ++n)
                near((a.total_tensor_series[n] - b.total_tensor_series[n]).norm(), 0, 1e-13L,
                     "nonuniform probe under sublattice exchange");
        }
    }
    // Probe-aware symmetry filtering and geometric site subtraction.
    auto compass = heisenberg(2);
    for (auto &b : compass.bonds)
        b.exchange = -Tensor::Identity();
    compass.bonds[0].exchange(0, 0) -= 1;
    compass.bonds[1].exchange(1, 1) -= 1;
    reference.axes = {Vec3::UnitX()};
    probes = {spin_observable(compass, Vec3::UnitY()), spin_observable(compass, Vec3::UnitZ())};
    auto terms = zero_temperature(compass, {}, reference, 3, {}, true, {}, probes);
    Limits sites;
    sites.site_clusters = true;
    sites.use_symmetry = spglib_available();
    auto induced = zero_temperature(compass, {}, reference, 3, sites, true, {}, probes);
    for (Vec3 k : {Vec3::Zero().eval(), Vec3(.5L, 0, 0), Vec3(.17L, .23L, 0)}) {
        auto a = one_particle_spectrum(compass, terms, k, .1L);
        auto b = one_particle_spectrum(compass, induced, k, .1L);
        for (std::size_t n = 0; n <= 3; ++n)
            near((a.total_tensor_series[n] - b.total_tensor_series[n]).norm(), 0, 1e-12L,
                 "site and term dynamical cluster subtraction");
    }
}

static void bond_dynamics() {
    // Independent finite-system eigensolvers check complex cross channels,
    // bond centers, and excitation-row phases, including bonds across cells.
    auto compare_ed = [](const Model &model, const Reference &reference,
                         const std::vector<Observable> &probes, std::vector<Site> support,
                         std::size_t order = 6) {
        Limits limits;
        limits.max_states = 256;
        auto result = zero_temperature(model, {}, reference, order, limits, true, {}, probes);
        auto p = prepare_zero_temperature(model, {}, reference);
        Basis basis(model, support, 256);
        auto diagonal = reference_energies(p, basis);
        Matrix h0 = Matrix::Zero(basis.size, basis.size);
        for (int i = 0; i < basis.size; ++i)
            h0(i, i) = diagonal[i];
        Cluster cluster;
        for (std::size_t t = 0; t < p.terms.size(); ++t)
            for (auto site : basis.sites)
                if (site.basis == p.terms[t].sites[0].basis) {
                    Cell origin = site.cell - p.terms[t].sites[0].cell;
                    bool internal = true;
                    for (auto endpoint : p.terms[t].sites)
                        internal &= basis.index({endpoint.cell + origin, endpoint.basis}) >= 0;
                    if (internal)
                        cluster.push_back({int(t), origin});
                }
        Matrix v = sparse_cluster_operator(p, cluster, basis);
        const Real lambda = .025L;
        Eigen::SelfAdjointEigenSolver<Matrix> exact(h0 + lambda * v);
        for (Real momentum : {0.L, .173L, .5L}) {
            Vec3 k(momentum, 0, 0);
            auto spectrum = one_particle_spectrum(model, result, k, lambda);
            std::vector<Vector> applied;
            for (const auto &probe : probes) {
                auto data = prepare_zero_temperature(model, probe, reference);
                Matrix q = Matrix::Zero(basis.size, basis.size);
                for (auto site : basis.sites) {
                    Vec3 position = model.atoms[site.basis].position;
                    for (int a = 0; a < 3; ++a)
                        position[a] += site.cell[a];
                    q += std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * k.dot(position))) *
                         embed(basis, {site}, data.q_onsite[site.basis]);
                }
                for (std::size_t b = 0; b < model.bonds.size(); ++b) {
                    const auto &bond = model.bonds[b];
                    for (auto left : basis.sites)
                        if (left.basis == bond.a) {
                            Site right{left.cell + bond.displacement, bond.b};
                            if (basis.index(right) < 0)
                                continue;
                            Vec3 center = (model.atoms[left.basis].position +
                                           model.atoms[right.basis].position) /
                                          2;
                            for (int a = 0; a < 3; ++a)
                                center[a] += Real(left.cell[a] + right.cell[a]) / 2;
                            q +=
                                std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * k.dot(center))) *
                                embed(basis, {left, right}, data.q_bonds[b]);
                        }
                }
                applied.push_back(q * exact.eigenvectors().col(0) /
                                  std::sqrt(Real(model.atoms.size())));
            }
            for (std::size_t band = 0; band < model.atoms.size(); ++band) {
                near(spectrum.energies[band],
                     exact.eigenvalues()[band + 1] - exact.eigenvalues()[0], 3e-11L,
                     "bond response excitation versus ED");
                for (std::size_t a = 0; a < probes.size(); ++a)
                    for (std::size_t b = 0; b < probes.size(); ++b) {
                        Complex left = exact.eigenvectors().col(band + 1).dot(applied[a]);
                        Complex right = exact.eigenvectors().col(band + 1).dot(applied[b]);
                        near(std::abs(spectrum.band_tensors[band](a, b) - std::conj(left) * right),
                             0, 3e-11L, "bond/local complex spectral tensor versus ED");
                    }
            }
        }
        return result;
    };
    Model model;
    model.atoms.resize(2);
    model.atoms[1].position << .37L, 0, 0;
    model.atoms[1].g(2, 2) = 1.3L;
    model.field << .2L, .3L, 2;
    Bond bond;
    bond.b = 1;
    bond.exchange << .3L, .12L, .08L, -.1L, .4L, .07L, .05L, -.09L, .5L;
    model.bonds = {bond};
    Tensor tensor = Tensor::Zero();
    tensor(0, 2) = 1;
    tensor(2, 1) = .7L;
    tensor(1, 0) = -.3L;
    auto probes_for = [&](const Model &m) {
        return std::vector<Observable>{spin_observable(m, Vec3::UnitY()),
                                       bond_observable(m, {0}, tensor),
                                       bond_observable(m, {0}, Tensor::Identity())};
    };
    auto probes = probes_for(model);
    compare_ed(model, Reference{}, probes, {{{}, 0}, {{}, 1}});
    Reference ising;
    ising.kind = Reference::Kind::Ising;
    ising.axes.assign(2, Vec3::UnitZ());
    compare_ed(model, ising, probes, {{{}, 0}, {{}, 1}});
    // Moving the second member into another cell must preserve its actual
    // separation and the bond midpoint used in mixed spin/bond tensors.
    model.bonds[0].displacement = {1, 0, 0};
    auto shifted = compare_ed(model, Reference{}, probes_for(model), {{{}, 0}, {{1, 0, 0}, 1}});
    // Reverse the bond orientation and transpose both Hamiltonian and probe tensors.
    auto reversed_model = model;
    auto &reversed_bond = reversed_model.bonds[0];
    std::swap(reversed_bond.a, reversed_bond.b);
    reversed_bond.displacement = Cell{} - reversed_bond.displacement;
    reversed_bond.exchange.transposeInPlace();
    auto reversed_probes = probes_for(reversed_model);
    reversed_probes[1] = bond_observable(reversed_model, {0}, tensor.transpose());
    auto reversed =
        compare_ed(reversed_model, Reference{}, reversed_probes, {{{}, 0}, {{1, 0, 0}, 1}});
    for (Real q : {0.L, .173L, .5L}) {
        auto a = one_particle_spectrum(model, shifted, Vec3(q, 0, 0), .1L);
        auto b = one_particle_spectrum(reversed_model, reversed, Vec3(q, 0, 0), .1L);
        for (std::size_t n = 0; n <= 6; ++n)
            near((a.total_tensor_series[n] - b.total_tensor_series[n]).norm(), 0, 1e-13L,
                 "bond orientation and translation covariance of tensor coefficients");
    }
    model.bonds[0].displacement = {};
    model.atoms[0].twice_spin = 2;
    compare_ed(model, Reference{}, probes_for(model), {{{}, 0}, {{}, 1}});

    // Two separately perturbed fragments meet only at the inserted bond probe.
    // Its root must connect both fragments, including mixed perturbation orders.
    Model star;
    star.atoms.resize(4);
    star.field << .2L, .13L, 2;
    for (int center : {0, 1}) {
        star.atoms[center].g(0, 0) = star.atoms[center].g(1, 1) = 0;
        star.atoms[center].g(2, 2) = 1 + .11L * center;
    }
    star.atoms[2].g(2, 2) = 1.19L;
    star.atoms[3].g(2, 2) = 1.31L;
    Bond root;
    root.b = 1;
    star.bonds.push_back(root);
    for (int center : {0, 1}) {
        Bond edge;
        edge.a = center;
        edge.b = center + 2;
        edge.exchange(2, 2) = -.4L;
        star.bonds.push_back(edge);
    }
    ising.axes.assign(4, Vec3::UnitZ());
    auto star_probe = bond_observable(star, {0}, tensor);
    compare_ed(star, ising, {star_probe, spin_observable(star, Vec3::UnitX())},
               {{{}, 0}, {{}, 1}, {{}, 2}, {{}, 3}});

    // A zero-Hamiltonian bond still defines a valid probe. For independent
    // spin halves, sum Sx_i Sz_(i+1) has one-particle weight 1/16 per site.
    Model free;
    free.atoms.resize(1);
    free.field = 2 * Vec3::UnitZ();
    Bond edge;
    edge.displacement[0] = 1;
    free.bonds = {edge};
    Tensor xz = Tensor::Zero();
    xz(0, 2) = 1;
    auto qbond = bond_observable(free, {0}, xz);
    auto result = zero_temperature(free, {}, Reference{}, 0, {}, true, {}, {qbond});
    for (Real q : {0.L, .173L, .5L})
        near(one_particle_spectrum(free, result, Vec3(q, 0, 0), 0)
                 .total_tensor_series[0](0, 0)
                 .real(),
             1.L / 16, 1e-15L, "independent-spin bond response normalization");
    // Bond observables can distinguish bond directions even when the
    // Hamiltonian is isotropic. The reported probe symmetry must respect this.
    if (spglib_available()) {
        auto square = heisenberg(2);
        square.field = 3 * Vec3::UnitZ();
        auto prepared = prepare_zero_temperature(square, {}, Reference{});
        auto info = infer_permutation_symmetries(prepared);
        auto original_count = info.operations.size();
        auto x_bonds = bond_observable(square, {0}, Tensor::Identity());
        restrict_to_local_probes(info, {prepare_zero_temperature(square, x_bonds, Reference{})},
                                 1e-12L);
        near(info.operations.size() < original_count, 1, 0,
             "directional bond probe restricts spatial symmetry");
    }
    // An identity on the bond has no vacuum-to-one-particle response.
    qbond.bonds[0] = Matrix::Identity(4, 4);
    result = zero_temperature(free, {}, Reference{}, 2, {}, true, {}, {qbond});
    for (const auto &[key, coefficients] : result.transitions[0].amplitudes)
        for (auto c : coefficients)
            near(std::abs(c), 0, 1e-15L, "bond identity has no inelastic response");
}

static void multilevel_excitations() {
    auto spin = spin_matrices(2);
    Model model;
    model.atoms.resize(2);
    for (auto &atom : model.atoms)
        atom.twice_spin = 2;
    model.atoms[0].onsite = 3 * spin[2] * spin[2];
    model.atoms[1].onsite = 3.2L * spin[2] * spin[2];
    model.atoms[1].position << .37L, 0, 0;
    model.atoms[1].g(2, 2) = 1.2L;
    model.field = .4L * Vec3::UnitZ();
    Bond bond;
    bond.b = 1;
    bond.exchange << .2L, .03L, .02L, -.04L, .17L, .01L, .015L, -.025L, .05L;
    model.bonds = {bond};
    auto compare = [&](const Model &m, const Reference &reference, const ExcitationSpace &space) {
        constexpr std::size_t order = 6;
        Limits limits;
        limits.max_states = 81;
        auto qx = spin_observable(m, Vec3::UnitX());
        auto qy = spin_observable(m, Vec3::UnitY(), {1, .7L});
        auto quadrupole = qx;
        for (auto &op : quadrupole.onsite)
            op = spin[0] * spin[0] - spin[1] * spin[1];
        Tensor tensor = Tensor::Zero();
        tensor(0, 2) = .6L;
        tensor(2, 1) = -.4L;
        auto qb = bond_observable(m, {0}, tensor);
        std::vector<Observable> probes{qx, qy, quadrupole, qb};
        auto result = zero_temperature(m, {}, reference, order, limits, true, {}, probes, space);
        auto prepared = prepare_zero_temperature(m, {}, reference);
        Basis basis(m, {{{}, 0}, {m.bonds[0].displacement, 1}}, 81);
        auto diagonal = reference_energies(prepared, basis);
        Matrix h0 = Matrix::Zero(basis.size, basis.size);
        for (int i = 0; i < basis.size; ++i)
            h0(i, i) = diagonal[i];
        Cluster active;
        for (std::size_t t = 0; t < prepared.terms.size(); ++t) {
            auto site = prepared.terms[t].sites[0];
            Cell origin = site.basis == 1 ? m.bonds[0].displacement : Cell{};
            active.push_back({int(t), origin});
        }
        Matrix v = sparse_cluster_operator(prepared, active, basis);
        Real lambda = .03L;
        Eigen::SelfAdjointEigenSolver<Matrix> exact(h0 + lambda * v);
        auto retained = retained_states(basis, resolve_excitation_space(m, space));
        std::vector<int> selected;
        for (int band = 1; band < basis.size; ++band) {
            Real overlap = 0;
            for (const auto &state : retained)
                overlap += std::norm(exact.eigenvectors()(state.state, band));
            if (overlap > .5L)
                selected.push_back(band);
        }
        near(selected.size(), retained.size(), 0, "ED identifies selected local-level manifold");
        for (Real q : {0.L, .173L}) {
            Vec3 k(q, 0, 0);
            auto spectrum = one_particle_spectrum(m, result, k, lambda);
            std::vector<Vector> applied;
            for (const auto &probe : probes) {
                auto data = prepare_zero_temperature(m, probe, reference);
                Matrix op = Matrix::Zero(basis.size, basis.size);
                for (auto site : basis.sites) {
                    Vec3 position = m.atoms[site.basis].position;
                    for (int axis = 0; axis < 3; ++axis)
                        position[axis] += site.cell[axis];
                    op += std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * k.dot(position))) *
                          embed(basis, {site}, data.q_onsite[site.basis]);
                }
                const auto &b = m.bonds[0];
                Vec3 center = (m.atoms[0].position + m.atoms[1].position) / 2;
                for (int axis = 0; axis < 3; ++axis)
                    center[axis] += Real(b.displacement[axis]) / 2;
                op += std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * k.dot(center))) *
                      embed(basis, {{{}, 0}, {b.displacement, 1}}, data.q_bonds[0]);
                applied.push_back(op * exact.eigenvectors().col(0) / std::sqrt(2.L));
            }
            for (std::size_t band = 0; band < selected.size(); ++band) {
                int exact_band = selected[band];
                near(spectrum.energies[band],
                     exact.eigenvalues()[exact_band] - exact.eigenvalues()[0], 3e-10L,
                     "multilevel excitation energy versus ED");
                for (std::size_t a = 0; a < probes.size(); ++a)
                    for (std::size_t b = 0; b < probes.size(); ++b) {
                        Complex left = exact.eigenvectors().col(exact_band).dot(applied[a]);
                        Complex right = exact.eigenvectors().col(exact_band).dot(applied[b]);
                        near(std::abs(spectrum.band_tensors[band](a, b) - std::conj(left) * right),
                             0, 3e-10L, "multilevel spin/quadrupole/bond tensor versus ED");
                    }
            }
        }
        return result;
    };
    auto all = all_local_excitations(model);
    auto result = compare(model, Reference{}, all);
    near(result.flavors.size(), 4, 0, "two spin-one sites retain four local flavors");
    compare(model, Reference{}, ExcitationSpace{{{2}, {}}});
    model.bonds[0].displacement = {1, 0, 0};
    compare(model, Reference{}, all);
    model.bonds[0].displacement = {};
    model.field = 3 * Vec3::UnitZ();
    for (auto &atom : model.atoms)
        atom.onsite = -spin[2] * spin[2];
    Reference ising;
    ising.kind = Reference::Kind::Ising;
    ising.axes.assign(2, Vec3::UnitZ());
    compare(model, ising, all);
    // A degenerate excited doublet is valid when the entire doublet is retained.
    Model degenerate = model;
    degenerate.field.setZero();
    for (auto &atom : degenerate.atoms)
        atom.onsite = 3 * spin[2] * spin[2];
    degenerate.bonds[0].exchange.setZero();
    degenerate.bonds[0].exchange(0, 0) = .2L;
    auto doublet = zero_temperature(degenerate, {}, Reference{}, 4, {}, true, {}, {}, all);
    near(excitation_bands(degenerate, doublet, Vec3::Zero(), .02L).size(), 4, 0,
         "degenerate onsite excited doublet retained together");
    bool resonance = false;
    try {
        zero_temperature(degenerate, {}, Reference{}, 2, {}, true, {}, {},
                         ExcitationSpace{{{1}, {2}}});
    } catch (const std::runtime_error &) {
        resonance = true;
    }
    near(resonance, 1, 0, "coupled omitted member of a degenerate doublet is rejected");
    for (const auto &invalid : std::vector<ExcitationSpace>{
             {{{0}, {1}}}, {{{3}, {1}}}, {{{1, 1}, {1}}}, {{{1}}}, {{{}, {}}}}) {
        bool rejected = false;
        try {
            resolve_excitation_space(model, invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        near(rejected, 1, 0, "invalid local excitation selection rejected");
    }
    // Rooted hopping agrees coefficient by coefficient with the independent
    // optimized level-1 path, including an unperturbed external Ising spin.
    for (auto reference : {Reference{}, ising}) {
        auto chain = tfim(reference.kind == Reference::Kind::Ising ? 2 : 1);
        reference.axes = {Vec3::UnitZ()};
        if (reference.kind == Reference::Kind::Ising)
            chain.field = .3L * Vec3::UnitX();
        auto legacy = zero_temperature(chain, {}, reference, 4, {}, true);
        auto p = prepare_zero_temperature(chain, {}, reference);
        GroundResult rooted;
        rooted.energy = legacy.energy;
        rooted_probe_response(p, {}, {}, 4, {}, rooted, {}, true);
        std::set<HoppingKey> keys;
        for (const auto &[key, value] : legacy.hopping)
            keys.insert(key);
        for (const auto &[key, value] : rooted.hopping)
            keys.insert(key);
        for (auto key : keys)
            for (std::size_t n = 0; n <= 4; ++n) {
                Complex a = legacy.hopping.contains(key) ? legacy.hopping.at(key)[n] : Complex{};
                Complex b = rooted.hopping.contains(key) ? rooted.hopping.at(key)[n] : Complex{};
                near(std::abs(a - b), 0, 1e-13L, "rooted and legacy hopping coefficients agree");
            }
    }
}

static void anisotropic() {
    Model m;
    m.atoms.resize(2);
    m.field << .2L, .3L, 2;
    m.atoms[1].g(2, 2) = 1.3;
    Bond b;
    b.b = 1;
    b.exchange << .3L, .12L, .08L, -.1L, .4L, .07L, .05L, -.09L, .5L;
    m.bonds = {b};
    auto q = spin_observable(m, Vec3::UnitY(), {}, true);
    Reference ref;
    auto r = zero_temperature(m, q, ref, 4, {}, true);
    auto prepared = prepare_high_temperature(m, q);
    Cluster full;
    for (std::size_t i = 0; i < prepared.terms.size(); ++i)
        full.push_back({int(i), {}});
    Basis basis(m, {{{}, 0}, {{}, 1}}, 16);
    Matrix h0 = embed(basis, {{{}, 0}}, onsite_hamiltonian(m, 0)) +
                embed(basis, {{{}, 1}}, onsite_hamiltonian(m, 1));
    Matrix v = embed(basis, {{{}, 0}, {{}, 1}},
                     exchange_matrix(spin_matrices(1), spin_matrices(1), b.exchange));
    Real lambda = .01L;
    Eigen::SelfAdjointEigenSolver<Matrix> es(h0 + lambda * v);
    near(r.energy.evaluate(lambda), es.eigenvalues()[0], 2e-12L, "anisotropic energy versus ED");
    Matrix op = embed(basis, {{{}, 0}}, q.onsite[0]) + embed(basis, {{{}, 1}}, q.onsite[1]);
    near(r.expectation.evaluate(lambda),
         checked_real(es.eigenvectors().col(0).dot(op * es.eigenvectors().col(0)), "ED observable"),
         2e-12L, "complex observable versus ED");
    auto bands = excitation_bands(m, r, Vec3::Zero(), lambda);
    near(bands[0], es.eigenvalues()[1] - es.eigenvalues()[0], 2e-11L,
         "unequal-gap excitation versus ED");
    near(bands[1], es.eigenvalues()[2] - es.eigenvalues()[0], 2e-11L,
         "second excitation versus ED");
    Model scaled = m;
    scaled.field *= 1e-12L;
    scaled.bonds[0].exchange *= 1e-12L;
    auto scaled_result = zero_temperature(scaled, q, ref, 4, {}, true);
    for (std::size_t k = 0; k < r.energy.c.size(); ++k) {
        near(scaled_result.energy.c[k] / 1e-12L, r.energy.c[k], 1e-11L, "energy-unit covariance");
        near(scaled_result.expectation.c[k], r.expectation.c[k], 1e-11L,
             "moment under energy-unit change");
    }
    auto scaled_bands = excitation_bands(scaled, scaled_result, Vec3::Zero(), lambda);
    for (std::size_t k = 0; k < bands.size(); ++k)
        near(scaled_bands[k] / 1e-12L, bands[k], 1e-11L, "band energy-unit covariance");
    auto ht = high_temperature(m, q, 4);
    Tensor rotation = Eigen::AngleAxis<Real>(.37L, Vec3::UnitZ()).toRotationMatrix() *
                      Eigen::AngleAxis<Real>(.28L, Vec3::UnitY()).toRotationMatrix();
    Model rotated = m;
    rotated.field = rotation * m.field;
    for (auto &a : rotated.atoms)
        a.g = rotation * a.g * rotation.transpose();
    rotated.bonds[0].exchange = rotation * m.bonds[0].exchange * rotation.transpose();
    auto rq = spin_observable(rotated, rotation * Vec3::UnitY(), {}, true);
    auto rht = high_temperature(rotated, rq, 4);
    auto rgs = zero_temperature(rotated, rq, ref, 4, {}, true);
    for (std::size_t k = 0; k < ht.energy.c.size(); ++k)
        near(ht.energy.c[k], rht.energy.c[k], 1e-12L, "spin-frame covariance HTE");
    for (std::size_t k = 0; k < r.energy.c.size(); ++k) {
        near(r.energy.c[k], rgs.energy.c[k], 1e-11L, "spin-frame covariance ground energy");
        near(r.expectation.c[k], rgs.expectation.c[k], 1e-11L, "spin-frame covariance moment");
    }
    auto rbands = excitation_bands(rotated, rgs, Vec3::Zero(), lambda);
    for (std::size_t k = 0; k < bands.size(); ++k)
        near(bands[k], rbands[k], 1e-11L, "spin-frame covariance excitation");
    std::swap(m.bonds[0].a, m.bonds[0].b);
    m.bonds[0].exchange.transposeInPlace();
    auto reverse = high_temperature(m, spin_observable(m, Vec3::UnitY(), {}, true), 4);
    for (std::size_t k = 0; k < ht.energy.c.size(); ++k)
        near(ht.energy.c[k], reverse.energy.c[k], 1e-12L, "oriented bond transpose");
    m.bonds.push_back(m.bonds.front());
    bool rejected = false;
    try {
        m.validate();
    } catch (const std::exception &) {
        rejected = true;
    }
    near(rejected, 1, 0, "duplicate bond rejection");
}
int main() {
    try {
        using Test = std::pair<const char *, void (*)()>;
        for (auto [name, test] :
             {Test{"series and Pade", algebra},
              Test{"high-temperature", thermal},
              Test{"thermal sparse assembly", thermal_sparse_assembly},
              Test{"general-spin thermal bridges", thermal_general_spin_bridges},
              Test{"thermal colored graph reuse", thermal_graph_reuse},
              Test{"thermal sparse weight storage", thermal_sparse_weight_storage},
              Test{"thermal leaf component bound", thermal_leaf_component_bound},
              Test{"thermal extended order", thermal_extended_order},
              Test{"thermal pendant-cycle weight", thermal_pendant_cycle_weight},
              Test{"thermal fixed support", thermal_fixed_support},
              Test{"thermal sector sums", thermal_sector_sums},
              Test{"thermal underflow zero guards", thermal_underflow_zero_guards},
              Test{"thermal bicyclic weight", thermal_bicyclic_weight},
              Test{"thermal spin reversal", thermal_spin_reversal},
              Test{"thermal trace plan", thermal_trace_plan},
              Test{"thermal known weight prefixes", thermal_known_weight_prefixes},
              Test{"thermal scalar sources", thermal_scalar_source},
              Test{"shared cluster enumeration", shared_enumeration},
              Test{"thermal power product", thermal_power_product},
              Test{"thermal parallel workers", thermal_parallel},
              Test{"thermal real arithmetic", thermal_real_arithmetic},
              Test{"thermal leading path weights", thermal_leading_path},
              Test{"graph color exchange symmetry", graph_color_exchange_symmetry},
              Test{"zero-temperature", ground},
              Test{"binary reference diagonal", binary_reference_diagonal},
              Test{"reference diagonal certificate", reference_diagonal_certificate},
              Test{"signed Ising corners", ising_corner_certificate},
              Test{"reference-field site energy", reference_field_site_energy},
              Test{"wide product addresses", wide_product_addresses},
              Test{"site reference certificate", site_reference_certificate},
              Test{"reference observable identity", reference_observable_identity},
              Test{"entropy continuation", entropy_continuation},
              Test{"vacuum-sector reduction", ground_vacuum_sector},
              Test{"anisotropic ED", anisotropic},
              Test{"projective additivity", projective_additivity},
              Test{"projective resonance", projective_resonance},
              Test{"dynamical spectral weights", dynamics},
              Test{"bond dynamical response", bond_dynamics},
              Test{"multilevel excitations", multilevel_excitations},
              Test{"optimizations and symmetry", optimizations},
              Test{"finite rectangles and compass", new_backends}}) {
            std::cout << "Checking " << name << std::endl;
            test();
        }
        std::cout << checks << " checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}
