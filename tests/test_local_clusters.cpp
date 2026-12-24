#include "../src/abstract_sites.hpp"
#include "glc/local_clusters.hpp"
#include "glc/nlce.hpp"
#include "glc/static_response.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <type_traits>
using namespace glc;
void check(bool ok, const char *name) {
    if (!ok)
        throw std::runtime_error(name);
}
void near(Complex x, Complex y, const char *name) {
    if (std::abs(x - y) > 1e-13L * (1 + std::abs(y))) {
        std::cerr << name << ": " << x << " vs " << y << '\n';
        throw std::runtime_error(name);
    }
}
OperatorModel ladder(Real y) {
    Block b;
    b.spins.resize(2);
    b.internal_bonds = {{0, 1, {}, Tensor::Identity()}};
    OperatorModel m;
    m.sites = {b.compile()};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            m.exchange(0, i, 0, j, {1}, Tensor::Identity() * (i == j ? 1.L : y));
    return m;
}
void check_transition_support() {
    // One cross link and two legs. Neither vacuum creation nor direct single
    // transfer survives on the disorder line. A one-ulp detuning restores both.
    auto m = ladder(0);
    const std::array<std::pair<int, int>, 3> ends{{{1, 0}, {0, 0}, {1, 1}}};
    std::array<int, 3> order{0, 1, 2};
    std::optional<GroundResult> reference;
    do {
        for (bool detune : {false, true}) {
            m.products.clear();
            for (int link : order) {
                Real j = link == 0 ? 1 : .5L;
                if (detune && link == 2)
                    j = std::nextafter(j, 1.L);
                auto [left, right] = ends[link];
                m.exchange(0, left, 0, right, {1}, j * Tensor::Identity());
            }
            const auto c = compile_local(m);
            const auto &op = c.terms.at(0);
            check(op.column(0).empty() == !detune, "vacuum support depends on bond order");
            auto v = op.dense(8192);
            for (int i = 1; i <= 3; ++i)
                check((v(i, 4 * i) != Complex{}) == detune, "incorrect direct transfer support");
            if (!detune) {
                LocalRequest r;
                r.excitations = true;
                r.limits.max_states = 2000;
                r.sparse_waves = order[2] != 0;
                if (order[1] == 0)
                    r.limits.kernel_cache_bytes = 0;
                const auto result = local_expansion(m, 8, r);
                const auto &ground = result.ground;
                check(ground.largest_cluster_states <= 1320, "spurious reachable states");
                if (!reference)
                    reference = ground;
                check(ground.largest_cluster_states == reference->largest_cluster_states,
                      "bond order changed state count");
                for (const auto &[key, series] : reference->hopping)
                    for (int n = 0; n <= 8; ++n)
                        near(ground.hopping.at(key)[n], series[n], "bond order changed hopping");
                for (int n = 0; n <= 8; ++n)
                    check(ground.energy.c[n] == (n == 0 ? -.75L : 0.L),
                          "disorder-line vacuum energy");
            }
        }
    } while (std::next_permutation(order.begin(), order.end()));
}
void check_nlce_api() {
    static_assert(std::is_same_v<glc::NLCERequest, glc::experimental::NLCERequest>);
    static_assert(std::is_same_v<glc::NLCEScheme, glc::experimental::Scheme>);
    static_assert(std::is_same_v<glc::NLCEChannel, glc::experimental::Channel>);
    glc::NLCERequest r;
    r.scheme.kind = glc::NLCEScheme::Kind::sites;
    r.solver = glc::NLCESolver::ed;
    r.betas = {0, 1};
    const auto m = ladder(0);
    const glc::NLCEResult thermal = glc::nlce(m, r);
    const glc::NLCEOrder &site = thermal.orders.at(0);
    const glc::NLCEChannel energy{glc::NLCEQuantity::energy};
    const auto &e = site.increments.at(energy);
    near(e.at(0), 0, "infinite-temperature dimer");
    near(e.at(1), .75L * (1 - std::exp(1.L)) / (3 + std::exp(1.L)), "thermal dimer");
    r.betas.clear();
    r.ground_state = true;
    const auto ground = glc::nlce(m, r);
    near(ground.orders.at(0).increments.at(energy).at(0), -.75L, "ground-state dimer");
    check(glc::experimental::nlce(m, r).orders.at(0).increments == ground.orders.at(0).increments,
          "legacy NLCE caller");
    check(glc::has_xdiag() == glc::experimental::has_xdiag(), "XDiag capability");
}

static void forbidden_powers() {
    std::vector<glc::Real> row{0, 1e-18L, 2, 3};
    if (glc::topology::forbid_powers(row, 2, 3) != 1e-18L || row[1] != 0 || row[2] != 2)
        throw std::logic_error("forbid_powers must remove roundoff only");
    for (Real x : {Real(1e-6L), std::numeric_limits<Real>::quiet_NaN()}) {
        row[1] = x;
        try {
            glc::topology::forbid_powers(row, 2, 3);
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::logic_error("forbid_powers missed a nonzero or nonfinite coefficient");
    }
}
int main() {
    forbidden_powers();
    check_nlce_api();
    check_transition_support();
    {
        auto model = ladder(0);
        model.products.clear();
        StaticRequest<LocalProbe> req;
        req.correlations.push_back(
            {"B", {{{{{{}, 0}}, {{1, model.sites[0].h0, {}}}, {}}, Vec3::Zero(), ""}}});
        bool rejected = false;
        try {
            thermal_covariance(compile_local(model), 3, req);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "reject a local model without thermal h0");
        auto r = thermal_covariance(compile_local(model, {}, true), 3, req);
        near(r.tensor(Vec3::Zero())[0](0, 0), 3.L/16, "dimer bond variance");
        near(r.tensor(Vec3::Zero())[1](0, 0), 3.L/32, "dimer variance includes h0");
    }
    // The ordered pair conjugates its first mean and stops at the common order.
    {
        StaticResult r;
        r.periodic_dimensions = 1;
        r.means = {{Complex(1, 2), 3, 7}, {Complex(0, 1), 2}};
        r.covariance[{0, 1, {1}}] = {1, Complex(0, 1), 5};
        auto c = r.correlation(0, 1, {1});
        check(c.size() == 2, "common correlation order");
        near(c[0], Complex(3, 1), "ordered mean product");
        near(c[1], 2, "ordered mean convolution");
        near(r.correlation(0, 1, {-1})[1], Complex(2, -1), "absent connected weight");
        bool rejected = false;
        try {
            r.correlation(0, 1, {0, 1});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "invalid pair displacement");
    }
    for (Real y : {0.L, .4L, 1.L}) {
        auto m = ladder(y);
        auto &site = m.sites.front();
        LocalRequest r;
        r.limits.max_states = 5000;
        r.excitations = true;
#ifdef GLC_HAVE_OPENMP
        r.limits.threads = 4;
#endif
        r.probes.push_back({"Sz", {}});
        for (int j = 0; j < 2; ++j)
            r.probes[0].components.push_back(
                {{{{{}, 0}}, {{1, site.operators.at(LocalSystem::spin_name(j, 2)), {}}}, {}},
                 Vec3(j * .5L, 0, 0),
                 ""});
        r.observable =
            LocalProbe{"strong", {{{{{{}, 0}}, {{1, site.h0, {}}}, {}}, Vec3::Zero(), ""}}};
        auto a = local_expansion(m, 3, r);
        r.limits.threads = 1;
        r.limits.compact_states = false;
        auto b = local_expansion(m, 3, r);
        check(a.compact && !a.exhaustive && b.exhaustive && !b.compact, "compact traversal");
        check(a.ground.flavors.size() == 3, "full triplet");
        near(a.ground.energy.c[0], -.75L, "singlet");
        near(a.ground.energy.c[2], -3 * (1 - y) * (1 - y) / 8, "second order");
        near(a.ground.expectation.c[2], -a.ground.energy.c[2], "reference derivative");
        for (int i = 0; i < 3; i++)
            near(a.ground.hopping.contains({i, i, {1}}) ? a.ground.hopping.at({i, i, {1}}).at(1)
                                                        : Complex{},
                 (1 - y) / 2, "hopping");
        for (int n = 0; n <= 3; n++) {
            near(a.ground.energy.c[n], b.ground.energy.c[n], "full energy");
            near(a.ground.expectation.c[n], b.ground.expectation.c[n], "full moment");
            for (auto &[k, v] : a.ground.hopping)
                near(v[n], b.ground.hopping.at(k)[n], "full hopping");
            for (auto &[k, v] : a.ground.transitions[0].amplitudes)
                near(v[n], b.ground.transitions[0].amplitudes.at(k)[n], "full amplitudes");
        }
        r.limits.compact_states = true;
        r.sparse_waves = true;
        auto sparse = local_expansion(m, 3, r);
        for (int n = 0; n <= 3; ++n) {
            near(sparse.ground.energy.c[n], b.ground.energy.c[n], "sparse energy");
            near(sparse.ground.expectation.c[n], b.ground.expectation.c[n], "sparse mean");
            for (auto &[k, v] : sparse.ground.transitions[0].amplitudes)
                near(v[n], b.ground.transitions[0].amplitudes.at(k)[n], "sparse amplitude");
        }
        if (y == 0) {
            for (int i = 0; i < 3; i++) {
                near(a.ground.hopping.at({i, i, {}}).at(2), .75L, "rung potential");
                near(a.ground.hopping.at({i, i, {2}}).at(2), -.125L, "second neighbor");
            }
        }
    }
    LocalRequest q;
    q.thermal = true;
    auto m = ladder(0);
    m.products.clear();
    auto thermal = local_expansion(m, 6, q);
    near(thermal.log_partition.c[0], std::log(4.L), "entropy");
    near(thermal.log_partition.c[2], 3.L / 32, "trace");
    q = {};
    q.pairs = true;
    auto paired = local_expansion(ladder(1), 2, q);
    check(q.storage_mode() == WaveStorage::automatic && paired.dense_wave_solves &&
              !paired.sparse_wave_solves,
          "automatic dense on small supports");
    q.wave_storage = WaveStorage::sparse;
    auto small = local_expansion(ladder(1), 2, q);
    check(small.sparse_wave_solves && !small.dense_wave_solves, "forced sparse supports");
    q.wave_storage = WaveStorage::dense;
    check(local_expansion(ladder(1), 2, q).dense_wave_solves == paired.dense_wave_solves,
          "forced dense supports");
    q.wave_storage = WaveStorage::automatic;
    q.sparse_waves = false;
    check(q.storage_mode() == WaveStorage::dense, "legacy dense request");
    for (auto &[k,v] : paired.pairs.coefficients)
        for (int n = 0; n <= 2; ++n)
            near(v[n], small.pairs.coefficients.at(k)[n], "sparse pair interaction");
    Matrix w = Matrix::Zero(9, 9);
    for (auto &[k, v] : paired.pairs.coefficients)
        if (k.row.relative == Cell{1} && k.column.relative == Cell{1} && k.displacement == Cell{})
            w(k.row.a * 3 + k.row.b, k.column.a * 3 + k.column.b) = v[1];
    Eigen::SelfAdjointEigenSolver<Matrix> es(w);
    for (int i = 0; i < 9; i++)
        near(es.eigenvalues()[i], i == 0 ? -2 : i < 4 ? -1 : 1, "two-triplet interaction");
    std::cout << "local clusters OK\n";
}
