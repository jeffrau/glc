// Compare higher-spin support and the public solver with full products.
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

using namespace glc;
namespace {
using States = std::vector<int>;
using Frames = std::array<SectorFrame, 3>;

// Distances from all three sectors, allowing zero or one probe edge.
// The probe costs no perturbation order. An ordinary state needs a return
// path too, while a transition may cross the probe on either side.
States support(const Sparse &v, const Sparse &probe, const States &grade, int order) {
    int d = grade.size();
    States a(d, order + 1), b = a, keep;
    for (int i = 0; i < d; ++i)
        if (grade[i] <= 2)
            a[i] = 0;
    auto step = [&](const Sparse &op, const States &from, States &to, int n, int cost) {
        for (int i = 0; i < d; ++i)
            if (from[i] == n)
                for (Sparse::InnerIterator t(op, i); t; ++t)
                    if (t.value() != Complex{})
                        to[t.row()] = std::min(to[t.row()], n + cost);
    };
    for (int n = 0; n <= order; ++n) {
        step(probe, a, b, n, 0);
        step(v, a, a, n, 1);
        step(v, b, b, n, 1);
    }
    for (int i = 0; i < d; ++i)
        if (a[i] + std::min(a[i], b[i]) <= order)
            keep.push_back(i);
    return keep;
}

Frames calculate(const Sparse &v, const Sparse &probe, const States &grade, const States &keep,
                 int order) {
    std::array<States, 3> sectors;
    States projected, index(grade.size(), -1);
    std::vector<Real> e;
    for (int i : keep) {
        index[i] = e.size();
        if (grade[i] <= 2)
            sectors[grade[i]].push_back(e.size());
        e.push_back(2.L * grade[i]);
    }
    for (const auto &s : sectors)
        projected.insert(projected.end(), s.begin(), s.end());
    auto restrict = [&](const Sparse &op) {
        std::vector<Eigen::Triplet<Complex>> terms;
        for (int i : keep)
            for (Sparse::InnerIterator t(op, i); t; ++t)
                if (index[t.row()] >= 0)
                    terms.emplace_back(index[t.row()], index[i], t.value());
        Sparse result(e.size(), e.size());
        result.setFromTriplets(terms.begin(), terms.end());
        return result;
    };
    auto h = restrict(v), q = restrict(probe);
    auto g = finite_vacuum_state(e, h, order);
    std::vector<Matrix> f;
    for (auto &x : g)
        f.push_back(q * x);
    Frames result;
    for (int j = 0; j < 3; ++j)
        result[j] = finite_sector_frame(e, h, sectors[j], projected, order, f);
    return result;
}

Real error(const Frames &a, const Frames &b) {
    Real worst = 0;
    for (int j = 0; j < 3; ++j)
        for (auto member : {&SectorFrame::effective, &SectorFrame::metric_delta,
                            &SectorFrame::overlap, &SectorFrame::transitions}) {
            const auto &x = a[j].*member, &y = b[j].*member;
            for (std::size_t n = 0; n < x.size(); ++n) {
                Real diff = (x[n] - y[n]).norm() / (1 + x[n].norm());
                if (!std::isfinite(diff))
                    throw std::runtime_error("nonfinite comparison");
                worst = std::max(worst, diff);
            }
        }
    return worst;
}

void check(States spins, int order, bool mixed) {
    Model m;
    std::vector<Site> sites;
    for (int i = 0; i < int(spins.size()); ++i) {
        m.atoms.emplace_back().twice_spin = spins[i];
        sites.push_back({{}, i});
    }
    Basis basis(m, sites, 4096);
    States grade(basis.size), all(basis.size), old, level_bound;
    std::iota(all.begin(), all.end(), 0);
    for (int x : all) {
        int highest = 0;
        for (int i = 0; i < int(spins.size()); ++i) {
            int n = basis.digit(x, i);
            highest = std::max(highest, n);
            grade[x] += n;
        }
        if (highest <= 2 + order / 2)
            level_bound.push_back(x);
        if (highest <= 1 + order / 2)
            old.push_back(x);
    }
    Tensor j;
    j << .41L, .07L, .19L, -.16L, -.25L, .27L, .09L, -.13L, .11L;
    if (!mixed) {
        j.row(2).setZero();
        j.col(2).setZero();
    }
    std::vector<Eigen::Triplet<Complex>> terms, obs;
    for (int i = 1; i < int(spins.size()); ++i) {
        auto l = spin_matrices(spins[i - 1]), r = spin_matrices(spins[i]);
        add_embedded(terms, basis, {sites[i - 1], sites[i]}, exchange_matrix(l, r, j));
    }
    auto x = spin_matrices(spins[0]);
    add_embedded(obs, basis, {sites[0]}, x[0] * x[0] - x[1] * x[1] + x[1]);
    Tensor t = Tensor::Identity();
    t(1, 1) = -.7L;
    t(1, 2) = .29L;
    add_embedded(obs, basis, {sites.front(), sites.back()},
                 exchange_matrix(x, spin_matrices(spins.back()), t));
    Sparse v(basis.size, basis.size), probe(basis.size, basis.size);
    v.setFromTriplets(terms.begin(), terms.end());
    probe.setFromTriplets(obs.begin(), obs.end());
    // At most one rung per exchange at a given site. The probe can
    // contribute two more, but one of its endpoints is the vacuum.
    auto reachable = support(v, probe, grade, order);
    States keep;
    std::set_intersection(reachable.begin(), reachable.end(), level_bound.begin(),
                          level_bound.end(), std::back_inserter(keep));
    auto full = calculate(v, probe, grade, all, order);
    if (level_bound.size() < all.size() &&
        error(full, calculate(v, probe, grade, level_bound, order)) > 2e-12L)
        throw std::runtime_error("pair level bound changed a coefficient");
    auto compact = calculate(v, probe, grade, keep, order);
    auto diff = error(full, compact);
    if (diff > 2e-12L)
        throw std::runtime_error("compact frame changed a coefficient");
    std::cout << "twice_spin";
    for (int s : spins)
        std::cout << " " << s;
    std::cout << " order " << order << " full " << basis.size << " support " << keep.size()
              << " error " << diff;
    if (old.size() < all.size()) {
        Real unsafe = error(full, calculate(v, probe, grade, old, order));
        std::cout << " old_cap_error " << unsafe;
        if (unsafe < 1e-10L)
            throw std::runtime_error("missing unsafe single-particle cap control");
    }
    std::cout << "\n";
}

// Exercise the public compact path with an onsite operator that jumps
// across more than two rungs, so the optional local cap must be disabled.
void public_probe() {
    Model m;
    m.field[2] = 2;
    m.atoms.resize(1);
    m.atoms[0].twice_spin = 6;
    Tensor j;
    j << .41L, .07L, .19L, -.16L, -.25L, .27L, .09L, -.13L, .11L;
    m.bonds.push_back({0, 0, {1, 0, 0}, j});
    auto probe = spin_observable(m, Vec3::Zero());
    probe.onsite[0](0, 4) = probe.onsite[0](4, 0) = 1;
    Limits limits;
    limits.max_states = 3000;
    auto compact = two_particle(m, probe, 3, limits, {}, {probe});
    limits.compact_states = false;
    auto full = two_particle(m, probe, 3, limits, {}, {probe});
    if (!compact.pairs.compact_solves || compact.pairs.full_solves || full.pairs.compact_solves ||
        !full.pairs.full_solves)
        throw std::runtime_error("missing compact/full higher-spin comparison");
    Real largest = 0;
    auto check = [&](const auto &a, const auto &b) {
        for (const auto &[key, series] : a) {
            auto it = b.find(key);
            for (std::size_t n = 0; n < series.size(); ++n) {
                auto expected = it == b.end() ? Complex{} : it->second[n];
                if (!(std::abs(expected - series[n]) < 1e-12L))
                    throw std::runtime_error("higher-spin production coefficient mismatch");
            }
        }
    };
    for (const auto &[key, series] : full.pairs.transitions[0])
        for (auto c : series)
            largest = std::max(largest, std::abs(c));
    if (largest < 1e-9L)
        throw std::runtime_error("wide onsite probe failed to contribute");
    for (bool reverse : {false, true}) {
        const auto &a = reverse ? compact : full;
        const auto &b = reverse ? full : compact;
        check(a.pairs.transitions[0], b.pairs.transitions[0]);
        check(a.pairs.coefficients, b.pairs.coefficients);
        check(a.ground.hopping, b.ground.hopping);
    }
}
// Two interleaved fragments. Neither the source orientation nor its
// matrix elements are restricted to Hermitian products. Probe jumps
// beyond two levels must also be retained after slicing into factors.
void split_probes() {
    Model m;
    m.field[2] = 2;
    std::vector<Site> sites;
    for (int s : {1, 2, 3, 4}) {
        sites.push_back({{}, int(sites.size())});
        m.atoms.emplace_back().twice_spin = s;
    }
    Tensor j;
    j << .41L, .07L, .19L, -.16L, -.25L, .27L, .09L, -.13L, .11L;
    m.bonds.push_back({0, 2, {}, j});
    m.bonds.push_back({3, 1, {}, j.transpose()});
    auto prepared = prepare_zero_temperature(m, {}, {});
    Cluster cluster = {{0, {}}, {1, {}}};
    Matrix q(20, 20);
    for (int a = 0; a < 20; ++a)
        for (int b = 0; b < 20; ++b)
            q(a, b) = Complex((a + 3 * b) % 11 - 5, (a * a + 7 * b) % 13 - 6) / 17.L;
    Matrix z = Matrix::Zero(6, 6);
    z(1, 0) = Complex(.3L, -.1L);
    z(0, 5) = .4L;
    std::vector<LocalPairProbe> sources = {{{sites[3], sites[2]}, &q}, {{sites[0], sites[1]}, &z}};
    for (int n : {0, 1, 4, 5}) {
        auto solve = [&](bool compact, bool only, bool prune) {
            Limits l;
            l.max_states = 200;
            l.compact_states = compact;
            l.pair_probe_pruning = prune;
            PairInteraction stats;
            stats.double_occupancy = true;
            auto result = pair_cluster_kernel(prepared, cluster, sites, n, sources, l, stats, only);
            if (bool(stats.factorized_probe_solves) != (compact && only && prune) ||
                bool(stats.pruned_probe_solves) != (compact && prune))
                throw std::runtime_error("wrong fragment path");
            if (!only && result.interaction.empty())
                throw std::runtime_error("lost joint interaction");
            return result;
        };
        auto reference = solve(false, false, false);
        auto compare = [&](const FinitePair &result) {
            auto same = [&](const auto &x, const auto &y) {
                if (x.size() != y.size())
                    return false;
                for (std::size_t k = 0; k < x.size(); ++k)
                    if (!((x[k] - y[k]).norm() < 2e-13L * (1 + x[k].norm())))
                        return false;
                return true;
            };
            if (result.pairs != reference.pairs ||
                !same(reference.vacuum_transitions, result.vacuum_transitions) ||
                !same(reference.single_transitions, result.single_transitions) ||
                !same(reference.pair_transitions, result.pair_transitions))
                throw std::runtime_error("fragment response disagrees with full product");
        };
        compare(solve(true, true, true));
        compare(solve(true, false, true));
        compare(solve(true, true, false));
    }
}

// Count reachable product states directly, without allocating any product
// arrays. Use an open path of 10 bonds with every possible bilinear move.
void count(int twice_spin) {
    using Key = std::uint64_t;
    constexpr int sites = 11;
    auto unit = [](int j) { return Key(1) << (4 * j); };
    std::unordered_set<Key> seen;
    std::vector<Key> queue;
    auto visit = [&](Key x) {
        if (seen.insert(x).second)
            queue.push_back(x);
    };
    visit(0);
    std::uint64_t product = 1;
    for (int i = 0; i < sites; ++i) {
        product *= twice_spin + 1;
        visit(unit(i));
        for (int j = i; j < sites; ++j)
            if (i != j || twice_spin >= 2)
                visit(unit(i) + unit(j));
    }
    std::cout << "twice_spin " << twice_spin << " product " << product << " balls " << queue.size();
    std::size_t head = 0;
    for (int depth = 1; depth <= 5; ++depth) {
        auto end = queue.size();
        while (head < end) {
            Key x = queue[head++];
            for (int i = 1; i < sites; ++i) {
                Key a = unit(i - 1), b = unit(i);
                int l = (x / a) & 15, r = (x / b) & 15;
                // The allowed union over bilinear tensors. Ignoring accidental
                // zeros of mixed terms can only enlarge this set.
                for (int dl = -1; dl <= 1; ++dl)
                    for (int dr = -1; dr <= 1; ++dr)
                        if ((dl || dr) && l + dl >= 0 && l + dl <= twice_spin && r + dr >= 0 &&
                            r + dr <= twice_spin)
                            visit(x + dl * a + dr * b);
            }
        }
        std::cout << " " << queue.size();
    }
    std::cout << "\n";
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--counts") {
        for (int s : {1, 2, 3, 4, 6, 7, 8})
            count(s);
        return 0;
    }
    public_probe();
    split_probes();
    check({2, 2, 2, 2, 2}, 4, true);
    check({3, 3, 3, 3}, 5, false);
    check({2, 3, 4, 1}, 5, true);
    check({4, 4, 4}, 4, true);
    check({6, 6, 6}, 6, false);
}
