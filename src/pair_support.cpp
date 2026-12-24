#include "coupled.hpp"
#include "finite_kernels.hpp"
#include "ising_pair_diagonal.hpp"
#include "pair_jobs.hpp"
#include "pair_target.hpp"
#include "support_workspace.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <unordered_map>

namespace glc {
namespace {
// A byte per site (the model permits 0..100). No stride or allocation
// depends on the dimension of the unreduced tensor product.
using Key = std::string;

struct Local {
    struct Move {
        int left, right;
        Complex value;
    };
    int i, j, dim;
    int jump = 0;
    std::vector<std::vector<Move>> moves;
    Local(const Prepared &p, const std::vector<Site> &sites, const std::vector<Site> &where,
          const Matrix &op) {
        auto index = [&](Site s) {
            auto it = std::lower_bound(sites.begin(), sites.end(), s);
            if (it == sites.end() || *it != s)
                throw std::logic_error("missing pair operator site");
            return int(it - sites.begin());
        };
        i = index(where.at(0));
        j = where.size() == 2 ? index(where[1]) : -1;
        dim = p.model->atoms[where[0].basis].twice_spin + 1;
        moves.resize(op.cols());
        for (int col = 0; col < op.cols(); ++col)
            for (int row = 0; row < op.rows(); ++row) {
                if (op(row, col) == Complex{} && op(col, row) == Complex{})
                    continue;
                moves[col].push_back({row % dim, row / dim, op(row, col)});
                jump = std::max(
                    {jump, std::abs(row % dim - col % dim), std::abs(row / dim - col / dim)});
            }
    }
    template <class F> void visit(const Key &state, F apply) const {
        int col = state[i] + (j < 0 ? 0 : dim * state[j]);
        Key next = state;
        for (auto &t : moves[col]) {
            next[i] = char(t.left);
            if (j >= 0)
                next[j] = char(t.right);
            apply(next, t.value);
        }
    }
};

// Full-multiplet sufficient condition. Grades 0,1,2 and >=3 have disjoint
// energy intervals. If inconclusive, the caller runs the full component test.
bool separated(const Prepared &p, const std::vector<Site> &sites) {
    Real lo = std::numeric_limits<Real>::infinity(), hi = 0;
    for (auto site : sites) {
        const auto &h = p.onsite[site.basis];
        for (int n = 1; n < h.rows(); ++n) {
            Real gap = checked_real(h(n, n) - h(0, 0), "pair reference level") / n;
            lo = std::min(lo, gap);
            hi = std::max(hi, gap);
        }
    }
    return lo > 0 && 2 * hi < (3 - 1e-11L) * lo;
}

void record(PairInteraction &stats, std::size_t d, std::size_t pairs, std::size_t rows) {
    stats.largest_states = std::max(stats.largest_states, d);
    stats.largest_pair_block = std::max(stats.largest_pair_block, pairs);
    stats.largest_pair_history = std::max(stats.largest_pair_history, rows * pairs);
}

// A probe contraction has one wave starting at the vacuum and the
// other at a retained endpoint. Forward distances are measured along V,
// while the remaining costs propagate *backwards* from each insertion.
// No relation between the two orientations of a probe is required.
struct ProbeCuts {
    int order;
    std::vector<int> vacuum, retained, to_vacuum, to_retained;
    explicit ProbeCuts(const PairBasis &basis, const Sparse &v, int n)
        : order(n), vacuum(v.rows(), n + 1), retained(vacuum), to_vacuum(vacuum),
          to_retained(vacuum) {
        // Multi-source breadth-first searches in the candidate support.
        auto expand = [&](auto &distance, std::vector<int> queue) {
            for (int k : queue)
                distance[k] = 0;
            for (std::size_t i = 0; i < queue.size(); ++i) {
                int x = queue[i];
                if (distance[x] == order)
                    break;
                for (Sparse::InnerIterator e(v, x); e; ++e)
                    if (e.value() != Complex{} && distance[e.row()] > order) {
                        distance[e.row()] = distance[x] + 1;
                        queue.push_back(e.row());
                    }
            }
        };
        expand(vacuum, basis.states[0]);
        std::vector<int> all;
        for (const auto &sector : basis.states)
            all.insert(all.end(), sector.begin(), sector.end());
        expand(retained, std::move(all));
    }

    // Q(row,col) connects a vacuum ket to a retained-sector bra.
    bool accept(int row, int col) {
        if (retained[row] + vacuum[col] > order)
            return false;
        to_vacuum[row] = std::min(to_vacuum[row], vacuum[col]);
        to_retained[col] = std::min(to_retained[col], retained[row]);
        return true;
    }

    void finish(PairBasis &basis, std::vector<Real> &energy, Sparse &v, std::vector<Sparse> &probes,
                PairInteraction &stats, bool pack_sources) {
        const int d = v.rows();
        ++stats.pruned_probe_solves;
        stats.largest_probe_candidates = d;
        const auto source_cost = to_vacuum;
        // A cost k beyond the insertion is useful at x only if the wave
        // from the opposite end can arrive at x by N-k.
        for (int k = 1; k <= order; ++k) {
            for (int x = 0; x < d; ++x) {
                bool bra = to_vacuum[x] > k && retained[x] + k <= order;
                bool ket = to_retained[x] > k && vacuum[x] + k <= order;
                if (!bra && !ket)
                    continue;
                for (Sparse::InnerIterator e(v, x); e; ++e) {
                    if (e.value() == Complex{})
                        continue;
                    if (bra && to_vacuum[e.row()] == k - 1) {
                        to_vacuum[x] = k;
                        bra = false;
                    }
                    if (ket && to_retained[e.row()] == k - 1) {
                        to_retained[x] = k;
                        ket = false;
                    }
                    if (!bra && !ket)
                        break;
                }
            }
        }
        // The ordinary radius covers H, the Gram matrices and all lower
        // sector overlaps. A source path only widens its own side. A row
        // at distance s is stored for powers s,...,N-s in that wave.
        std::vector<int> index(d, -1);
        int count = 0;
        basis.vacuum_distance.reserve(d);
        for (int i = 0; i < d; ++i) {
            int bra = basis.distance[i], ket = bra;
            if (retained[i] + to_vacuum[i] <= order)
                bra = std::min({bra, retained[i], to_vacuum[i]});
            if (vacuum[i] + to_retained[i] <= order)
                ket = std::min({ket, vacuum[i], to_retained[i]});
            if (std::min(bra, ket) > order / 2)
                continue;
            index[i] = count;
            energy[count] = energy[i];
            basis.distance[count++] = bra;
            // The same normalized vacuum is used as a bra in <0|Q|0>.
            // A matrix-unit factor of Q need not itself be Hermitian.
            basis.vacuum_distance.push_back(std::min(ket, bra));
        }
        energy.resize(count);
        basis.distance.resize(count);
        // Bare sectors were enumerated first, and all survive unchanged.
        auto restrict = [&](Sparse &op) {
            if (d == count)
                return;
            Sparse sub(count, count);
            sub.reserve(op.nonZeros());
            for (int col = 0; col < d; ++col) {
                if (index[col] < 0)
                    continue;
                sub.startVec(index[col]);
                for (Sparse::InnerIterator e(op, col); e; ++e)
                    if (index[e.row()] >= 0 && e.value() != Complex{})
                        sub.insertBack(index[e.row()], index[col]) = e.value();
            }
            sub.finalize();
            op.swap(sub);
        };
        restrict(v);
        for (auto &q : probes)
            restrict(q);

        if (!pack_sources) {
            stats.largest_source_entries = stats.largest_unpacked_source_entries =
                (order + 1) * probes.size() * count;
            return;
        }

        // Keep a domain even for a single component so finite_pair can
        // reuse its normalized vacuum wave for all the source columns.
        partition_sectors(basis, count, [&](int i, const auto &edge) {
            for (Sparse::InnerIterator e(v, i); e; ++e)
                if (e.value() != Complex{})
                    edge(e.row());
        });
        // Pack only reachable outputs of Q|vacuum>, ordered by their
        // insertion cut. Terminal rows need not share a component with 0.
        std::vector<int> heights(order / 2 + 1);
        for (int i = 0; i < d; ++i)
            if (source_cost[i] + retained[i] <= order && index[i] >= 0)
                ++heights[std::min(source_cost[i], retained[i])];
        std::vector<int> next(heights.size());
        for (std::size_t k = 1; k < next.size(); ++k)
            next[k] = next[k - 1] + heights[k - 1];
        basis.source_index.assign(count, -1);
        for (int i = 0; i < d; ++i)
            if (source_cost[i] + retained[i] <= order && index[i] >= 0)
                basis.source_index[index[i]] = next[std::min(source_cost[i], retained[i])]++;
        basis.source_count = next.back();
        for (int n = 0; n <= order; ++n) {
            int height = next[std::min(n, order - n)];
            basis.source_height.push_back(height);
            stats.largest_source_entries += height * probes.size();
        }
        stats.largest_unpacked_source_entries = (order + 1) * probes.size() * count;
    }
};

struct SupportLimit : std::runtime_error {
    SupportLimit() : std::runtime_error("compact pair support exceeds max_states") {}
};

// The selected configurations are the endpoints of every Hamiltonian
// walk. With one frozen site the active rows are its allowed partners.
// Test the entire endpoint grade separately from the other-grade bounds.
// At most a quadratic number of configurations needs testing.
struct Shell {
    const pair_detail::Target *target;
    const std::vector<int> *partners;
    std::vector<std::pair<int, int>> pairs;

    bool complete(const Prepared &p, const std::vector<Site> &sites,
                  const pair_detail::IsingDiagonal &ref) {
        if ((ref.top == 1) != (partners != nullptr))
            throw std::logic_error("inconsistent exterior projector for isolated pair");
        Key x(sites.size(), 0);
        if (ref.top == 0)
            return target->matches(ref(x));
        const int count = sites.size();
        for (int i = 0; i < count; ++i) {
            ++x[i];
            if (ref.top == 1) {
                bool selected = std::binary_search(partners->begin(), partners->end(), i);
                if (selected != target->matches(ref(x)))
                    return false;
            } else {
                for (int j = i + (p.model->atoms[sites[i].basis].twice_spin == 1); j < count; ++j) {
                    ++x[j];
                    bool selected = target->contains(sites[i], sites[j]);
                    if (selected != target->matches(ref(x)))
                        return false;
                    if (selected)
                        pairs.emplace_back(i, j);
                    --x[j];
                }
            }
            --x[i];
        }
        return true;
    }
};

FinitePair compact_batch(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites,
                         int order, const std::vector<LocalPairProbe> &sources,
                         const Limits &limits, PairInteraction &stats,
                         const pair_detail::IsingDiagonal *reference, const Shell *shell) {
    const int top = reference ? reference->top : 2;
    // A hop may leave the selected energy even if its grade never changes.
    const bool closed = !shell && reference && reference->conserving;
    std::vector<Local> bonds, probes;
    bool bounded = true;
    for (auto instance : cluster) {
        const auto &term = p.terms.at(instance.term);
        auto where = term.sites;
        for (auto &s : where)
            s.cell = s.cell + instance.origin;
        bounded &= bonds.emplace_back(p, sites, where, term.h).jump <= 1;
    }
    for (const auto &source : sources)
        bounded &= probes.emplace_back(p, sites, source.sites, *source.op).jump <= 2;
    // Starting from a double, every rung above two needs a step up
    // and another down. A vacuum probe may supply two of those steps.
    const int cap = bounded ? 2 + order / 2 : std::numeric_limits<char>::max();
    PairBasis basis;
    basis.separation = Separation::spin;
    std::unordered_map<Key, int> index;
    // References to keys remain valid through unordered_map rehashing.
    std::vector<const Key *> keys;
    std::vector<std::array<int, 2>> dist;
    // A grade-preserving Hamiltonian leaves each retained sector complete.
    // The one probe still acts between these sectors.
    const int radius = closed ? 0 : order / 2;
    const bool tighten = limits.pair_probe_pruning && !sources.empty();
    // Outside the ordinary ball, a state costs at least radius+1 steps
    // without the probe. The other side can spend at most N-radius-1.
    const int inserted_radius = closed ? -1 : tighten ? order - radius - 1 : radius;
    std::vector<std::array<std::vector<int>, 2>> queue(radius + 1);
    const auto support_bytes = limits.support_bytes_per_worker();
    const auto row_bytes = sizeof(Key) + sites.size() + 5 * sizeof(void *) +
                           6 * sizeof(int) + sizeof(Real);
    auto visit = [&](const Key &x, int cost, int inserted) {
        auto [it, added] = index.try_emplace(x, int(keys.size()));
        if (added) {
            if (limits.max_states && keys.size() >= *limits.max_states)
                throw SupportLimit();
            if (keys.size() >= std::size_t(std::numeric_limits<int>::max()))
                throw std::overflow_error("compact pair support exceeds the state index range");
            detail::check_support(keys.size() + 1, row_bytes, support_bytes);
            keys.push_back(&it->first);
            dist.push_back({order + 1, order + 1});
        }
        int k = it->second;
        if (dist[k][inserted] > cost) {
            dist[k][inserted] = cost;
            queue[cost][inserted].push_back(k);
        }
        return k;
    };
    Key x(sites.size(), 0);
    if (!shell || top != 1)
        basis.states[0] = {visit(x, 0, 0)};
    if (shell && top == 1) {
        for (int i : *shell->partners) {
            ++x[i];
            basis.states[1].push_back(visit(x, 0, 0));
            --x[i];
        }
    } else if (shell && top == 2) {
        basis.pairs = shell->pairs;
        for (auto [i, j] : basis.pairs) {
            ++x[i];
            ++x[j];
            basis.states[2].push_back(visit(x, 0, 0));
            --x[i];
            --x[j];
        }
    }
    for (int i = 0; !shell && top >= 1 && i < int(sites.size()); ++i) {
        ++x[i];
        basis.states[1].push_back(visit(x, 0, 0));
        for (int j = i + (p.model->atoms[sites[i].basis].twice_spin == 1);
             top >= 2 && j < int(sites.size()); ++j) {
            ++x[j];
            basis.pairs.emplace_back(i, j);
            basis.states[2].push_back(visit(x, 0, 0));
            --x[j];
        }
        --x[i];
    }
    // Any cut of an order-N path has a side of length <= floor(N/2).
    // Include the probe as a zero-cost edge on either side, at most once.
    for (int n = 0; n <= radius; ++n)
        for (int used = 0; used <= 1; ++used)
            for (int k : queue[n][used]) {
                if (dist[k][used] != n)
                    continue;
                auto reach = [&](const Local &term, int cost, int inserted) {
                    term.visit(*keys[k], [&](const Key &next, Complex) {
                        if (shell && inserted && !used && reference->parity) {
                            // Both endpoints have even grade. The lone
                            // insertion cannot connect opposite parities.
                            const auto &old = *keys[k];
                            int change = next[term.i] - old[term.i];
                            if (term.j >= 0)
                                change += next[term.j] - old[term.j];
                            if (change % 2 || (reference->conserving && change != 2))
                                return;
                        }
                        if (next[term.i] <= cap && (term.j < 0 || next[term.j] <= cap))
                            visit(next, cost, inserted);
                    });
                };
                // Under grade conservation Q acts on an undressed vacuum.
                // Generate its nontrivial outputs only from that endpoint.
                if (!used && n <= inserted_radius && (!shell || !reference->conserving || k == 0))
                    for (const auto &op : probes)
                        reach(op, n, 1);
                if (n < (used ? inserted_radius : radius))
                    for (const auto &term : bonds)
                        reach(term, n + 1, used);
            }
    const int d = keys.size();
    std::vector<Real> energy(d);
    for (int k = 0; k < d; ++k) {
        if (reference)
            energy[k] = (*reference)(*keys[k]);
        else
            for (int i = 0; i < int(sites.size()); ++i) {
                int level = (*keys[k])[i];
                const auto &h = p.onsite[sites[i].basis];
                energy[k] += checked_real(h(level, level) - h(0, 0), "pair state energy");
            }
        basis.distance.push_back(tighten ? dist[k][0] : std::min(dist[k][0], dist[k][1]));
    }
    std::optional<ProbeCuts> cuts;
    auto assemble = [&](const Local *terms, std::size_t count) {
        std::vector<Eigen::Triplet<Complex>> entries;
        for (int col = 0; col < d; ++col)
            for (std::size_t t = 0; t < count; ++t)
                terms[t].visit(*keys[col], [&](const Key &next, Complex z) {
                    if (z == Complex{})
                        return;
                    auto it = index.find(next);
                    if (it != index.end() && (!cuts || cuts->accept(it->second, col))) {
                        detail::check_triplet_growth(entries, support_bytes);
                        entries.emplace_back(it->second, col, z);
                    }
                });
        Sparse op(d, d);
        op.setFromTriplets(entries.begin(), entries.end());
        return op;
    };
    auto v = assemble(bonds.data(), bonds.size());
    if (tighten)
        cuts.emplace(basis, v, order);
    std::vector<Sparse> ops;
    for (const auto &probe : probes)
        ops.push_back(assemble(&probe, 1));
    if (cuts) {
        cuts->finish(basis, energy, v, ops, stats, !shell);
        cuts.reset();
    }
    if (shell) {
        // Every PCAT correction joins two shell endpoints through lower
        // rows. Keep all lower levels inside the ball as a single block.
        // The lower wave has different origins, so it must not be clipped
        // a second time using distances from the shell.
        record(stats, energy.size(), basis.pairs.size(), 0);
        if (top < 2) {
            stats.largest_frozen_states = std::max(stats.largest_frozen_states, energy.size());
            return shell->target->exterior(sites.size(), basis.states[top], energy, v, order,
                                           shell->partners);
        }
        ++stats.compact_solves;
        return shell->target->active(basis, energy, v, order, ops, stats);
    }
    std::size_t rows = basis.pairs.size();
    for (int step : basis.distance)
        rows += std::max(0, order + 1 - 2 * step) - (step == 0);
    record(stats, energy.size(), basis.pairs.size(), rows);
    if (reference && !tighten && top > 0)
        partition_sectors(basis, v);
    if (top < 2) {
        stats.largest_frozen_states = std::max(stats.largest_frozen_states, energy.size());
        return conditioned_pair(basis, energy, v, order, 2 - top);
    }
    ++stats.compact_solves;
    return finite_pair(basis, energy, v, order, std::move(ops));
}

// A union of translated insertions can exceed the search budget even
// when its individual columns fit. Split only that failure. Each retry
// solves all Hamiltonian sectors and independently enforces max_states.
FinitePair compact_pair(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites,
                        int order, const std::vector<LocalPairProbe> &sources, const Limits &limits,
                        PairInteraction &stats,
                        const pair_detail::IsingDiagonal *reference = nullptr,
                        const Shell *shell = nullptr) {
    try {
        return compact_batch(p, cluster, sites, order, sources, limits, stats, reference, shell);
    } catch (const SupportLimit &) {
        if (!limits.pair_probe_pruning || sources.size() < 2)
            throw;
    }
    const auto mid = sources.begin() + sources.size() / 2;
    PairInteraction other;
    auto left = compact_pair(p, cluster, sites, order, {sources.begin(), mid}, limits, stats,
                             reference, shell);
    auto right = compact_pair(p, cluster, sites, order, {mid, sources.end()}, limits, other,
                              reference, shell);
    if (left.pairs != right.pairs)
        throw std::logic_error("inconsistent pair rows across probe batches");
    // Keep one copy of the probe-independent operators. Append the
    // transition columns in precisely the original order for publication.
    auto append = [](auto &a, const auto &b) {
        for (std::size_t k = 0; k < a.size(); ++k) {
            auto &to = a[k];
            const auto &from = b.at(k);
            to.conservativeResize(Eigen::NoChange, to.cols() + from.cols());
            to.rightCols(from.cols()) = from;
        }
    };
    append(left.vacuum_transitions, right.vacuum_transitions);
    append(left.single_transitions, right.single_transitions);
    append(left.pair_transitions, right.pair_transitions);
    left.perturbation_norm = std::max(left.perturbation_norm, right.perturbation_norm);
    pair_detail::merge_support(stats, other);
    ++stats.probe_batch_splits;
    return left;
}

// A bond source may be the only link between two disjoint perturbation
// supports. The complete grade-0,1,2 PCAT frames factor on these supports
// (docs/two-particle-architecture.md). Only response rows are needed here.
struct Fragment {
    Cluster terms;
    std::vector<Site> sites;
    std::deque<Matrix> operators;
    std::vector<LocalPairProbe> probes;
    FinitePair solution;

    int add(Site site, Matrix op) {
        for (int i = 0; i < int(probes.size()); ++i)
            if (probes[i].sites[0] == site && *probes[i].op == op)
                return i;
        operators.push_back(std::move(op));
        probes.push_back({{site}, &operators.back()});
        return int(probes.size()) - 1;
    }
};

struct Product {
    int target;
    std::array<int, 2> column;
};

std::optional<FinitePair> split_response(const Prepared &p, const Cluster &cluster,
                                         const std::vector<Site> &sites, int order,
                                         const std::vector<LocalPairProbe> &sources,
                                         const Limits &limits, PairInteraction &stats) {
    if (cluster.empty() || sources.empty())
        return {};
    const int count = sites.size();
    auto index = [&](Site s) {
        auto it = std::lower_bound(sites.begin(), sites.end(), s);
        if (it == sites.end() || *it != s)
            throw std::logic_error("missing pair fragment site");
        return int(it - sites.begin());
    };
    std::vector<int> side(count), local(count), anchors;
    std::iota(side.begin(), side.end(), 0);
    for (auto t : cluster) {
        auto endpoints = p.terms.at(t.term).sites;
        if (endpoints.size() != 2)
            return {};
        for (auto &s : endpoints)
            s.cell = s.cell + t.origin;
        int i = index(endpoints[0]), j = index(endpoints[1]);
        anchors.push_back(i);
        int from = side[j], to = side[i];
        std::replace(side.begin(), side.end(), from, to);
    }
    std::array<Fragment, 2> part;
    const int first = side.front();
    int second = -1;
    for (int i = 0; i < count; ++i) {
        if (side[i] != first) {
            if (second < 0)
                second = side[i];
            if (second != side[i])
                return {};
        }
        side[i] = side[i] != first;
        auto &piece = part[side[i]];
        local[i] = int(piece.sites.size());
        piece.sites.push_back(sites[i]);
    }
    if (second < 0)
        return {};
    for (std::size_t i = 0; i < cluster.size(); ++i)
        part[side[anchors[i]]].terms.push_back(cluster[i]);

    // Slice the actual rotated operator into matrix units on one site
    // times blocks on the other. No numerical rank or Hermiticity test.
    const auto budget = pair_detail::workspace_estimate(p, cluster, sites, sources, order, limits);
    long double cost = 0;
    auto spin = [&](Site site) { return p.model->atoms[site.basis].twice_spin; };
    std::vector<Product> products;
    for (int k = 0; k < int(sources.size()); ++k) {
        const auto &q = sources[k];
        if (q.sites.size() != 2)
            return {};
        int a = side[index(q.sites[0])], b = side[index(q.sites[1])];
        if (a == b)
            return {};
        bool flip = part[b].terms.empty() ||
                    (!part[a].terms.empty() && spin(q.sites[1]) < spin(q.sites[0]));
        if (flip)
            std::swap(a, b);
        const Site left = q.sites[flip], right = q.sites[!flip];
        const int m = spin(left) + 1, n = spin(right) + 1;
        auto offset = [&](int i, int j) { return flip ? j + n * i : i + m * j; };
        const bool bare = part[a].terms.empty();
        for (int col = 0; col < (bare ? 1 : m); ++col)
            for (int row = 0; row < (bare ? std::min(3, m) : m); ++row) {
                Matrix block(n, n);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i)
                        block(i, j) = (*q.op)(offset(row, i), offset(col, j));
                if ((block.array() == Complex{}).all())
                    continue;
                cost += sizeof(Complex) * (m * m + n * n);
                if (cost >= budget)
                    return {};
                Matrix unit = Matrix::Zero(m, m);
                unit(row, col) = 1;
                Product term{k, {}};
                term.column[a] = part[a].add(left, std::move(unit));
                term.column[b] = part[b].add(right, std::move(block));
                products.push_back(term);
            }
    }
    if (products.empty())
        return {};
    // Charge both fragments against the already admitted parent. Each
    // fragment solves its distinct columns together in the same worker.
    for (const auto &x : part)
        cost += pair_detail::workspace_estimate(p, x.terms, x.sites, x.probes, order, limits);
    if (cost > budget)
        return {};
    PairInteraction pieces;
    try {
        for (auto &x : part) {
            PairInteraction sub;
            x.solution = compact_pair(p, x.terms, x.sites, order, x.probes, limits, sub);
            pair_detail::merge_support(pieces, sub);
        }
    } catch (const SupportLimit &) {
        // A slice can have different support from the joint operator.
        return {};
    }
    pair_detail::merge_support(stats, pieces);
    ++stats.compact_solves;
    ++stats.pruned_probe_solves;
    ++stats.factorized_probe_solves;
    FinitePair out;
    out.vacuum = part[0].solution.vacuum + part[1].solution.vacuum;
    out.perturbation_norm = part[0].solution.perturbation_norm + part[1].solution.perturbation_norm;
    for (int i = 0; i < count; ++i)
        for (int j = i + (spin(sites[i]) == 1); j < count; ++j)
            out.pairs.emplace_back(i, j);
    auto allocate = [&](auto &blocks, int rows) {
        blocks.assign(order + 1, Matrix::Zero(rows, sources.size()));
    };
    allocate(out.vacuum_transitions, 1);
    allocate(out.single_transitions, count);
    allocate(out.pair_transitions, out.pairs.size());

    // Split each output row into local occupations. A double is already
    // normalized and a pair straddling the cut is a product of singles.
    auto combine = [&](auto &target, int r, int i = -1, int j = -1) {
        std::array<int, 2> row{}, grade{};
        for (int site : {i, j}) {
            if (site < 0)
                continue;
            int c = side[site];
            if (++grade[c] == 1) {
                row[c] = local[site];
                continue;
            }
            const auto &pairs = part[c].solution.pairs;
            auto key = std::pair{row[c], local[site]};
            auto it = std::lower_bound(pairs.begin(), pairs.end(), key);
            if (it == pairs.end() || *it != key)
                throw std::logic_error("missing fragment pair");
            row[c] = int(it - pairs.begin());
        }
        auto amplitudes = [&](int c) -> const std::vector<Matrix> & {
            const auto &f = part[c].solution;
            return grade[c] == 0   ? f.vacuum_transitions
                   : grade[c] == 1 ? f.single_transitions
                                   : f.pair_transitions;
        };
        const auto &x = amplitudes(0), &y = amplitudes(1);
        for (const auto &term : products)
            for (int n = 0; n <= order; ++n)
                for (int k = 0; k <= n; ++k)
                    target[n](r, term.target) +=
                        x[k](row[0], term.column[0]) * y[n - k](row[1], term.column[1]);
    };
    combine(out.vacuum_transitions, 0);
    for (int i = 0; i < count; ++i)
        combine(out.single_transitions, i, i);
    for (int r = 0; r < int(out.pairs.size()); ++r)
        combine(out.pair_transitions, r, out.pairs[r].first, out.pairs[r].second);
    return out;
}
} // namespace

std::optional<FinitePair> pair_detail::compact_ising(const Prepared &p, const Cluster &cluster,
                                                     const std::vector<Site> &sites, int order,
                                                     const std::vector<LocalPairProbe> &sources,
                                                     const Limits &limits, PairInteraction &stats,
                                                     const std::vector<Site> &frozen, Real offset,
                                                     const Target *target,
                                                     const std::vector<int> *partners) {
    if (!limits.compact_states || !limits.reference_certificate)
        return {};
    IsingDiagonal reference(p, cluster, sites, frozen, offset);
    Shell shell{target, partners, {}};
    if (!reference.certifies(target ? target->energy : 0) ||
        (target && !shell.complete(p, sites, reference)))
        return {};
    auto result = compact_pair(p, cluster, sites, order, sources, limits, stats, &reference,
                               target ? &shell : nullptr);
    if (reference.conserving)
        ++stats.ising_conserving;
    else if (reference.parity)
        ++stats.ising_parity;
    else
        ++stats.ising_energy;
    if (!frozen.empty())
        ++stats.compact_frozen;
    return result;
}

FinitePair pair_cluster_kernel(const Prepared &p, const Cluster &cluster,
                               const std::vector<Site> &sites, std::size_t order,
                               const std::vector<LocalPairProbe> &sources, const Limits &limits,
                               PairInteraction &stats, bool response_only,
                               const pair_detail::Target *target) {
    try {
        if (!stats.coupled && (p.ising || target)) {
            if (auto result = pair_detail::compact_ising(p, cluster, sites, order, sources, limits,
                                                         stats, {}, 0, target))
                return std::move(*result);
        } else if (!stats.coupled && stats.double_occupancy && limits.compact_states &&
                   limits.reference_certificate && separated(p, sites)) {
            if (response_only && limits.pair_probe_pruning)
                if (auto result = split_response(p, cluster, sites, order, sources, limits, stats))
                    return std::move(*result);
            return compact_pair(p, cluster, sites, order, sources, limits, stats);
        }
        Basis basis(*p.model, sites, limits);
        auto diagonal = reference_energies(p, basis);
        if (p.ising && *std::min_element(diagonal.begin(), diagonal.end()) < 0)
            throw std::runtime_error("unstable Ising pair reference on active support");
        auto v = sparse_cluster_operator(p, cluster, basis);
        std::vector<Sparse> operators;
        for (const auto &source : sources) {
            std::vector<Eigen::Triplet<Complex>> entries;
            add_embedded(entries, basis, source.sites, *source.op);
            auto &op = operators.emplace_back(basis.size, basis.size);
            op.setFromTriplets(entries.begin(), entries.end());
        }
        ++stats.full_solves;
        std::size_t *skipped = nullptr;
        if (stats.reduction.enabled) {
            skipped = &stats.reduction.skipped_columns;
            ++stats.reduction.wave_solves;
        }
        auto result =
            stats.coupled ? experimental::finite_coupled(basis, diagonal, v, order, operators)
            : target      ? target->active(basis, diagonal, v, order, operators, stats)
                          : finite_pair(basis, diagonal, v, order, std::move(operators), skipped);
        record(stats, basis.size, result.pairs.size(),
               target ? 0 : result.pairs.size() + order * basis.size);
        return result;
    } catch (const std::runtime_error &err) {
        std::ostringstream msg;
        msg << err.what() << ", cluster";
        for (auto instance : cluster)
            msg << " " << instance.term << "@(" << instance.origin[0] << "," << instance.origin[1]
                << "," << instance.origin[2] << ")";
        throw std::runtime_error(msg.str());
    }
}
} // namespace glc
