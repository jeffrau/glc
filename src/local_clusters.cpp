#include "inventory_budget.hpp"
#include "glc/local_clusters.hpp"
#include "abstract_pairs.hpp"
#include "coupled.hpp"
#include "finite_kernels.hpp"
#include "local_bridge.hpp"
#include "local_graphs.hpp"
#include "local_occupation.hpp"
#include "local_scalar.hpp"
#include "local_space.hpp"
#include "local_subsets.hpp"
#include "local_waves.hpp"
#include "symmetry_internal.hpp"
#include "thermal_leaf_bound.hpp"
#include "thermal_response.hpp"
#include "thermal_sum.hpp"
#include "workspace.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <set>
#include <sstream>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
using namespace local_detail;
using Coefficients = std::vector<Complex>;
template <class Map, class Key>
void increment(Map &map, const Key &key, std::size_t n, Complex z, std::size_t order) {
    if (z == Complex{})
        return;
    auto &dest = map.try_emplace(key, order + 1).first->second;
    dest[n] += z;
}
template <class Map> void combine(Map &dest, const Map &src, Real sign) {
    for (const auto &[key, v] : src) {
        auto &w = dest.try_emplace(key, v.size()).first->second;
        for (std::size_t n = 0; n < v.size(); ++n)
            w[n] += sign * v[n];
    }
}
// Neumaier sums for the many translations of each hopping key. Keep
// the correction local to the subtraction or the final extensive sum.
using Hops = std::map<HoppingKey, Coefficients>;
void add_hopping(Hops &sum, Hops &correction, const Hops &source, Real sign,
                 std::size_t length) {
    auto error = [](Real a, Real b, Real c) {
        return std::abs(a) >= std::abs(b) ? (a - c) + b : (b - c) + a;
    };
    for (const auto &[key, v] : source) {
        auto &dest = sum.try_emplace(key, length).first->second;
        auto &lost = correction.try_emplace(key, length).first->second;
        const auto start = length - v.size();
        for (std::size_t k = start; k < length; ++k) {
            Complex a = dest[k], b = sign * v[k - start], next = a + b;
            lost[k] += Complex(error(a.real(), b.real(), next.real()),
                               error(a.imag(), b.imag(), next.imag()));
            dest[k] = next;
        }
    }
}
// Keys already contain translation-invariant displacements. Projecting onto
// these keys commutes with each child injection, including repeated embeddings.
// Retain both vertices until the graph is embedded. The source index has
// a different meaning from a particle flavour, even on a one-block cell.
struct Mark {
    int a, b, channel, row, column;
    auto operator<=>(const Mark &) const = default;
};
struct Weight {
    std::map<Mark, Coefficients> marked;
    topology::PairRows marked_pairs;
    Series scalar, expectation;
    std::map<HoppingKey, Coefficients> hopping;
    std::map<PairKey, Coefficients> interaction;
    CoupledKernels coupled;
    std::map<std::pair<int, HoppingKey>, Coefficients> singles;
    std::map<std::pair<int, PairTransitionKey>, Coefficients> pairs;
    std::size_t size = 0, bytes = 0, components = 0;
    bool compact = false, rooted = false;
    Separation separation = Separation::exhaustive;
    ChargeCheck charges;
    RepresentationCheck representations;
    Real peak_forbidden_rhs = 0;
    bool protected_shells = false;
    bool workspace_switch = false, matrix_free_vacuum = false;
    std::optional<WaveStorage> waves;
    std::size_t removed = 0;
    std::size_t placements = 0;
    bool reused = false, spatial = false;
    explicit Weight(int n) : scalar(n), expectation(n) {}
    // Only saved child weights can be shortened. Their last power always
    // equals the requested order. Retain even the smallest nonzero residual.
    void pack_hopping() {
        for (auto it = hopping.begin(); it != hopping.end();) {
            auto &v = it->second;
            auto first = std::find_if(v.begin(), v.end(), [](Complex z) { return z != Complex{}; });
            if (first == v.end()) {
                it = hopping.erase(it);
                continue;
            }
            if (first != v.begin())
                v = Coefficients(first, v.end());
            ++it;
        }
    }
    void subtract(const Weight &w, Hops &correction) {
        scalar = scalar - w.scalar;
        expectation = expectation - w.expectation;
        add_hopping(hopping, correction, w.hopping, -1, scalar.c.size());
        combine(interaction, w.interaction, -1);
        combine(coupled.single, w.coupled.single, -1);
        combine(coupled.conversion, w.coupled.conversion, -1);
        combine(singles, w.singles, -1);
        combine(pairs, w.pairs, -1);
    }
};
// Real-space keys carry displacements between the row and column anchors.
// Apply the sector rotation before reducing the finite answer in its actual
// embedding. Graph reuse has already restored the representative's labels.
Weight transport(const Weight &w, const PermutationSymmetry &op,
                 const std::vector<ExcitationFlavor> &flavors) {
    using namespace symmetry_detail;
    auto &u = *op.action;
    Weight out(int(w.scalar.order()));
    out.scalar = w.scalar;
    out.expectation = w.expectation;
    out.size = w.size;
    out.bytes = w.bytes;
    out.components = w.components;
    out.rooted = w.rooted;
    out.placements = w.placements;
    out.reused = true;
    out.spatial = true;
    auto add = [&](auto &table, auto key, const Coefficients &coeff, Complex factor) {
        for (std::size_t n = 0; n < coeff.size(); ++n)
            increment(table, key, n, factor * conjugate(coeff[n], u.anti), coeff.size() - 1);
    };
    auto shift = [&](int f) { return op.basis_shift.at(flavors.at(f).basis); };
    auto rotate_delta = [&](Cell x) { return rotate(op.rotation, x); };
    for (auto &[k, c] : w.hopping) {
        auto d = rotate_delta(k.displacement) + shift(k.b) - shift(k.a);
        for (auto [a, x] : u.flavors.at(k.a))
            for (auto [b, y] : u.flavors.at(k.b))
                add(out.hopping, HoppingKey{a, b, d}, c, x * std::conj(y));
    }
    for (auto &[address, c] : w.singles) {
        auto &k = address.second;
        for (auto &target : u.channels.at({address.first, k.b})) {
            auto d = rotate_delta(k.displacement) + target.shift - shift(k.a);
            for (auto [a, x] : u.flavors.at(k.a))
                add(out.singles, std::pair{target.key.first, HoppingKey{a, target.key.second, d}},
                    c, x * target.factor);
        }
    }
    auto pair = [&](const PairType &k, auto emit) {
        auto p = shift(k.a), q = rotate_delta(k.relative) + shift(k.b);
        for (auto [a, x] : u.flavors.at(k.a))
            for (auto [b, y] : u.flavors.at(k.b)) {
                Site left{p, flavors.at(a).basis}, right{q, flavors.at(b).basis};
                if (right < left)
                    emit(PairType{b, a, p - q}, q, x * y);
                else
                    emit(PairType{a, b, q - p}, p, x * y);
            }
    };
    for (auto &[k, c] : w.interaction)
        pair(k.row, [&](PairType a, Cell p, Complex x) {
            pair(k.column, [&](PairType b, Cell q, Complex y) {
                add(out.interaction, PairKey{a, b, rotate_delta(k.displacement) + q - p}, c,
                    x * std::conj(y));
            });
        });
    for (auto &[address, c] : w.pairs) {
        auto &k = address.second;
        pair(k.row, [&](PairType a, Cell p, Complex x) {
            for (auto &target : u.channels.at({address.first, k.component})) {
                auto d = rotate_delta(k.displacement) + target.shift - p;
                add(out.pairs,
                    std::pair{target.key.first, PairTransitionKey{a, target.key.second, d}}, c,
                    x * target.factor);
            }
        });
    }
    return out;
}
struct Component {
    int channel, index;
    FactoredOperator op;
};
struct Image {
    std::vector<Site> sites; // in representative order
    std::optional<Weight> *result;
};
struct Group {
    std::size_t first;
    std::vector<int> order;
    std::vector<Image> images;
};
struct Problem {
    const CompiledModel &model;
    int order;
    const LocalRequest &request;
    WaveStorage storage;
    int sectors;
    Model geometry;
    Prepared graph;
    BondTables tables;
    std::vector<std::vector<Component>> roots, links;
    std::map<int, std::vector<Component>> onsite;
    mutable Workspace workspace;
    int count;
    Problem(const CompiledModel &m, int n, const LocalRequest &r)
        : model(m), order(n), request(r), storage(r.storage_mode()),
          sectors(r.pairs                              ? 2
                  : r.excitations || !r.probes.empty() ? 1
                                                       : 0),
          geometry(m.geometry()), workspace(r.max_local_workspace_bytes),
          count(int(m.terms.size())) {
        graph.model = &geometry;
        for (const auto &op : m.terms)
            graph.terms.push_back({-1, op.sites, {}, {}});
        std::map<std::vector<Site>, int> by_support;
        auto insert = [&](const LocalProbe &channel, int p) {
            if (channel.components.empty())
                throw std::invalid_argument("empty local probe");
            int idx = 0;
            for (auto &component : channel.components) {
                auto op = rotate_component(m, component, geometry.dimension);
                if (r.limits.abstract_graphs && op.sites.size() == 2) {
                    links.push_back({Component{p, idx++, std::move(op)}});
                    continue;
                }
                if ((r.limits.reuse_response || r.limits.abstract_graphs) && op.sites.size() == 1) {
                    onsite[op.sites[0].basis].push_back({p, idx++, std::move(op)});
                    continue;
                }
                auto [it, first] = by_support.try_emplace(op.sites, int(roots.size()));
                if (first) {
                    roots.emplace_back();
                    graph.terms.push_back({-1, op.sites, {}, {}});
                }
                roots[it->second].push_back({p, idx++, std::move(op)});
            }
        };
        if (r.observable)
            insert(*r.observable, -1);
        for (int j = 0; j < int(r.probes.size()); ++j)
            insert(r.probes[j], j);
    }
    bool marker(const Instance &instance) const {
        return instance.term >= count;
    }
    Weight solve(const Cluster &cluster, int isolated = -1, std::span<const Image> images = {},
                 std::span<const int> vertices = {}, const topology::Sites &support = {},
                 topology::PairRows *pair_rows = nullptr) const {
        auto sites = support.empty() ? cluster_sites(graph, cluster) : support;
        if (isolated >= 0)
            sites.push_back({{}, isolated});
        std::vector<Action> bonds, probes;
        struct Source {
            const Component *part;
            Cell origin;
        };
        std::vector<Source> channels;
        bool rooted = false, dynamic = false;
        Weight w(order);
        if (pair_rows)
            w.marked_pairs = std::move(*pair_rows);
        auto place = [&](const std::vector<Component> &list, Cell origin) {
            ++w.placements;
            for (const auto &q : list) {
                channels.push_back({&q, origin});
                probes.emplace_back(q.op, origin, sites);
                dynamic |= q.channel >= 0;
            }
        };
        for (auto i : cluster) {
            if (marker(i)) {
                rooted = true;
                place(roots.at(i.term - count), i.origin);
            } else
                bonds.emplace_back(model.terms[i.term], i.origin, sites, tables[i.term].get());
        }
        // Onsite probes on a disconnected spectator have zero linked weight.
        // Apply every internal probe to the same finite PCAT frame. Order zero
        // is accounted for by one isolated solve per occupied basis position.
        if (!rooted)
            for (auto s : sites)
                if (auto it = onsite.find(s.basis); it != onsite.end())
                    place(it->second, s.cell);
        // Each marked bond is inserted exactly once at its own origin.
        // Its endpoints need not be linked by the Hamiltonian.
        for (const auto &list : links) {
            const auto &ends = list.front().op.sites;
            for (auto site : sites)
                if (site.basis == ends.front().basis &&
                    std::binary_search(sites.begin(), sites.end(),
                                       Site{site.cell + ends.back().cell, ends.back().basis}))
                    place(list, site.cell);
        }
        const int begin = rooted || isolated >= 0 || !links.empty() ? 0 : 1;
        int requested = (rooted || isolated >= 0) && !dynamic ? 0 : sectors;
        const bool energy_only = !sectors && !request.thermal && !request.observable &&
                                 !rooted && isolated < 0;
        Space s(model, sites, bonds, probes, requested, order, request.limits, request.thermal,
                1, false, request.max_local_workspace_bytes, energy_only);
        if (w.marked_pairs.stats.enabled && !s.singles.empty() && !s.basis.protected_shells) {
            w.marked_pairs.stats.wave_solves = 1;
            s.basis.skipped = &w.marked_pairs.stats.skipped_columns;
        }
        w.rooted = rooted || isolated >= 0;
        w.size = s.size();
        w.compact = s.compact;
        w.separation = s.basis.separation;
        w.charges = s.charges;
        w.representations = s.representations;
        w.protected_shells = s.basis.protected_shells;
        w.removed = s.compact ? s.pre_filter_size - s.size() : 0;
        const bool eligible = !s.singles.empty() && s.compact && request.split_components;
        std::optional<Workspace::Lease> lease;
        auto sparse_solve = [&](bool automatic) {
            return sparse_local_waves(s, bonds, probes, order, request.max_local_workspace_bytes,
                                      w.bytes, workspace, lease, automatic, w.workspace_switch);
        };
        std::optional<FinitePair> sparse;
        if (storage == WaveStorage::sparse && !s.singles.empty())
            sparse = sparse_solve(false);
        else if (storage == WaveStorage::automatic && eligible)
            sparse = sparse_solve(true);
        if (!sparse && s.basis.protected_shells)
            s.basis.parts.clear(); // sparse heuristic declined the single-domain solve
        long double p = std::max<std::size_t>({1, s.singles.size(), s.basis.pairs.size()});
        Sparse v;
        std::vector<Sparse> ops;
        long double source_rows = (order + 1.L) * w.size, max_component = w.size;
        long double history = (order + 2.L) * w.size * p;
        long double vacuum_rows = 2.L * (order + 1) * w.size;
        if (!sparse && !s.singles.empty() && request.split_components &&
            !s.basis.protected_shells) {
            v = s.embed(bonds);
            partition_sectors(s.basis, v);
            w.components = std::max<std::size_t>(1, s.basis.parts.size());
            if (!s.basis.parts.empty()) {
                history = 0;
                max_component = 0;
                for (const auto &part : s.basis.parts) {
                    max_component = std::max<long double>(max_component, part.rows.size());
                    // The frame stores each allowed cut and at most one
                    // full-height RHS. Retained rows have distance zero.
                    long double rows = part.rows.size();
                    if (s.basis.distance.empty())
                        rows *= order + 2;
                    else
                        for (int i : part.rows)
                            rows += order + 1 - 2 * s.basis.distance[i];
                    for (const auto &cols : part.columns)
                        history = std::max(history, rows * cols.size());
                }
                if (!probes.empty()) {
                    // Only the vacuum component can supply input columns, but
                    // an arbitrary probe can leave it. Keep *all* output rows.
                    const auto &vac = s.basis.parts.front();
                    if (vac.columns[0].size() != 1)
                        throw std::logic_error("vacuum component missing");
                    auto &index = s.basis.source_index;
                    index.assign(w.size, -1);
                    for (const auto &q : probes) {
                        const auto &op = ops.emplace_back(s.embed({&q, 1}, vac.rows));
                        for (int col : vac.rows)
                            for (Sparse::InnerIterator e(op, col); e; ++e)
                                if (e.value() != Complex{} && index[e.row()] == -1)
                                    index[e.row()] = s.basis.source_count++;
                    }
                    source_rows = (order + 1.L) * s.basis.source_count;
                    if (!s.basis.distance.empty()) {
                        // Q costs no powers. At cut k, its output must
                        // be reachable in k steps from the vacuum (with
                        // Q) and N-k steps from the final sector (no Q).
                        const auto &distance = s.basis.distance;
                        std::vector<int> counts(order / 2 + 1);
                        for (std::size_t i = 0; i < w.size; ++i)
                            if (index[i] >= 0)
                                ++counts.at(distance[i]);
                        std::vector<int> next(counts.size());
                        for (std::size_t k = 1; k < counts.size(); ++k)
                            next[k] = next[k - 1] + counts[k - 1];
                        for (std::size_t i = 0; i < w.size; ++i)
                            if (index[i] >= 0)
                                index[i] = next[distance[i]]++;
                        source_rows = 0;
                        for (int k = 0; k <= order; ++k) {
                            int height = next[std::min(k, order - k)];
                            s.basis.source_height.push_back(height);
                            source_rows += height;
                        }
                        vacuum_rows = (order + 2.L) *
                                      std::max<std::size_t>(vac.rows.size(), s.basis.source_count);
                    }
                }
            }
        }
        if (v.rows() && !s.singles.empty() && request.split_components) {
            // Exactly the same test as the wave operator. Each component
            // uses real history only if every Hamiltonian entry there is real.
            bool real = true;
            for (int k = 0; k < v.nonZeros(); ++k)
                if (v.valuePtr()[k].imag() != 0) {
                    real = false;
                    break;
                }
            if (real)
                history *= .5L;
        }
        long double estimate =
            sizeof(Complex) *
            (request.thermal ? 3.L * w.size * w.size
                             : history + source_rows * probes.size() + vacuum_rows +
                                   (order + 1.L) * 20 * p * p + 2 * max_component * probes.size());
        if (request.coupled) {
            estimate += sizeof(Complex) *
                        experimental::additional_history(
                            w.size, s.singles.size() + s.basis.pairs.size(), probes.size(), order);
        }
        w.matrix_free_vacuum = s.vacuum && request.matrix_free_vacuum;
        if (w.matrix_free_vacuum)
            estimate = s.vacuum_workspace();
        if (!sparse && estimate > request.max_local_workspace_bytes) {
            if (storage != WaveStorage::automatic || !eligible || w.workspace_switch)
                throw std::length_error(
                    "local dense workspace estimate exceeds max_local_workspace_bytes");
            // Dense was preferred for speed but cannot fit. Release its
            // projected operators before constructing the matrix-free path.
            v = Sparse{};
            ops.clear();
            s.basis.source_index.clear();
            s.basis.source_height.clear();
            s.basis.source_count = 0;
            sparse = sparse_solve(false);
            w.workspace_switch = true;
        }
        if (!sparse) {
            w.bytes = std::size_t(estimate);
            lease.emplace(workspace, w.bytes);
        }
        auto replicate = [&]() {
            for (auto &image : images) {
                *image.result = w;
                image.result->value().reused = true;
            }
            return std::move(w);
        };
        if (s.vacuum) {
            w.scalar = w.matrix_free_vacuum ? s.streamed_vacuum_energy(bonds)
                                            : s.assembled_vacuum_energy(bonds);
            return replicate();
        }
        if (!sparse && !v.rows())
            v = s.embed(bonds);
        if (request.thermal) {
            Matrix power = Matrix::Identity(w.size, w.size);
            Series z(order, 1);
            for (int k = 1; k <= order; ++k) {
                power = ((-Real(1) / k) * (v * power)).eval();
                // This backend retains a full matrix, with no sector loop.
                Complex trace = 0, error = 0;
                if (request.limits.thermal_compensated_sums) {
                    for (Eigen::Index i = 0; i < power.rows(); ++i)
                        thermal_detail::add_compensated(trace, error, power(i, i));
                    trace += error;
                } else
                    trace = power.trace();
                // Judge the imaginary residue against the summed entries, which
                // grow with the energy unit even if the trace vanishes.
                z.c[k] = thermal_detail::real_contraction(
                             trace, Matrix::Identity(w.size, w.size), power, "thermal trace",
                             power.diagonal().cwiseAbs().sum()) /
                         Real(w.size);
            }
            w.scalar = logarithm(z);
            return replicate();
        }
        if (!sparse && ops.empty())
            for (const auto &q : probes)
                ops.push_back(s.embed({&q, 1}));
        if (s.singles.empty()) {
            if (!w.rooted)
                w.scalar = finite_ground(s.energies, v, Sparse{}, order, false, true, s.support_bytes).first;
            if (!channels.empty()) {
                auto ground = finite_vacuum_state(s.energies, v, order);
                for (int j = 0; j < int(ops.size()); ++j)
                    if (channels[j].part->channel < 0)
                        for (int n = begin; n <= order; ++n) {
                            Complex sum{};
                            for (int k = 0; k <= n; ++k)
                                sum += ground[k].dot(ops[j] * ground[n - k]);
                            w.expectation.c[n] += checked_real(sum, "local static expectation");
                        }
            }
            return replicate();
        }
        FinitePair f;
        if (sparse) {
            w.waves = WaveStorage::sparse;
            f = std::move(*sparse);
            w.components = s.basis.parts.size();
        } else {
            w.waves = WaveStorage::dense;
            // The explicit operators already address rows by index.
            if (request.coupled) {
                std::vector<experimental::Raise> raise;
                for (const auto &single : s.singles) {
                    auto &map = raise.emplace_back(w.size, -1);
                    for (int i = 0; i < int(w.size); ++i) {
                        State state = *s.tuples.at(i);
                        if (!state[single.site]) {
                            state[single.site] = single.level;
                            map[i] = s.index.at(state);
                        }
                    }
                }
                s.release_lookup();
                f = experimental::finite_coupled(s.basis, s.energies, v, order, ops, raise);
            } else {
                s.release_lookup();
                f = finite_pair(s.basis, s.energies, v, order, std::move(ops));
            }
        }
        w.peak_forbidden_rhs = f.peak_forbidden_rhs;
        auto project = [&](const std::vector<Site> &target, Weight &dest) {
            auto site = [&](int i) { return target.at(s.singles[i].site); };
            auto flavor = [&](int i) { return s.singles[i].flavor; };
            // The graph permutation can reverse the geometric order of an
            // occupied pair. Exchange the two flavor labels and re-anchor both
            // matrix axes and the source relative to the new left site.
            std::vector<PairType> labels;
            std::vector<Cell> anchors;
            for (auto [i, j] : s.basis.pairs) {
                if (site(j) < site(i))
                    std::swap(i, j);
                labels.push_back({flavor(i), flavor(j), site(j).cell - site(i).cell});
                anchors.push_back(site(i).cell);
            }
            auto marked_pair = [&](int a) {
                auto [i, j] = s.basis.pairs[a];
                return topology::PairEnd{vertices[s.singles[i].site], vertices[s.singles[j].site],
                                         flavor(i), flavor(j)};
            };
            auto pair = [&](int a) { return labels[a]; };
            auto anchor = [&](int a) { return anchors[a]; };
            if (!dest.rooted)
                dest.scalar = f.vacuum;
            for (int n = 0; n <= order; ++n) {
                if (n >= begin) {
                    for (int k = 0; k < int(channels.size()); ++k) {
                        const auto &q = *channels[k].part;
                        auto origin = rooted ? channels[k].origin : target.at(probes[k].a).cell;
                        if (q.channel < 0) {
                            dest.expectation.c[n] +=
                                checked_real(f.vacuum_transitions[n](0, k), "local probe mean");
                            continue;
                        }
                        for (int i = 0; i < int(s.singles.size()); ++i)
                            if (!vertices.empty())
                                increment(dest.marked,
                                          Mark{vertices[s.singles[i].site], vertices[probes[k].a],
                                               q.channel, flavor(i), q.index},
                                          n, f.single_transitions[n](i, k), order);
                            else
                                increment(dest.singles,
                                          std::pair{q.channel, HoppingKey{flavor(i), q.index,
                                                                          origin - site(i).cell}},
                                          n, f.single_transitions[n](i, k), order);
                        for (int i = 0; i < int(s.basis.pairs.size()); ++i)
                            increment(dest.pairs,
                                      std::pair{q.channel, PairTransitionKey{pair(i), q.index,
                                                                             origin - anchor(i)}},
                                      n, f.pair_transitions[n](i, k), order);
                    }
                }
                if (!dest.rooted && n) {
                    if (request.coupled) {
                        for (int j = 0; j < int(s.singles.size()); ++j) {
                            for (int i = 0; i < int(s.singles.size()); ++i)
                                increment(
                                    dest.coupled.single,
                                    HoppingKey{flavor(i), flavor(j), site(j).cell - site(i).cell},
                                    n, f.single_block[n](i, j), order);
                            for (int i = 0; i < int(s.basis.pairs.size()); ++i)
                                increment(
                                    dest.coupled.conversion,
                                    ConversionKey{pair(i), flavor(j), site(j).cell - anchor(i)}, n,
                                    f.conversion[n](i, j), order);
                        }
                    }
                    // Bare hopping already belongs to the empty cluster once.
                    for (int i = 0; i < int(s.singles.size()); ++i)
                        for (int j = 0; j < int(s.singles.size()); ++j)
                            if (!vertices.empty())
                                increment(dest.marked,
                                          Mark{vertices[s.singles[i].site],
                                               vertices[s.singles[j].site], -1, flavor(i),
                                               flavor(j)},
                                          n, f.hopping[n](i, j), order);
                            else
                                increment(
                                    dest.hopping,
                                    HoppingKey{flavor(i), flavor(j), site(j).cell - site(i).cell},
                                    n, f.hopping[n](i, j), order);
                    for (int i = 0; i < int(s.basis.pairs.size()); ++i)
                        for (int j = 0; j < int(s.basis.pairs.size()); ++j)
                            if (!vertices.empty())
                                dest.marked_pairs.add(marked_pair(i), marked_pair(j), n,
                                                      f.interaction[n](i, j), order);
                            else
                                increment(dest.interaction,
                                          PairKey{pair(i), pair(j), anchor(j) - anchor(i)}, n,
                                          f.interaction[n](i, j), order);
                }
            }
        };
        for (auto &image : images) {
            auto &dest = image.result->emplace(w);
            dest.reused = true;
            project(image.sites, dest);
        }
        project(sites, w);
        return w;
    }
};
} // namespace

WaveStorage LocalRequest::storage_mode() const {
    if (sparse_waves.has_value()) {
        if (wave_storage != WaveStorage::automatic)
            throw std::invalid_argument("use only one of wave_storage and sparse_waves");
        return *sparse_waves ? WaveStorage::sparse : WaveStorage::dense;
    }
    return wave_storage;
}

// Use a superset of every possible support, including the ones that
// will never be built. No energy degeneracy or small denominator refusal
// may be hidden by reducing the catalogue.
static bool separated_catalogue(const CompiledModel &m, std::size_t size, int sectors,
                                std::size_t budget) {
    if (m.frames.size() > 128 / size || budget < 4 * 1024 * 1024)
        return false;
    std::vector<Site> sites;
    Real high = 0;
    for (int a = 0; a < int(m.frames.size()); ++a) {
        sites.insert(sites.end(), size, Site{{}, a});
        const auto &f = m.frames[a];
        for (int i : f.retained)
            high = std::max(high, (f.energies[i] - f.energies[0]).real());
    }
    return high > 0 && local_detail::separated_sums(m, sites, sectors, high);
}

LocalResult local_expansion(OperatorModel input, std::size_t n, const LocalRequest &request,
                            Progress progress) {
    const auto start = std::chrono::steady_clock::now();
    auto limits = request.limits;
    if (request.occupation_bound.has_value() &&
        (request.thermal || request.coupled || !(request.excitations || request.pairs)))
        throw std::invalid_argument(
            "occupation_bound requires local_product excitations");
    if (request.coupled &&
        (!request.pairs || request.thermal || request.observable || request.split_components ||
         limits.compact_states || limits.high_field_graphs || limits.use_symmetry ||
         request.storage_mode() != WaveStorage::dense))
        throw std::invalid_argument(
            "coupled local expansion requires exhaustive translated clusters");
    if (limits.site_clusters || limits.site_level_bound || limits.require_site_certificate ||
        !limits.parity_bloch || !limits.projective_bloch || limits.threads < 1 ||
        limits.threads > 256)
        throw std::invalid_argument("local systems require interaction clusters, "
                                    "projective sector normalization and 1..256 threads");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    if (request.thermal && request.require_vacuum_bridge)
        throw std::invalid_argument("vacuum bridge requires a zero-temperature reference");
    if (request.thermal && (request.observable || !request.probes.empty() || request.excitations ||
                            request.pairs || !request.levels.levels.empty()))
        throw std::invalid_argument(
            "use observables for thermal expectations and static susceptibilities");
    if (request.thermal_pairs && request.thermal_observables.empty())
        throw std::invalid_argument("selected susceptibilities require thermal sources");
    if (request.field_order != 2 && (!request.thermal || request.thermal_observables.size() != 1))
        throw std::invalid_argument("field_order requires a single thermal observable");
    if (!request.thermal && !request.thermal_observables.empty())
        throw std::invalid_argument("thermal observables require high_temperature");
    if (request.storage_mode() == WaveStorage::sparse &&
        (request.thermal || !limits.compact_states || !limits.reference_certificate ||
         !request.split_components ||
         !(request.excitations || request.pairs || !request.probes.empty())))
        throw std::invalid_argument(
            "sparse_waves requires compact certified local excitation sectors");
    bool rooted = request.observable || !request.probes.empty();
    if (n > 32 || (request.thermal && n < 2))
        throw std::invalid_argument("local order limit is 32 overall, thermal range 2..32");
    LocalResult out;
    auto &m = out.compiled;
    if (request.coupled && request.internal_symmetry.mode != InternalSymmetry::Mode::automatic &&
        request.internal_symmetry.mode != InternalSymmetry::Mode::off)
        throw std::invalid_argument("internal_symmetry is not supported for coupled calculations");
    m = compile_local(std::move(input), request.levels, request.thermal, limits.selection_rules,
                      request.coupled ? InternalSymmetry{} : request.internal_symmetry,
                      request.pairs ? 2 : int(request.excitations || !request.probes.empty()),
                      limits.support_bytes_per_worker());
    if (!request.thermal_observables.empty()) {
        out.thermal_response = thermal_detail::local_response(m, request, n, std::move(progress));
        const auto &t = *out.thermal_response;
        out.log_partition = t.log_partition;
        out.max_components = t.max_components;
        out.exhaustive = t.finite_traces;
        out.peak_workspace = t.peak_dense_workspace;
        out.peak_batch_workspace = t.batch_dense_workspace_bound;
        out.support_limit = n;
        auto &r = out.ground;
        r.clusters = t.clusters;
        r.enumeration = t.enumeration;
        r.phase_seconds = t.phase_seconds;
        r.phase_seconds["enumeration"] = t.enumeration_seconds;
        r.largest_cluster_states = t.largest_cluster_states;
        r.worker_threads = t.worker_threads;
        r.symmetry = t.symmetry;
        r.cache = t.cache;
        r.cache.misses = t.finite_traces;
        r.forbidden_weight_residual = t.forbidden_weight_residual;
        r.normalization_sites = m.physical_spins.value_or(1);
        r.phase_seconds["total"] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        return out;
    }
    SymmetryInfo symmetry;
    std::optional<LocalRequest> options;
    if (limits.use_symmetry) {
        options.emplace(request);
        if (!limits.symmetry)
            options->limits.symmetry = std::make_shared<SymmetryRequest>();
        std::vector<LocalProbe> extras;
        symmetry = symmetry_detail::local_plan(m, *options, &extras);
        for (auto &q : extras)
            options->probes.push_back(std::move(q));
        out.ground.symmetry.candidates = symmetry.candidates;
        out.ground.symmetry.operations = symmetry.operations.size();
    }
    OnsiteReduction reduction;
    if (request.conserved_onsite && limits.selection_rules && !request.thermal && !request.pairs)
        reduction = remove_conserved_onsite(m, symmetry, request.excitations || !request.probes.empty(),
                                            limits.support_bytes_per_worker());
    Problem problem(m, int(n), options ? *options : request);
    problem.tables = bond_tables(m, limits.kernel_cache_bytes);
    bool bridges = limits.selection_rules && !request.thermal && !rooted && problem.sectors <= 1 &&
                   odd_bridge_factors(m);
    EndpointMasks endpoints;
    if (bridges && request.endpoint_symmetry && request.excitations && !request.pairs &&
        !request.coupled && !request.observable && request.probes.empty())
        endpoints = endpoint_masks(m, limits.support_bytes_per_worker());
    out.vacuum_bridge = bridges && !problem.sectors && lifted_forest(m);
    if (request.require_vacuum_bridge && !out.vacuum_bridge)
        throw std::invalid_argument("vacuum bridge certificate failed: require a forest, invariant "
                                    "reference and odd factors without external probes");
    if (!request.thermal && n > 20 && !out.vacuum_bridge)
        throw std::invalid_argument(
            "local orders above 20 require a certified vacuum bridge bound");
    limits.selection_rules = false;
    // All local subset masks are 64-bit. The interaction enumerator
    // permits twenty instances. A separate marker consumes one slot,
    // whereas jointly solved onsite probes use no extra instance.
    rooted = !problem.roots.empty();
    if (rooted && n > 19)
        throw std::invalid_argument("local order limit is 19 for probes with separate markers");
    out.support_limit = out.vacuum_bridge ? n / 2 : n + (rooted || !problem.links.empty());
    auto &r = out.ground;
    r.normalization_sites = m.physical_spins.value_or(1);
    r.energy = Series(n);
    r.expectation = Series(n);
    r.has_observable = bool(request.observable);
    out.log_partition = Series(n);
    thermal_detail::TraceCorrection<> partition_error(n, request.thermal &&
                                                             limits.thermal_compensated_sums);
    out.pairs.order = n;
    out.pairs.flavored_hard_core = request.pairs;
    for (int a = 0; a < int(m.frames.size()); ++a) {
        const auto &f = m.frames[a];
        if (request.thermal)
            partition_error.add(out.log_partition.c, 0, std::log(Real(f.energies.size())));
        else
            r.energy.c[0] += f.energies[0].real();
        if (problem.sectors)
            for (int l : f.retained) {
                int i = int(r.flavors.size());
                r.flavors.push_back({a, l});
                increment(r.hopping, HoppingKey{i, i, {}}, 0, f.energies[l] - f.energies[0], n);
            }
    }
    if (request.coupled)
        out.pairs.coupled.emplace().single = r.hopping;
    if (problem.sectors && r.flavors.empty())
        throw std::invalid_argument("no retained local excitation flavors");
    for (auto &channel : request.probes) {
        auto &t = r.transitions.emplace_back();
        t.name = channel.name;
        for (auto &q : channel.components)
            t.positions.push_back(q.position);
    }
    if (request.pairs)
        out.pairs.transitions.resize(request.probes.size());
    OccupationRules occupation;
    if (problem.sectors && !request.coupled) {
        auto certificate = [&]() -> std::string {
            if (!request.occupation_bound.value_or(true) || !request.limits.selection_rules ||
                !request.limits.reference_certificate ||
                (limits.abstract_graphs && request.pairs && !limits.pair_reduction))
                return "disabled";
            if (request.observable || !request.probes.empty())
                return "requires unmarked excitation matrices";
            auto budget = limits.max_support_workspace_bytes;
            auto reason = occupation.certify(m, budget);
            if (!reason.empty())
                return reason;
            if (!separated_catalogue(m, out.support_limit + 1, problem.sectors, budget))
                return "cannot certify separation of all bare sectors";
            return {};
        };
        out.occupation_bound_reason = certificate();
        out.occupation_bound = out.occupation_bound_reason.empty();
        if (request.occupation_bound.value_or(false) && !out.occupation_bound)
            throw std::invalid_argument("occupation_bound failed: " + out.occupation_bound_reason);
        out.occupation_max_vertices = out.support_limit + 1;
        if (out.occupation_bound)
            out.occupation_max_vertices = std::min(out.occupation_max_vertices,
                OccupationRules::vertex_limit(n, problem.sectors));
    }
    auto filter = [&](const Cluster &c) {
        // Connected supports on e interactions have at most e+1 sites.
        // Count distinct translated sites, retaining cycles and onsite
        // terms even when the number of interactions exceeds the cap.
        if (out.occupation_bound && c.size() >= out.occupation_max_vertices &&
            cluster_sites(problem.graph, c).size() > out.occupation_max_vertices) {
            std::atomic_ref(out.occupation_rejections).fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (bridges)
            return leaves_possible(problem.graph, c, n, problem.sectors ? 2 : 0,
                                   out.rejected_extensions);
        std::size_t markers =
            std::count_if(c.begin(), c.end(), [&](auto i) { return problem.marker(i); });
        return markers <= 1 && c.size() - markers <= n;
    };
    if (limits.abstract_graphs &&
        (rooted || request.thermal || (request.pairs && !request.probes.empty()) ||
         request.coupled || limits.use_symmetry || !limits.high_field_graphs))
        throw std::invalid_argument(
            "abstract_graphs requires product blocks, local "
            "graphs and no pair weights, coupled sector or spatial override");
    auto clusters = limits.abstract_graphs
                        ? std::vector<Cluster>{}
                        : enumerate_clusters(problem.graph, out.support_limit, limits, progress,
                                             !request.thermal, problem.sectors, nullptr, filter,
                                             {.concurrent_filter = true, .stats = &r.enumeration});
    if (bridges && !out.vacuum_bridge)
        out.pruned_bridges = prune_bridges(clusters, problem.graph, n, problem.sectors == 1,
                                           endpoints, &out.pruned_endpoint_clusters);
    // An added edge can make a previously unreachable support reachable.
    // Only discard its own zero weight once all extensions exist.
    if (out.occupation_bound && !limits.abstract_graphs)
        out.occupation_skips = std::erase_if(clusters, [&](const Cluster &c) {
            return !occupation.reachable(m, c, cluster_sites(problem.graph, c), problem.sectors);
        });
    // The local graph stores only supports. Certify the operator factors
    // separately without allocating a dense two-block matrix.
    std::vector<ThermalPrefixTerm> metadata;
    if (request.thermal && limits.thermal_exact_zeros && limits.thermal_order_bound_zeros)
        for (const auto &op : m.terms) {
            auto &item = metadata.emplace_back();
            for (std::size_t j = 0; j < op.sites.size(); ++j)
                item.traceless[j] =
                    op.filters.empty() &&
                    std::all_of(op.factors.begin(), op.factors.end(), [&](const auto &f) {
                        return thermal_traceless(j ? f.right : f.left);
                    });
        }
    const bool clean_thermal = request.thermal && limits.thermal_exact_zeros;
    // The serial subtraction pass only needs a scale if the unit-scale check
    // would fail. Cache each term after admission, keeping two-block operators
    // factored and combining all contributions to an entry before taking abs.
    std::vector<Real> term_energy(clean_thermal ? m.terms.size() : 0);
    auto energy_unit = [&](const Cluster &c) {
        Real unit = 1;
        for (auto instance : c) {
            auto &scale = term_energy[instance.term];
            if (!scale) {
                const auto &op = m.terms[instance.term];
                const int d = op.left_dimension() *
                              (op.sites.size() == 1 ? 1 : int(op.factors.front().right.rows()));
                scale = 1;
                for (int i = 0; i < d; ++i)
                    for (const auto &[j, value] : op.column(i))
                        scale = std::max(scale, std::abs(value));
            }
            unit = std::max(unit, scale);
        }
        return unit;
    };
    std::map<Cluster, Weight> previous;
    glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
    storage.clusters(clusters);
    Hops correction;
    auto reduce = [&](const Cluster &c, Weight w) {
        const auto before = clean_thermal ? w.scalar.c : std::vector<Real>{};
        Real occupation_scale = 0;
        if (out.occupation_bound && !c.empty()) {
            for (const auto &[key, row] : w.hopping)
                occupation_scale = std::max(occupation_scale, topology::largest(row));
            for (const auto &[key, row] : w.interaction)
                occupation_scale = std::max(occupation_scale, topology::largest(row));
        }
        Hops child_correction;
        for (auto &sub :
             limits.high_field_graphs ? local_children(problem.graph, c) : proper_subsets(c)) {
            if (w.rooted &&
                std::none_of(sub.begin(), sub.end(), [&](auto i) { return problem.marker(i); }))
                continue;
            auto it = previous.find(canonicalize(problem.graph, sub).terms);
            if (it != previous.end())
                w.subtract(it->second, child_correction);
        }
        combine(w.hopping, child_correction, 1);
        if (clean_thermal) {
            const auto minimum = thermal_reduced_minimum(problem.graph, c, metadata);
            Real unit = 0;
            for (std::size_t k = 0; k < minimum && k <= n; ++k) {
                const Real error = std::abs(w.scalar.c[k]);
                const Real raw = std::abs(before[k]);
                if (!std::isfinite(error) || !std::isfinite(raw))
                    throw std::runtime_error("nonfinite local thermal cancellation check");
                if (error > 1e-9L * (1 + raw)) {
                    if (!unit)
                        unit = energy_unit(c);
                    // A coefficient of beta^k contains k factors of H.
                    Real scale = 1;
                    for (std::size_t j = 0; j < k; ++j)
                        scale *= unit;
                    if (!std::isfinite(scale + raw) || error > 1e-9L * (scale + raw))
                        throw std::runtime_error("local thermal linked-cluster cancellation failed");
                }
                r.forbidden_weight_residual = std::max(r.forbidden_weight_residual, error);
                w.scalar.c[k] = 0;
            }
        }
        if (out.vacuum_bridge)
            for (std::size_t k = 0; k < 2 * c.size() && k <= n; ++k) {
                r.forbidden_weight_residual =
                    std::max(r.forbidden_weight_residual, std::abs(w.scalar.c[k]));
                if (std::abs(w.scalar.c[k]) > 1e-10L * (1 + std::abs(r.energy.c[k])))
                    throw std::runtime_error("nonzero linked weight below certified bridge order");
                w.scalar.c[k] = 0;
            }
        // Discard subtraction roundoff on powers which cannot contain
        // this support. Large embedding counts otherwise spoil the low
        // coefficients when only the requested order is increased.
        // This minimum is a formal power-counting identity even when
        // symmetry and bridge selection are disabled. Every ordinary
        // interaction in a linked coefficient must occur at least once.
        if (!request.thermal && !c.empty()) {
            std::size_t minimum = c.size() - (w.rooted ? 1 : 0);
            const std::size_t vacuum = bridges ? bridge_minimum(problem.graph, c, false) : minimum;
            MinimumPowers powers;
            if (bridges && problem.sectors)
                minimum = bridge_minimum(problem.graph, c, true, &powers, endpoints);
            auto clear = [](auto &v, std::size_t through) {
                std::fill_n(v.begin(), std::min(v.size(), through), 0);
            };
            clear(w.scalar.c, vacuum);
            clear(w.expectation.c, minimum);
            auto trim = [&](auto &terms) {
                for (auto &[key, values] : terms)
                    clear(values, minimum);
            };
            if (!powers.empty())
                for (auto &[k, values] : w.hopping) {
                    HoppingKey endpoints{r.flavors.at(k.a).basis, r.flavors.at(k.b).basis,
                                         k.displacement};
                    clear(values, powers.at(endpoints));
                }
            if (request.coupled) {
                auto check = [&](const auto &map) {
                    for (const auto &[key, values] : map)
                        for (std::size_t k = 0; k < minimum; ++k) {
                            Real error = std::abs(values[k]);
                            if (!std::isfinite(error) || error > 1e-9L)
                                throw std::runtime_error(
                                    "coupled local subtraction left a forbidden coefficient");
                            r.forbidden_weight_residual =
                                std::max(r.forbidden_weight_residual, error);
                        }
                };
                check(w.hopping);
                check(w.singles);
                check(w.pairs);
                check(w.interaction);
                check(w.coupled.single);
                check(w.coupled.conversion);
                trim(w.coupled.single);
                trim(w.coupled.conversion);
            }
            if (out.occupation_bound) {
                // The raw matrix still contains lower sectors and spectators.
                // Only enforce the occupation orders after child subtraction.
                const auto vertices = cluster_sites(problem.graph, c).size();
                auto check = [&](auto &rows, int particles) {
                    auto floor = OccupationRules::minimum_order(vertices, particles);
                    if (floor <= minimum)
                        return;
                    for (auto &[key, row] : rows)
                        r.forbidden_weight_residual =
                            std::max(r.forbidden_weight_residual,
                                     topology::forbid_powers(row, floor, occupation_scale));
                };
                check(w.hopping, 1);
                check(w.interaction, 2);
            }
            if (powers.empty())
                trim(w.hopping);
            trim(w.singles);
            trim(w.pairs);
            trim(w.interaction);
        }
        if (w.spatial)
            ++r.symmetry.clusters_reused;
        else if (w.reused)
            ++r.cache.hits;
        else {
            // A singleton with no onsite term can be an empty graph node.
            out.compact += w.size && w.compact;
            out.exhaustive += w.size && !w.compact;
            out.energy_sum_certificates += w.separation == Separation::sums;
            out.charge_certificates += w.separation == Separation::charges;
            out.charge_limit_fallbacks += w.charges.limited;
            out.representation_certificates += w.protected_shells;
            out.peak_forbidden_rhs = std::max(out.peak_forbidden_rhs, w.peak_forbidden_rhs);
            out.compact_representation_solves += w.protected_shells && w.compact;
            out.representation_limit_fallbacks += w.representations.limited;
            out.representation_comparisons += w.representations.comparisons;
            out.peak_rank_columns =
                std::max(out.peak_rank_columns, w.representations.peak_rank_columns);
            out.peak_representation_entries =
                std::max(out.peak_representation_entries, w.representations.peak_entries);
            out.peak_charge_entries = std::max(out.peak_charge_entries, w.charges.peak_entries);
            out.removed_source_rows += w.removed;
            out.matrix_free_vacuum_solves += w.matrix_free_vacuum;
            out.dense_wave_solves += w.waves == WaveStorage::dense;
            out.sparse_wave_solves += w.waves == WaveStorage::sparse;
            out.workspace_switches += w.workspace_switch;
        }
        out.max_components = std::max(out.max_components, w.components);
        out.peak_workspace = std::max(out.peak_workspace, w.bytes);
        r.largest_cluster_states = std::max(r.largest_cluster_states, w.size);
        if (w.placements) {
            r.response_clusters += w.placements;
            if (!w.reused)
                ++r.response_solves;
            r.expectation = r.expectation + w.expectation;
            for (const auto &[key, v] : w.singles)
                if (key.first < int(request.probes.size()))
                    for (std::size_t k = 0; k <= n; ++k)
                        increment(r.transitions[key.first].amplitudes, key.second, k, v[k], n);
            for (const auto &[key, v] : w.pairs)
                if (key.first < int(request.probes.size()))
                    for (std::size_t k = 0; k <= n; ++k)
                        increment(out.pairs.transitions[key.first], key.second, k, v[k], n);
        }
        if (!w.rooted) {
            ++r.clusters;
            if (request.thermal) {
                for (std::size_t k = 0; k <= n; ++k)
                    partition_error.add(out.log_partition.c, k, w.scalar.c[k]);
            } else
                r.energy = r.energy + w.scalar;
            add_hopping(r.hopping, correction, w.hopping, 1, n + 1);
            combine(out.pairs.coefficients, w.interaction, 1);
            if (request.coupled) {
                combine(out.pairs.coupled->single, w.coupled.single, 1);
                combine(out.pairs.coupled->conversion, w.coupled.conversion, 1);
            }
        }
        if (!c.empty() && c.size() < out.support_limit) {
            if (limits.high_field_graphs)
                w.pack_hopping();
            storage.key(previous, c);
            storage.payload(w.scalar);
            storage.payload(w.expectation);
            storage.payload(w.hopping);
            storage.payload(w.interaction);
            storage.payload(w.marked);
            storage.take(1, w.marked_pairs.bytes());
            storage.payload(w.coupled.single);
            storage.payload(w.coupled.conversion);
            storage.payload(w.singles);
            storage.payload(w.pairs);
            previous.emplace(c, std::move(w));
        }
    };
    // With only onsite probes the isolated pass owns order zero. For a
    // measured edge keep order zero inside the same marked subtraction,
    // since neither endpoint by itself represents the inserted operator.
    if (problem.links.empty())
        for (const auto &[basis, list] : problem.onsite)
            reduce({}, problem.solve({}, basis));
    if (limits.abstract_graphs) {
        auto lattice = LocalGraphs(m).lattice();
        const bool reduced_pairs = request.pairs && limits.pair_reduction;
        if (out.occupation_bound)
            out.support_limit = out.occupation_max_vertices - 1;
        topology::PairRules rules;
        rules.centered = rules.linear = reduced_pairs && !request.observable;
        for (auto &frame : m.frames) {
            if (!rules.linear)
                break;
            // Excluded local flavours could mediate a higher-order
            // interaction even with a conserved number of occupied blocks.
            if (frame.retained.size() + 1 != std::size_t(frame.energies.size()))
                rules.centered = rules.linear = false;
            for (auto i : frame.retained)
                rules.gap((frame.energies[i] - frame.energies[0]).real());
        }
        if (rules.linear)
            for (auto &op : m.terms) {
                int d = op.left_dimension();
                auto count = d * std::size_t(m.frames[op.sites.back().basis].energies.size());
                if (op.sites.size() == 1)
                    count = d;
                if (count > 1024) {
                    rules.centered = rules.linear = false;
                    break;
                }
                for (int i = 0; i < int(count); ++i)
                    for (auto [j, z] : op.column(i))
                        if (z != Complex{})
                            rules.transition(i, j, d, op.sites.size() == 2);
            }
        if (rules.linear) {
            out.pairs.reduction.linear = true;
            out.support_limit = std::min<std::size_t>(out.support_limit, 1);
        }
        for (auto &link : problem.links)
            lattice.mark(link.front().op.sites);
        topology::Catalogue cat(std::move(lattice), out.support_limit + 1, limits, progress);
        r.enumeration.candidates = cat.candidates;
        r.enumeration.accepted = cat.nodes.size();
        struct Task {
            std::size_t id;
            Weight w;
            std::exception_ptr error;
            std::size_t children = 0;
            Real residual = 0;
            bool unreachable = false;
        };
        std::vector<std::optional<Weight>> reduced(cat.nodes.size());
        auto solve = [&](Task &t) {
            auto &node = cat.nodes[t.id];
            topology::PairRows plan;
            if (reduced_pairs && !plan.prepare(node, n, rules)) {
                t.w.marked_pairs = std::move(plan);
                return;
            }
            auto vertices = topology::sorted_indices(node.sites);
            topology::Sites sites;
            for (int v : vertices)
                sites.push_back(node.sites[v]);
            auto c = topology::internal(problem.graph, sites);
            auto &w = t.w;
            if (out.occupation_bound && !occupation.reachable(m, c, sites, problem.sectors)) {
                t.unreachable = true;
                return;
            }
            if (!c.empty() || !problem.links.empty())
                w = problem.solve(c, -1, {}, vertices, sites, &plan);
            else
                w.marked_pairs = std::move(plan);
            Real scale =
                std::max(topology::largest(w.scalar.c), topology::largest(w.expectation.c));
            for (auto &[k, row] : w.marked)
                scale = std::max(scale, topology::largest(row));
            for (auto &[k, row] : w.marked_pairs.rows)
                scale = std::max(scale, topology::largest(row));
            cat.children(node, [&](const topology::Child &child) {
                ++t.children;
                auto &sub = reduced[child.index].value();
                w.scalar = w.scalar - sub.scalar;
                w.expectation = w.expectation - sub.expectation;
                w.marked_pairs.subtract(sub.marked_pairs, child);
                for (auto &[key, row] : sub.marked) {
                    auto k = key;
                    k.a = child.into[k.a];
                    k.b = child.into[k.b];
                    for (std::size_t p = 0; p <= n; ++p)
                        increment(w.marked, k, p, -row[p], n);
                }
            });
            // A connected support needs a spanning tree of perturbations.
            auto minimum = sites.size() - 1;
            if (out.vacuum_bridge)
                minimum *= 2;
            auto clear = [&](auto &row, std::size_t power) {
                t.residual = std::max(t.residual, topology::forbid_powers(row, power, scale));
            };
            // Only after removing every proper child and the lifted lower
            // sectors do untouched spectators cease to contribute.
            auto floor = [&](int particles) {
                return out.occupation_bound
                           ? std::max(minimum, OccupationRules::minimum_order(sites.size(), particles))
                           : minimum;
            };
            const auto hopping_min = floor(1);
            const auto pair_min = floor(2);
            auto source_min = minimum - (minimum && !problem.links.empty());
            clear(w.scalar.c, minimum);
            clear(w.expectation.c, source_min);
            for (auto &[k, row] : w.marked)
                clear(row, k.channel < 0 ? hopping_min : source_min);
            t.residual = std::max(t.residual, w.marked_pairs.clean(pair_min, scale));
        };
        auto emit = [&](Task &t, std::size_t id) {
            r.forbidden_weight_residual = std::max(r.forbidden_weight_residual, t.residual);
            auto &node = cat.nodes[id];
            auto &w = t.w;
            out.occupation_skips += t.unreachable;
            r.abstract_subtractions += t.children;
            w.marked_pairs.count(out.pairs);
            if (node.sites.size() <= out.support_limit) {
                cat.charge(1024 + w.marked_pairs.bytes() + 2 * (n + 1) * sizeof(Real) +
                           (w.marked.size() + w.marked_pairs.rows.size()) *
                               (144 + (n + 1) * sizeof(Complex)));
                reduced[id] = w;
            }
            std::size_t count = 0;
            cat.visit(node, [&](const topology::Sites &sites) {
                ++count;
                w.marked_pairs.emit(sites, reduced_pairs ? out.pairs.coefficients : w.interaction);
                for (auto &[key, row] : w.marked) {
                    HoppingKey k{key.row, key.column, sites[key.b].cell - sites[key.a].cell};
                    for (std::size_t p = 0; p <= n; ++p) {
                        if (key.channel < 0)
                            increment(w.hopping, k, p, row[p], n);
                        else
                            increment(w.singles, std::pair{key.channel, k}, p, row[p], n);
                    }
                }
            });
            r.abstract_embeddings += count;
            w.scalar = Real(count) * w.scalar;
            w.expectation = Real(count) * w.expectation;
            reduce({}, std::move(w));
        };
        topology::execute<Task>(
            cat, limits, [&](std::size_t i) { return Task{i, Weight(n), {}}; }, solve, emit);
        r.worker_threads = cat.workers;
    }
    int workers = 1;
#ifdef GLC_HAVE_OPENMP
    workers = limits.threads;
#endif
    std::optional<LocalGraphs> graphs;
    if (limits.high_field_graphs && limits.kernel_cache_bytes)
        graphs.emplace(m);
    const auto batch = limits.worker_batch_size
                           ? limits.worker_batch_size
                           : std::max<std::size_t>(16, std::size_t(workers) * 2);
    if (symmetry.operations.size() > 1)
        symmetry_detail::collate_orbits(problem.graph, symmetry, clusters,
                                        limits.symmetry ? limits.symmetry->max_bytes
                                                        : SymmetryRequest{}.max_bytes);
    // Keep the graph collation even with spatial reuse. Its stable ordering
    // keeps orbit partners with the same graph key close and avoids splitting
    // an identical finite kernel across more worker batches.
    if (graphs && !rooted && problem.sectors <= 1)
        r.cache.bytes = collate(problem.graph, *graphs, clusters, limits.kernel_cache_bytes);
    for (std::size_t i = 0; i < clusters.size();) {
        std::size_t b = 1;
        while (b < batch && i + b < clusters.size() && clusters[i + b].size() == clusters[i].size())
            ++b;
        std::vector<std::optional<Weight>> jobs(b);
        std::vector<std::exception_ptr> errors(b);
        auto images = symmetry_detail::group(problem.graph, symmetry, clusters, i, b);
        std::vector<Group> groups;
        std::map<GraphKey, std::size_t> index;
        std::size_t footprint = 0;
        for (std::size_t j = 0; j < b; ++j) {
            const auto &cluster = clusters[i + j];
            // With several flavors a dense rotation can cost more than
            // relabeling the exact same colored graph. Prefer that graph
            // when it is already in the batch. Markers still require the
            // verified action on the source and its physical center.
            if (images[j].op) {
                const auto &map = *symmetry.operations[images[j].op].action;
                if (!graphs || problem.marker(cluster.back()) ||
                    std::none_of(map.flavors.begin(), map.flavors.end(),
                                 [](const auto &v) { return v.size() > 1; }))
                    continue;
            }
            // Marker bonds can carry a distinct physical center. Leave
            // them on the exact translated path until both ends are mapped.
            if (!graphs || b == 1 || problem.marker(cluster.back())) {
                groups.push_back({j, {}, {}});
                continue;
            }
            auto sites = cluster_sites(problem.graph, cluster);
            auto canonical = (*graphs)(cluster, sites);
            std::size_t bytes = 256 + canonical.key.size() * sizeof(int) +
                                sites.size() * (sizeof(Site) + sizeof(int));
            if (images[j].op) {
                if (bytes > limits.kernel_cache_bytes - footprint || !index.contains(canonical.key))
                    continue;
                images[j].op = 0;
            }
            if (bytes > limits.kernel_cache_bytes - footprint) {
                groups.push_back({j, {}, {}});
                continue;
            }
            footprint += bytes;
            auto [it, fresh] = index.try_emplace(std::move(canonical.key), groups.size());
            if (fresh) {
                groups.push_back({j, std::move(canonical.order), {}});
                continue;
            }
            auto &group = groups.at(it->second);
            std::vector<Site> target(sites.size());
            for (std::size_t k = 0; k < sites.size(); ++k)
                target[group.order[k]] = sites[canonical.order[k]];
            group.images.push_back({std::move(target), &jobs[j]});
        }
        r.cache.bytes = std::max(r.cache.bytes, footprint);
        r.cache.entries = std::max(r.cache.entries, index.size());
        r.cache.misses += groups.size();
        const int threads = std::min<int>(workers, int(groups.size()));
        int used = 1;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic) if (threads > 1)
#endif
        for (int j = 0; j < int(groups.size()); ++j) {
#ifdef GLC_HAVE_OPENMP
            if (!j)
                used = omp_get_num_threads();
#endif
            try {
                const auto &g = groups[j];
                jobs[g.first] = problem.solve(clusters[i + g.first], -1, g.images);
            } catch (...) {
                errors[groups[j].first] = std::current_exception();
            }
        }
        (void)threads;
        r.worker_threads = std::max(r.worker_threads, used);
        for (auto &e : errors)
            if (e)
                std::rethrow_exception(e);
        for (std::size_t j = 0; j < b; ++j)
            if (images[j].op)
                jobs[j] = transport(jobs[images[j].parent].value(),
                                    symmetry.operations[images[j].op], r.flavors);
        for (std::size_t j = 0; j < b; ++j) {
            if (errors[j])
                std::rethrow_exception(errors[j]);
            reduce(clusters[i + j], std::move(*jobs[j]));
        }
        i += b;
    }

    partition_error.finish(out.log_partition.c);
    combine(r.hopping, correction, 1);
    if (!reduction.vacuum.empty()) {
        // These are extensive cell terms, independent of the number of
        // clusters. The eigenvectors and one-point insertions are unchanged.
        m.terms = std::move(reduction.original);
        out.conserved_onsite_shifts = std::move(reduction.vacuum);
        if (n) {
            for (auto [basis, shift] : out.conserved_onsite_shifts)
                r.energy.c[1] += shift;
            int first = 0;
            for (int a = 0; a < int(m.frames.size()); ++a) {
                if (auto it = reduction.gaps.find(a); it != reduction.gaps.end()) {
                    const auto &gap = it->second;
                    for (int j = 0; j < gap.cols(); ++j)
                        for (int i = 0; i < gap.rows(); ++i)
                            increment(r.hopping, HoppingKey{first + i, first + j, {}}, 1,
                                      gap(i, j), n);
                }
                first += int(m.frames[a].retained.size());
            }
        }
    }
    symmetry_detail::reused(limits, "local", r.symmetry.clusters_reused);
    out.peak_batch_workspace = problem.workspace.peak();
    out.pairs.clusters = r.clusters;
    out.pairs.largest_states = r.largest_cluster_states;
    out.pairs.compact_solves = out.compact;
    out.pairs.full_solves = out.exhaustive;
    r.phase_seconds["total"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
} // namespace glc
