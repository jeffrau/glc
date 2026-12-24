#include "abstract_pairs.hpp"
#include "pair_jobs.hpp"
#include "site_measurements.hpp"
#include "workspace.hpp"
#include <bit>

namespace glc::topology {
namespace {
// Enumerate a complete colour-preserving group or use only Hermiticity.
// Partial lists need not be closed under composition.
std::vector<Child> symmetries(const Node &node) {
    auto &g = node.graph;
    int n = g.vertices.size(), budget = 4096;
    std::vector<Child> group;
    Child perm{0, std::vector<int>(n, -1)};
    auto extend = [&](auto self, int i, unsigned used) -> bool {
        if (--budget < 0)
            return false;
        if (i == n) {
            group.push_back(perm);
            return group.size() <= 64;
        }
        int a = node.sequence[i];
        for (int b = 0; b < n; ++b) {
            if ((used & (1u << b)) || g.vertices[a] != g.vertices[b] ||
                std::popcount(g.adjacency[a]) != std::popcount(g.adjacency[b]))
                continue;
            bool ok = true;
            for (int j = 0; j < i; ++j) {
                int x = node.sequence[j], y = perm.into[x];
                if (g.edges[x][a] != g.edges[y][b] || g.edges[a][x] != g.edges[b][y]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                perm.into[a] = b;
                if (!self(self, i + 1, used | (1u << b)))
                    return false;
            }
        }
        return true;
    };
    if (!extend(extend, 0, 0) || group.size() <= 1)
        group.clear();
    return group;
}
} // namespace

bool PairRows::prepare(const Node &node, std::size_t order, const PairRules &rules) {
    stats.enabled = true;
    permutations = symmetries(node);
    width = node.sites.size();
    // At V-1 insertions a connected term uses exactly one spanning tree.
    // Off-tree links, repeated edges and onsite terms cannot occur. With
    // parity, each used link toggles both occupations or neither. Its odd
    // boundary must equal the XOR of the external endpoints. Every unmarked
    // vertex needs at least one toggle because the vacuum block is zero.
    // Relax the tree condition to arbitrary subsets, including cycles.
    if (!rules.centered || width < 3 || width > 14 || order + 1 != node.sites.size())
        return true;
    std::vector<unsigned> edges;
    unsigned leaves = 0;
    for (int i = 0; i < width; ++i) {
        auto mask = node.graph.adjacency[i];
        if (std::popcount(mask) == 1)
            leaves |= 1u << i;
        for (int j = 0; j < i; ++j)
            if (mask & (1u << j))
                edges.push_back((1u << i) | (1u << j));
    }
    // Even without parity, a once-used leaf cannot be vacuum at both ends.
    const bool toggle = rules.parity && edges.size() <= 16;
    std::vector<std::vector<unsigned>> touches;
    if (toggle) {
        touches.resize(1u << width);
        for (unsigned set = 0; set < (1u << edges.size()); ++set) {
            unsigned boundary = 0, seen = 0;
            for (auto x = set; x; x &= x - 1) {
                auto edge = edges[std::countr_zero(x)];
                boundary ^= edge;
                seen |= edge;
            }
            touches[boundary].push_back(seen);
        }
    }
    allowed.resize(width * width * width * width);
    stats.screened_graphs = 1;
    bool any = false;
    for (int a = 0; a < width; ++a)
        for (int b = a + 1; b < width; ++b)
            for (int c = 0; c < width; ++c)
                for (int d = c + 1; d < width; ++d) {
                    unsigned x = (1u << a) | (1u << b), y = (1u << c) | (1u << d);
                    unsigned rest = ((1u << width) - 1) & ~(x | y);
                    bool ok = !(rest & leaves);
                    if (ok && toggle) {
                        auto &sets = touches[x ^ y];
                        ok = std::any_of(sets.begin(), sets.end(),
                                         [&](unsigned s) { return !(rest & ~s); });
                    }
                    any |= ok;
                    stats.excluded_rows += !ok;
                    allowed[index(a, b, c, d)] = ok;
                }
    // A one-particle transfer can be padded with a common spectator,
    // and a vacuum with two. Still require full bare separation before
    // bypassing a solve, including the usual resonance check.
    stats.zero_graphs = !any && rules.separated();
    return !stats.zero_graphs;
}

bool PairRows::accept(const Key &k) const {
    if (!stats.enabled)
        return true;
    auto &[a, b] = k;
    if (b < a || (!allowed.empty() && !allowed[index(a.a, a.b, b.a, b.b)]))
        return false;
    for (auto &p : permutations) {
        Key image{a.map(p), b.map(p)};
        if (image.second < image.first)
            std::swap(image.first, image.second);
        if (image < k)
            return false;
    }
    return true;
}

void PairRows::subtract(const PairRows &sub, const Child &c) {
    sub.visit([&](const Key &k, const Row &row, bool adjoint) {
        Key parent{k.first.map(c), k.second.map(c)};
        if (stats.enabled && parent.second < parent.first) {
            std::swap(parent.first, parent.second);
            adjoint = !adjoint;
        }
        // Only the literal parent representative gets a subtraction. Folding
        // its other images into it would multiply the child multiplicity.
        if (!accept(parent))
            return;
        auto &r = rows.try_emplace(parent, row.size()).first->second;
        for (std::size_t n = 0; n < row.size(); ++n)
            r[n] -= adjoint ? std::conj(row[n]) : row[n];
    });
}

Real PairRows::clean(std::size_t minimum, Real scale) {
    Real residual = 0;
    for (auto &[k, row] : rows)
        residual = std::max(residual, forbid_powers(row, minimum, scale));
    std::erase_if(rows, [](const auto &x) { return largest(x.second) == 0; });
    if (!stats.enabled)
        return residual;
    // Store only one polynomial per orbit. Indices survive moves and copies.
    for (auto &[k, row] : rows) {
        auto start = images.size();
        images.push_back({k, false});
        for (auto &p : permutations) {
            Key image{k.first.map(p), k.second.map(p)};
            bool reverse = image.second < image.first;
            if (reverse)
                std::swap(image.first, image.second);
            if (std::none_of(images.begin() + start, images.end(),
                             [&](auto &x) { return x.key == image; }))
                images.push_back({image, reverse});
        }
        ends.push_back(images.size());
        stats.expanded_rows += (images.size() - start) * (1 + (k.first != k.second));
    }
    stats.representatives = rows.size();
    return residual;
}

void PairRows::emit(const Sites &sites, std::map<PairKey, Row> &table) const {
    visit([&](const Key &k, const Row &row, bool adjoint) {
        auto [a, i] = k.first.place(sites);
        auto [b, j] = k.second.place(sites);
        auto &r = table.try_emplace(PairKey{a, b, j - i}, row.size()).first->second;
        for (std::size_t n = 0; n < row.size(); ++n)
            r[n] += adjoint ? std::conj(row[n]) : row[n];
        if (stats.enabled && k.first != k.second) {
            auto &s = table.try_emplace(PairKey{b, a, i - j}, row.size()).first->second;
            for (std::size_t n = 0; n < row.size(); ++n)
                s[n] += adjoint ? row[n] : std::conj(row[n]);
        }
    });
}
void PairRows::count(PairInteraction &out) const {
    auto &r = out.reduction;
    r.enabled |= stats.enabled;
    r.screened_graphs += stats.screened_graphs;
    r.zero_graphs += stats.zero_graphs;
    r.excluded_rows += stats.excluded_rows;
    r.representatives += stats.representatives;
    r.expanded_rows += stats.expanded_rows;
    r.wave_solves += stats.wave_solves;
    r.skipped_columns += stats.skipped_columns;
}
std::size_t PairRows::bytes() const {
    return sizeof(Image) * images.capacity() + sizeof(std::size_t) * ends.capacity() +
           allowed.capacity() + permutations.capacity() * sizeof(Child) +
           permutations.size() * width * sizeof(int);
}
namespace {
struct Weight {
    Series vacuum, mean;
    std::map<std::pair<int, int>, std::vector<Complex>> hopping;
    PairRows interaction;
};
struct Job {
    std::size_t id;
    Weight w;
    PairInteraction stats;
    std::exception_ptr error;
    std::size_t bytes = 0, children = 0;
    Real residual = 0;
};
} // namespace
void spin_pairs(Prepared p, PairResult &out, const Limits &limits, Progress progress) {
    auto &g = out.ground;
    auto &data = out.pairs;
    auto &batch = data.batching;
    auto n = data.order;
    auto &m = *p.model;
    g.flavors = excitation_flavors(m);
    g.hopping_method = HoppingMethod::projective;
    g.energy = Series(n, p.background_energy);
    g.has_observable = p.has_observable;
    g.expectation = Series(n);
    auto constant = center_site_perturbation(p);
    if (n)
        g.energy.c[1] = constant;
    auto lattice = spin_lattice(p);
    bool bonds = false;
    if (p.has_observable)
        for (std::size_t k = 0; k < m.bonds.size(); ++k)
            if (!p.q_bonds[k].isZero(0)) {
                auto &b = m.bonds[k];
                lattice.mark({{{}, b.a}, {b.displacement, b.b}});
                bonds = true;
            }
    // With diagonal interactions in H0 either member of the pair can
    // remain frozen while changing the virtual energies of the other.
    // Include both sites, even at order zero. Otherwise a connected
    // term requires a spanning tree of perturbing or measured bonds.
    auto width = n + ((p.ising || bonds) ? 2 : 1);
    PairRules rules;
    if (limits.pair_reduction && !p.ising && !p.has_observable && !data.double_occupancy) {
        for (auto &h : p.onsite)
            rules.gap((h(1, 1) - h(0, 0)).real());
        for (auto &op : p.terms)
            for (int i = 0; i < op.h.cols(); ++i)
                for (int j = 0; j < op.h.rows(); ++j)
                    if (op.h(j, i) != Complex{})
                        rules.transition(i, j, 2, op.sites.size() == 2);
        // With all occupied levels present, every retained number sector
        // is closed. Its bare restriction is already the complete answer.
        if (rules.linear && width <= 23) {
            width = std::min<std::size_t>(width, 2);
            data.reduction.linear = true;
        }
    } else
        rules.centered = false;
    Catalogue cat(std::move(lattice), width, limits, progress);
    g.enumeration.candidates = cat.candidates;
    g.enumeration.accepted = g.clusters = data.clusters = cat.nodes.size();
    batch.workspace_limit = limits.max_pair_workspace_bytes ? limits.max_pair_workspace_bytes
                                                            : Limits::default_workspace_bytes;
    local_detail::Workspace workspace(batch.workspace_limit);
    std::vector<Weight> saved(cat.nodes.size());
    auto solve = [&](Job &job) {
        auto &node = cat.nodes[job.id];
        if (limits.pair_reduction && !job.w.interaction.prepare(node, n, rules)) {
            job.w.vacuum = job.w.mean = Series(n);
            return;
        }
        auto v = sorted_indices(node.sites);
        Sites sites;
        for (int i : v)
            sites.push_back(node.sites[i]);
        auto c = internal(p, sites);
        std::vector<LocalPairProbe> ops;
        if (p.has_observable)
            for (auto s : sites) {
                auto &q = p.q_onsite[s.basis];
                if (!q.isZero(0))
                    ops.push_back({{s}, &q});
                if (bonds)
                    for (std::size_t k = 0; k < m.bonds.size(); ++k) {
                        auto &b = m.bonds[k];
                        Site t{s.cell + b.displacement, b.b};
                        if (b.a == s.basis && !p.q_bonds[k].isZero(0) &&
                            std::binary_search(sites.begin(), sites.end(), t))
                            ops.push_back({{s, t}, &p.q_bonds[k]});
                    }
            }
        job.bytes = pair_detail::workspace_estimate(p, c, sites, ops, n, limits);
        if (job.bytes > batch.workspace_limit)
            throw std::length_error(
                "abstract_graphs pair workspace exceeds max_pair_workspace_bytes");
        local_detail::Workspace::Lease reserve(workspace, job.bytes);
        job.stats.double_occupancy = data.double_occupancy;
        job.stats.reduction.enabled = limits.pair_reduction && limits.sector_blocks;
        auto f = pair_cluster_kernel(p, c, sites, n, ops, limits, job.stats, false);
        auto &w = job.w;
        w.interaction.stats.wave_solves = job.stats.reduction.wave_solves;
        w.interaction.stats.skipped_columns = job.stats.reduction.skipped_columns;
        w.vacuum = std::move(f.vacuum);
        w.mean = Series(n);
        std::vector<PairEnd> labels;
        for (auto [i, j] : f.pairs)
            labels.push_back({v[i], v[j], sites[i].basis, sites[j].basis});
        for (std::size_t k = 0; k <= n; ++k) {
            for (std::size_t i = 0; i < ops.size(); ++i)
                w.mean.c[k] += checked_real(f.vacuum_transitions[k](0, i), "pair probe mean");
            for (std::size_t i = 0; i < v.size(); ++i)
                for (std::size_t j = 0; j < v.size(); ++j)
                    if (auto z = f.hopping[k](i, j); z != Complex{})
                        w.hopping.try_emplace(std::pair{v[i], v[j]}, n + 1).first->second[k] = z;
            for (std::size_t i = 0; i < labels.size(); ++i)
                for (std::size_t j = 0; j < labels.size(); ++j)
                    w.interaction.add(labels[i], labels[j], k, f.interaction[k](i, j), n);
        }
        Real scale = std::max(largest(w.vacuum.c), largest(w.mean.c));
        for (auto &[key, row] : w.hopping)
            scale = std::max(scale, largest(row));
        for (auto &[key, row] : w.interaction.rows)
            scale = std::max(scale, largest(row));
        cat.children(node, [&](const Child &child) {
            ++job.children;
            auto &sub = saved[child.index];
            w.vacuum = w.vacuum - sub.vacuum;
            w.mean = w.mean - sub.mean;
            for (auto &[key, row] : sub.hopping) {
                auto &r = w.hopping
                              .try_emplace(std::pair{child.into[key.first], child.into[key.second]},
                                           n + 1)
                              .first->second;
                for (std::size_t k = 0; k <= n; ++k)
                    r[k] -= row[k];
            }
            w.interaction.subtract(sub.interaction, child);
        });
        const auto edges = v.size() - 1;
        job.residual = std::max({forbid_powers(w.vacuum.c, edges, scale),
                                 forbid_powers(w.mean.c, edges - (edges && bonds), scale),
                                 w.interaction.clean(edges - (edges && p.ising), scale)});
        for (auto &[key, row] : w.hopping)
            job.residual = std::max(job.residual, forbid_powers(row, edges, scale));
    };
    auto emit = [&](Job &job, std::size_t id) {
        auto &w = job.w;
        auto &node = cat.nodes[id];
        std::size_t count = 0;
        cat.visit(node, [&](const Sites &s) {
            ++count;
            w.interaction.emit(s, data.coefficients);
            for (auto &[key, row] : w.hopping) {
                auto a = s[key.first], b = s[key.second];
                auto &r =
                    g.hopping.try_emplace(HoppingKey{a.basis, b.basis, b.cell - a.cell}, n + 1)
                        .first->second;
                for (std::size_t k = 0; k <= n; ++k)
                    r[k] += row[k];
            }
        });
        w.interaction.count(data);
        g.abstract_embeddings += count;
        g.abstract_subtractions += job.children;
        g.energy = g.energy + Real(count) * w.vacuum;
        g.expectation = g.expectation + Real(count) * w.mean;
        data.forbidden_weight_residual = std::max(data.forbidden_weight_residual, job.residual);
        pair_detail::merge_support(data, job.stats);
        data.compact_solves += job.stats.compact_solves;
        data.full_solves += job.stats.full_solves;
        batch.largest_job_bytes = std::max(batch.largest_job_bytes, job.bytes);
        if (node.sites.size() < width) {
            cat.charge(512 + w.interaction.bytes() + 2 * (n + 1) * sizeof(Real) +
                       (w.hopping.size() + w.interaction.rows.size()) *
                           (144 + (n + 1) * sizeof(Complex)));
            saved[id] = std::move(w);
        }
    };
    execute<Job>(
        cat, limits,
        [](std::size_t i) {
            Job job;
            job.id = i;
            return job;
        },
        solve, emit);
    g.largest_cluster_states = data.largest_states;
    g.forbidden_weight_residual = data.forbidden_weight_residual;
    g.worker_threads = batch.hamiltonian_workers = batch.workers = cat.workers;
    g.worker_batches = batch.batches = cat.batches;
    g.largest_worker_batch = batch.largest_batch = cat.largest_batch;
    g.cluster_batch_limit = batch.cluster_limit = cat.batch_limit;
    g.batched_kernels = batch.solves = cat.nodes.size() - data.reduction.zero_graphs;
    batch.peak_batch_bytes = workspace.peak();
}
} // namespace glc::topology
