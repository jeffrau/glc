#include "inventory_budget.hpp"
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include "glc/timing.hpp"
#include "pair_jobs.hpp"
#include "pair_target.hpp"
#include "symmetry_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>

namespace glc {
namespace {
struct RootWeight {
    std::vector<RetainedState> rows;
    std::vector<Matrix> amplitudes, hopping;
    std::vector<std::pair<Site, Site>> pair_rows;
    std::vector<Matrix> pair_amplitudes;
    Series expectation;
};

std::vector<Site> rooted_support(const Prepared &p, const Cluster &cluster,
                                 const std::vector<Site> &root) {
    auto sites = cluster_sites(p, cluster);
    sites.insert(sites.end(), root.begin(), root.end());
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    return sites;
}

std::set<Instance> extensions(const Prepared &p, const std::vector<Site> &support,
                              detail::inventory_budget scratch) {
    std::set<Site> adjacent(support.begin(), support.end());
    for (auto site : support)
        for (std::size_t b = 0; b < p.model->bonds.size(); ++b)
            if (p.diagonal_links[b]) {
                const auto &bond = p.model->bonds[b];
                if (site.basis == bond.a)
                    adjacent.insert({site.cell + bond.displacement, bond.b});
                if (site.basis == bond.b)
                    adjacent.insert({site.cell - bond.displacement, bond.a});
            }
    scratch.take(adjacent.size(), sizeof(Site) + 6 * sizeof(void *));
    std::set<Instance> candidates;
    for (auto site : adjacent)
        for (std::size_t t = 0; t < p.terms.size(); ++t)
            for (auto anchor : p.terms[t].sites)
                if (site.basis == anchor.basis &&
                    candidates.insert({int(t), site.cell - anchor.cell}).second)
                    scratch.take(1, sizeof(Instance) + 6 * sizeof(void *));
    return candidates;
}
// The fixed root is always in cell zero. Only the Hamiltonian solve is shared.
// Rooted subset keys, output rows and phases stay in the original coordinates.
struct Root {
    int component;
    std::vector<Site> sites;
    std::vector<std::size_t> channels;
    std::vector<Matrix> local;
    bool hopping;
    int static_column;
    detail::inventory_budget &inventory;
    std::map<Cluster, RootWeight> weights;
    std::set<Cluster> current{Cluster{}};
};

struct SolveKey {
    Cluster terms;
    std::vector<Site> sites; // includes any probe-only spectators
    std::size_t serial = 0;  // unique per placement for the ungrouped reference
    auto operator<=>(const SolveKey &) const = default;
};
struct Placement {
    Root *probe;
    Cell shift; // add to shared basis to return to the fixed-root frame
    int first_column = 0;
};
struct Batch {
    bool hamiltonian = false;
    std::vector<Placement> placements;
};

void subtract_root(Root &probe, const Cluster &cluster, RootWeight &weight, Real v_norm,
                   GroundResult &result, std::size_t order) {
    const auto size = cluster.size();
    const auto &local = probe.local;
    const bool root_hopping = probe.hopping;
    auto &weights = probe.weights;
    // Include the empty perturbation set: its bare matrix element
    // belongs to the rooted expansion once, not once per embedding.
    std::map<std::pair<Site, int>, int> row_index;
    for (std::size_t i = 0; i < weight.rows.size(); ++i)
        row_index[{weight.rows[i].site, weight.rows[i].level}] = i;
    std::map<std::pair<Site, Site>, int> pair_index;
    for (std::size_t i = 0; i < weight.pair_rows.size(); ++i)
        pair_index.emplace(weight.pair_rows[i], i);
    const std::uint64_t end = std::uint64_t{1} << cluster.size();
    for (std::uint64_t mask = 0; mask + 1 < end; ++mask) {
        Cluster sub;
        for (std::size_t j = 0; j < cluster.size(); ++j)
            if (mask & (std::uint64_t{1} << j))
                sub.push_back(cluster[j]);
        auto found = weights.find(sub);
        if (found == weights.end())
            continue; // A component disconnected from the root has zero weight.
        const auto &previous = found->second;
        if (probe.static_column >= 0)
            weight.expectation = weight.expectation - previous.expectation;
        for (std::size_t row = 0; row < previous.pair_rows.size(); ++row) {
            int target = pair_index.at(previous.pair_rows[row]);
            for (std::size_t n = 0; n <= order; ++n)
                weight.pair_amplitudes[n].row(target) -= previous.pair_amplitudes[n].row(row);
        }
        for (std::size_t row = 0; row < previous.rows.size(); ++row) {
            int target = row_index.at({previous.rows[row].site, previous.rows[row].level});
            for (std::size_t n = 0; n <= order; ++n) {
                weight.amplitudes[n].row(target) -= previous.amplitudes[n].row(row);
                if (root_hopping)
                    weight.hopping[n].row(target) -= previous.hopping[n].row(row);
            }
        }
    }
    // Every distinct perturbation must occur at least once.
    for (std::size_t n = 0; n < size; ++n) {
        Real residual = weight.amplitudes.empty() ? 0 : weight.amplitudes[n].norm();
        if (probe.static_column >= 0)
            residual = std::max(residual, std::abs(weight.expectation.c[n]));
        if (!weight.pair_amplitudes.empty()) {
            residual = std::max(residual, weight.pair_amplitudes[n].norm());
            weight.pair_amplitudes[n].setZero();
        }
        result.forbidden_weight_residual = std::max(result.forbidden_weight_residual, residual);
        Real probe_norm = 0;
        for (const auto &op : local)
            probe_norm += op.norm();
        if (residual > 1e-9L * (1 + v_norm) * probe_norm)
            throw std::runtime_error("rooted response subtraction failed");
        if (!weight.amplitudes.empty())
            weight.amplitudes[n].setZero();
        if (root_hopping) {
            residual = weight.hopping[n].norm();
            result.forbidden_weight_residual = std::max(result.forbidden_weight_residual, residual);
            if (residual > 1e-9L * (1 + v_norm))
                throw std::runtime_error("rooted hopping subtraction failed");
            weight.hopping[n].setZero();
        }
    }
}

void accumulate(Root &probe, Cluster cluster, RootWeight &weight,
                const std::vector<int> &root_columns, Real v_norm, GroundResult &result,
                PairInteraction *pairs, std::size_t order, bool linked) {
    const auto size = cluster.size();
    const auto &channels = probe.channels;
    const auto component = probe.component;
    const bool root_hopping = probe.hopping;
    ScopedTiming subtraction(result.phase_seconds, "response_subtraction");
    if (!linked)
        subtract_root(probe, cluster, weight, v_norm, result, order);
    else if (size != order || root_hopping || probe.static_column >= 0)
        throw std::logic_error("invalid cached coupled source");
    if (probe.static_column >= 0)
        for (std::size_t n = size; n <= order; ++n)
            result.expectation.c[n] += weight.expectation.c[n];
    for (std::size_t row = 0; row < weight.rows.size(); ++row) {
        auto state = weight.rows[row];
        auto site = state.site;
        if (root_hopping)
            for (std::size_t j = 0; j < root_columns.size(); ++j) {
                auto &coefficient = result.hopping[{
                    state.flavor, weight.rows[root_columns[j]].flavor, Cell{} - site.cell}];
                if (coefficient.empty())
                    coefficient.resize(order + 1);
                for (std::size_t n = size; n <= order; ++n)
                    coefficient[n] += weight.hopping[n](row, j);
            }
        for (std::size_t j = 0; j < channels.size(); ++j) {
            auto &amplitude = result.transitions[channels[j]]
                                  .amplitudes[{state.flavor, int(component), Cell{} - site.cell}];
            if (amplitude.empty())
                amplitude.resize(order + 1);
            for (std::size_t n = size; n <= order; ++n)
                amplitude[n] += weight.amplitudes[linked ? 0 : n](row, j);
        }
    }
    for (std::size_t row = 0; row < weight.pair_rows.size(); ++row) {
        auto [a, b] = weight.pair_rows[row];
        PairTransitionKey key{{a.basis, b.basis, b.cell - a.cell}, int(component), Cell{} - a.cell};
        for (std::size_t j = 0; j < channels.size(); ++j)
            for (std::size_t n = size; n <= order; ++n) {
                auto value = weight.pair_amplitudes[linked ? 0 : n](row, j);
                if (!std::isfinite(std::abs(value)))
                    throw std::runtime_error("nonfinite pair transition");
                if (value != Complex{}) {
                    auto &table = pairs->transitions[channels[j]];
                    table.try_emplace(key, order + 1).first->second[n] += value;
                }
            }
    }
    if (size < order) {
        auto &inventory = probe.inventory;
        inventory.take(1, sizeof(RootWeight) + sizeof(Cluster) + 64);
        inventory.take(cluster.capacity(), sizeof(Instance));
        inventory.take(weight.rows.capacity(), sizeof(RetainedState));
        inventory.take(weight.pair_rows.capacity(), sizeof(std::pair<Site, Site>));
        inventory.take(weight.expectation.c.capacity(), sizeof(Real));
        for (auto rows : {&weight.amplitudes, &weight.hopping, &weight.pair_amplitudes}) {
            inventory.take(rows->capacity(), sizeof(Matrix));
            for (auto &matrix : *rows)
                inventory.take(matrix.size(), sizeof(Complex));
        }
        probe.weights.emplace(std::move(cluster), std::move(weight));
    }
}

void project_batch(const SolveKey &key, const Batch &batch, FiniteResponse &finite,
                   FinitePair &pair, const std::vector<RetainedState> &rows, Real v_norm,
                   std::size_t order, GroundResult &result, PairInteraction *pairs,
                   const PairPass *joint) {
    if (batch.hamiltonian) {
        // An onsite perturbation of a spin half has no active pair rows.
        // Its exterior can still change both hopping and interaction.
        // A directly selected shell has no single-particle columns.
        if (!joint || (pair.hopping.empty() && pair.interaction.empty()) ||
            (!pair.pairs.empty() && pair.interaction.empty()))
            throw std::logic_error("invalid joint pair cluster");
        joint->reduce(key.terms, key.sites, pair);
    }
    for (const auto &placement : batch.placements) {
        auto &probe = *placement.probe;
        auto split = [&](const std::vector<Matrix> &amplitudes) {
            std::vector<Matrix> columns;
            columns.reserve(amplitudes.size());
            for (const auto &block : amplitudes)
                columns.emplace_back(
                    block.middleCols(placement.first_column, probe.channels.size()));
            return columns;
        };
        RootWeight weight;
        if (probe.static_column >= 0) {
            weight.expectation = Series(order);
            for (std::size_t n = 0; n <= order; ++n)
                weight.expectation.c[n] = checked_real(
                    pair.vacuum_transitions[n](0, placement.first_column + probe.static_column),
                    "static pair observable");
        }
        weight.rows = rows;
        for (auto &row : weight.rows)
            row.site.cell = row.site.cell + placement.shift;
        weight.amplitudes = split(finite.transitions);
        weight.pair_amplitudes = split(pair.pair_transitions);
        for (auto [a, b] : pair.pairs) {
            auto left = key.sites[a], right = key.sites[b];
            left.cell = left.cell + placement.shift;
            right.cell = right.cell + placement.shift;
            weight.pair_rows.emplace_back(left, right);
        }
        std::vector<int> root_columns;
        if (probe.hopping) {
            for (std::size_t i = 0; i < weight.rows.size(); ++i)
                if (weight.rows[i].site == probe.sites.front())
                    root_columns.push_back(i);
            weight.hopping.assign(order + 1, Matrix::Zero(rows.size(), root_columns.size()));
            for (std::size_t n = 0; n <= order; ++n)
                for (std::size_t j = 0; j < root_columns.size(); ++j)
                    weight.hopping[n].col(j) = finite.hopping[n].col(root_columns[j]);
        }
        auto cluster = key.terms;
        for (auto &term : cluster)
            term.origin = term.origin + placement.shift;
        accumulate(probe, std::move(cluster), weight, root_columns, v_norm, result,
                   pairs, order, pair.stage == FinitePair::Stage::linked_last);
        if (pair.stage == FinitePair::Stage::capture_last) {
            // Save the reduced columns, before summing over spatial embeddings.
            const auto start = placement.first_column;
            const auto count = probe.channels.size();
            finite.transitions.back().middleCols(start, count) = weight.amplitudes.back();
            pair.pair_transitions.back().middleCols(start, count) = weight.pair_amplitudes.back();
        }
    }
}
struct Image {
    const SolveKey *key;
    Batch *batch;
    const PermutationSymmetry *op;
    Cell shift;
};
// Columns contain all rooted probes placed on one finite Hamiltonian.
// Reassemble target columns including the shift of a reversed bond's origin.
Matrix column_action(const Batch &from, const Image &image) {
    auto &to = *image.batch;
    auto &op = *image.op;
    using Address = std::pair<ChannelKey, Cell>;
    std::map<Address, int> indices;
    int n = 0, k = 0;
    for (auto &q : to.placements) {
        q.first_column = n;
        for (int c : q.probe->channels)
            indices[{{c, q.probe->component}, q.shift}] = n++;
    }
    for (auto &q : from.placements)
        k += q.probe->channels.size();
    Matrix x = Matrix::Zero(k, n);
    for (auto &q : from.placements) {
        int row = q.first_column;
        for (int c : q.probe->channels) {
            for (auto &a : op.action->channels.at({c, q.probe->component})) {
                auto cell = symmetry_detail::rotate(op.rotation, q.shift) + image.shift - a.shift;
                auto it = indices.find({a.key, cell});
                if (it != indices.end())
                    x(row, it->second) += a.factor;
            }
            ++row;
        }
    }
    for (int i = 0; i < n; ++i)
        if (x.col(i).isZero(0))
            throw std::logic_error("missing symmetry-related rooted column");
    return x;
}
void project_image(const SolveKey &key, const Batch &batch, const Image &image,
                   const FiniteResponse &finite, const FinitePair &pair,
                   const std::vector<RetainedState> &rows, const ExcitationSpace &space,
                   Real v_norm, std::size_t order, GroundResult &result, PairInteraction *pairs,
                   const PairPass *joint) {
    const auto &op = *image.op;
    const auto &u = *op.action;
    auto &sites = image.key->sites;
    auto mapped = [&](Site s) {
        auto t = transform_site(op, s);
        t.cell = t.cell - image.shift;
        return t;
    };
    std::vector<RetainedState> target;
    Matrix d;
    if (!rows.empty()) {
        std::map<std::pair<Site, int>, int> lookup;
        std::vector<int> offset{0};
        for (auto &v : space.levels)
            offset.push_back(offset.back() + v.size());
        for (auto &site : sites) {
            int a = site.basis, k = 0;
            for (int level : space.levels[a]) {
                int f = offset[a] + k++;
                lookup[{site, f}] = int(target.size());
                target.push_back({site, level, 0, f});
            }
        }
        d = Matrix::Zero(target.size(), rows.size());
        for (int i = 0; i < int(rows.size()); ++i)
            for (auto [f, v] : u.flavors.at(rows[i].flavor))
                d(lookup.at({mapped(rows[i].site), f}), i) = v;
    }
    Matrix channels = column_action(batch, image);
    FiniteResponse out;
    FinitePair out_pair;
    auto transform = [&](const std::vector<Matrix> &src, std::vector<Matrix> &dst,
                         const Matrix &left, const Matrix &right) {
        for (auto &a : src)
            dst.emplace_back(left * symmetry_detail::conjugate(a, u.anti) * right);
    };
    transform(finite.transitions, out.transitions, d, channels);
    transform(finite.hopping, out.hopping, d, d.adjoint());
    if (pairs) {
        out_pair.vacuum = pair.vacuum;
        out_pair.perturbation_norm = pair.perturbation_norm;
        std::vector<std::pair<int, int>> occupied;
        for (auto [i, j] : pair.pairs) {
            auto index = [&](int k) {
                auto t = mapped(key.sites[k]);
                auto it = std::lower_bound(sites.begin(), sites.end(), t);
                if (it == sites.end() || *it != t)
                    throw std::logic_error("missing mapped pair site");
                return int(it - sites.begin());
            };
            int a = index(i), b = index(j);
            occupied.emplace_back(std::min(a, b), std::max(a, b));
        }
        out_pair.pairs = occupied;
        std::sort(out_pair.pairs.begin(), out_pair.pairs.end());
        Matrix p = Matrix::Zero(occupied.size(), occupied.size());
        for (int k = 0; k < int(occupied.size()); ++k) {
            auto [i, j] = pair.pairs[k];
            int a = key.sites[i].basis, b = key.sites[j].basis;
            auto it = std::lower_bound(out_pair.pairs.begin(), out_pair.pairs.end(), occupied[k]);
            p(it - out_pair.pairs.begin(), k) =
                i == j ? u.doubles.at(a)
                       : symmetry_detail::phase(u, a) * symmetry_detail::phase(u, b);
        }
        // Probe-only images never enter Hamiltonian subtraction.
        if (batch.hamiltonian) {
            transform(pair.hopping, out_pair.hopping, d, d.adjoint());
            transform(pair.interaction, out_pair.interaction, p, p.adjoint());
        }
        transform(pair.pair_transitions, out_pair.pair_transitions, p, channels);
        transform(pair.vacuum_transitions, out_pair.vacuum_transitions, Matrix::Identity(1, 1),
                  channels);
    }
    project_batch(*image.key, *image.batch, out, out_pair, target, v_norm, order, result, pairs,
                  joint);
}
// The site order is translation invariant. Split the columns back into
// rooted problems, including the full origin shift for bond probes.
void solve_batch(const Prepared &p, const SolveKey &key, Batch &batch, const Limits &limits,
                 const ExcitationSpace &space, std::size_t order, GroundResult &result,
                 PairInteraction *pairs, const PairPass *joint, std::vector<Image> images,
                 pair_detail::Jobs *jobs, spin_graph::Cache<FiniteResponse> *graphs) {
    ScopedTiming construction(result.phase_seconds, "response_matrix_construction");
    std::vector<LocalPairProbe> local;
    for (auto &placement : batch.placements) {
        auto root = placement.probe->sites;
        for (auto &site : root)
            site.cell = site.cell - placement.shift;
        placement.first_column = local.size();
        for (const auto &op : placement.probe->local)
            local.push_back({root, &op});
    }
    if (!batch.placements.empty()) {
        ++result.response_solves;
        if (batch.hamiltonian)
            ++result.response_shared_with_pairs;
    }
    // Keys and batches belong to this level's map. All callbacks finish
    // before that map is destroyed. Only publication changes linked data.
    auto publish = [&key, &batch, &space, &result, order, pairs, joint,
                    images = std::move(images)](FiniteResponse &finite, FinitePair &pair,
                                                const std::vector<RetainedState> &rows, Real norm) {
        // The joint reducer mutates the representative during subtraction.
        for (const auto &image : images)
            project_image(key, batch, image, finite, pair, rows, space, norm, order, result, pairs,
                          joint);
        project_batch(key, batch, finite, pair, rows, norm, order, result, pairs, joint);
    };
    if (pairs) {
        construction.stop();
        jobs->submit(key.terms, key.sites, std::move(local), batch.hamiltonian,
                     [publish = std::move(publish)](const auto &sites, FinitePair &pair) {
                         FiniteResponse finite;
                         finite.transitions = std::move(pair.single_transitions);
                         std::vector<RetainedState> rows;
                         if (!pair.hopping.empty() || !finite.transitions.empty())
                             for (auto site : sites)
                                 rows.push_back({site, 1, 0, site.basis});
                         publish(finite, pair, rows, pair.perturbation_norm);
                         if (pair.stage == FinitePair::Stage::capture_last)
                             pair.single_transitions = std::move(finite.transitions);
                     });
        return;
    }
    FiniteResponse finite;
    FinitePair pair;
    std::vector<RetainedState> rows;
    Real v_norm;
    {
        Basis basis(*p.model, key.sites, limits);
        auto graph = graphs->lookup(key.terms.size(), key.terms, key.sites, local);
        if (graph.hit) {
            if (!batch.placements.empty())
                --result.response_solves;
            construction.stop();
            finite = graph.restored();
            rows = retained_states(basis, space);
            publish(finite, pair, rows, graph.norm());
            return;
        }
        result.largest_cluster_states =
            std::max(result.largest_cluster_states, std::size_t(basis.size));
        auto diagonal = reference_energies(p, basis);
        auto v = sparse_cluster_operator(p, key.terms, basis);
        std::vector<Sparse> operators;
        for (auto &source : local) {
            std::vector<Eigen::Triplet<Complex>> entries;
            add_embedded(entries, basis, source.sites, *source.op);
            auto &embedded = operators.emplace_back(basis.size, basis.size);
            embedded.setFromTriplets(entries.begin(), entries.end());
        }
        construction.stop();
        ScopedTiming recursion(result.phase_seconds, "response_kernels");
        auto ground = finite_ground(diagonal, v, Sparse{}, order, false, true, basis.support_bytes).first;
        finite = finite_response(basis, diagonal, v, ground, order, operators, space);
        rows = retained_states(basis, space);
        v_norm = v.norm();
        graph.save(finite, v_norm);
    }
    publish(finite, pair, rows, v_norm);
}

} // namespace

void rooted_probe_response(const Prepared &p, const std::vector<Prepared> &probes,
                           const std::vector<std::string> &names, std::size_t order,
                           const Limits &limits, GroundResult &result, const ExcitationSpace &space,
                           bool hopping, PairInteraction *pairs, const PairPass *joint,
                           bool final_probe_is_static, const pair_detail::Target *shell) {
    if (pairs && hopping)
        throw std::logic_error("pair response needs the unrooted hopping pass");
    if (order > 12 && (!probes.empty() || hopping))
        throw std::invalid_argument("rooted response supports order <=12");
    const auto &model = *p.model;
    const std::size_t atoms = model.atoms.size();
    auto resolved = resolve_excitation_space(model, space);
    SymmetryInfo sym;
    std::vector<Prepared> extras;
    auto pass = pairs && joint ? "pair" : "rooted";
    if (symmetry_detail::enabled(limits))
        sym = symmetry_detail::spin_plan(p, limits, pass, true, probes, resolved, pairs != nullptr,
                                         final_probe_is_static, &extras);
    std::size_t reuse = 0;
    if (hopping) {
        result.flavors = excitation_flavors(model, resolved);
        result.rooted_excitations = true;
        result.hopping.clear();
    }
    std::vector<Vec3> positions;
    for (const auto &atom : model.atoms)
        positions.push_back(atom.position);
    for (const auto &bond : model.bonds) {
        Vec3 position = model.atoms[bond.a].position + model.atoms[bond.b].position;
        for (int axis = 0; axis < 3; ++axis)
            position[axis] += bond.displacement[axis];
        positions.push_back(position / 2);
    }
    if (pairs)
        pairs->transitions.resize(names.size() + extras.size());
    result.transitions.clear();
    for (const auto &name : names)
        result.transitions.push_back({name, {}, positions});
    for (std::size_t i = 0; i < extras.size(); ++i)
        result.transitions.push_back({"", {}, positions});
    detail::inventory_budget inventory{limits.max_support_workspace_bytes};
    auto node_bytes = [](std::size_t n) { return sizeof(Cluster) + 64 + n * sizeof(Instance); };
    std::vector<Root> roots;
    // Each local probe component is fixed in cell zero. Connected perturbation
    // sets grow from that root, so their translations must not be identified.
    for (std::size_t component = 0; component < positions.size(); ++component) {
        std::vector<Site> root;
        if (component < atoms)
            root.push_back({{}, int(component)});
        else {
            const auto &bond = model.bonds[component - atoms];
            root = {{{}, bond.a}, {bond.displacement, bond.b}};
        }
        std::vector<std::size_t> channels;
        std::vector<Matrix> local;
        for (std::size_t j = 0; j < probes.size() + extras.size(); ++j) {
            const auto &q = j < probes.size() ? probes[j] : extras[j - probes.size()];
            const auto &op = component < atoms ? q.q_onsite[component]
                                               : q.q_bonds[component - atoms];
            if (op.squaredNorm() != 0) {
                channels.push_back(j);
                local.push_back(op);
            }
        }
        const bool root_hopping =
            hopping && component < atoms && !resolved.levels[component].empty();
        if (channels.empty() && !root_hopping)
            continue;
        int static_column = -1;
        if (final_probe_is_static)
            for (int j = 0; j < int(channels.size()); ++j)
                if (channels[j] + 1 == probes.size())
                    static_column = j;
        inventory.take(1, node_bytes(0));
        roots.push_back({int(component),
                         std::move(root),
                         std::move(channels),
                         std::move(local),
                         root_hopping,
                         static_column,
                         inventory,
                         {}});
    }
    std::optional<pair_detail::Jobs> jobs;
    std::optional<spin_graph::Cache<FiniteResponse>> graphs;
    if (pairs)
        jobs.emplace(p, limits, result, *pairs, shell);
    else
        graphs.emplace(p, limits, order, result.rooted_graphs,
                       limits.reuse_response ? limits.kernel_cache_bytes : 0, resolved);
    if (limits.reuse_response && !p.ising &&
        std::all_of(roots.begin(), roots.end(),
                    [](const Root &q) { return q.sites.size() == 1; })) {
        std::vector<std::size_t> counts(atoms);
        for (const auto &root : roots)
            counts[root.sites.front().basis] = root.local.size();
        if (jobs)
            jobs->complete_onsite(counts);
        else
            graphs->complete_onsite(counts);
    }
    // Process one order at a time. Every proper rooted subset has already
    // been subtracted, regardless of the ordering of batches within a level.
    // An onsite diagonal probe off the perturbation support acts as a
    // scalar on the vacuum sector. Its connected increment vanishes.
    const bool attach = shell && shell->flip_support && joint && limits.reuse_response &&
                        std::all_of(roots.begin(), roots.end(), [](const Root &root) {
                            if (root.hopping || root.sites.size() != 1)
                                return false;
                            for (const auto &q : root.local)
                                if (q(0, 1) != Complex{} || q(1, 0) != Complex{})
                                    return false;
                            return true;
                        });
    std::size_t h = 0;
    for (std::size_t size = 0; size <= order; ++size) {
        ScopedTiming generation(result.phase_seconds, "response_enumeration");
        std::map<SolveKey, Batch> batches;
        std::size_t temporary = 0;
        auto batch_for = [&](SolveKey key) -> Batch & {
            auto [it, fresh] = batches.try_emplace(std::move(key));
            if (fresh) {
                const auto before = inventory.remaining;
                inventory.take(1, sizeof(SolveKey) + sizeof(Batch) + 144);
                inventory.take(it->first.terms.capacity(), sizeof(Instance));
                inventory.take(it->first.sites.capacity(), sizeof(Site));
                temporary += before - inventory.remaining;
            }
            return it->second;
        };
        auto place = [&](Batch &batch, Placement placement) {
            inventory.take(1, 3 * sizeof(Placement));
            temporary += 3 * sizeof(Placement);
            batch.placements.push_back(placement);
        };
        if (joint) {
            while (h < joint->clusters.size() && joint->clusters[h].size() == size) {
                const auto &cluster = joint->clusters[h++];
                batch_for({cluster, cluster_sites(p, cluster)}).hamiltonian = true;
            }
        }
        if (attach && size > 0 && !roots.empty())
            for (auto &[key, batch] : batches) {
                if (!shell->possible(p, key.terms, order,
                                     pair_detail::Target::Support::DiagonalProbe))
                    continue;
                for (Site site : key.sites)
                    for (auto &probe : roots)
                        if (probe.component == site.basis) {
                            if (result.response_clusters >= limits.cluster_limit())
                                throw std::runtime_error(
                                    "rooted response count exceeds max_clusters");
                            ++result.response_clusters;
                            place(batch, {&probe, Cell{} - site.cell});
                        }
            }
        std::size_t pending = 0;
        for (auto &probe : roots) {
            std::set<Cluster> next;
            for (const auto &cluster : probe.current) {
                if (result.response_clusters >= limits.cluster_limit())
                    throw std::runtime_error("rooted response count exceeds max_clusters");
                ++result.response_clusters;
                auto sites = rooted_support(p, cluster, probe.sites);
                if (size < order && !attach) {
                    auto candidates = extensions(p, sites, inventory);
                    const auto bytes = candidates.size() * (sizeof(Instance) + 6 * sizeof(void *));
                    inventory.take(1, bytes);
                    for (auto candidate : candidates) {
                        if (std::binary_search(cluster.begin(), cluster.end(), candidate))
                            continue;
                        Cluster extended;
                        extended.reserve(cluster.size() + 1);
                        extended.insert(extended.end(), cluster.begin(), cluster.end());
                        extended.insert(
                            std::lower_bound(extended.begin(), extended.end(), candidate),
                            candidate);
                        if (next.insert(std::move(extended)).second) {
                            inventory.take(1, node_bytes(size + 1));
                            ++pending;
                        }
                        if (pending > limits.cluster_limit() - result.response_clusters)
                            throw std::runtime_error("rooted response count exceeds max_clusters");
                    }
                    inventory.remaining += bytes;
                }
                // The canonical translation of a nonempty perturbation depends
                // only on its bond instances. Include every spectator in the key.
                bool normalize = limits.reuse_response || sym.operations.size() > 1;
                auto canonical = normalize ? canonicalize(p, cluster) : Canonical{cluster, {}};
                if (size == 0 && normalize)
                    canonical.shift = sites.front().cell;
                for (auto &site : sites)
                    site.cell = site.cell - canonical.shift;
                auto serial = limits.reuse_response ? 0 : result.response_clusters;
                auto &batch = batch_for({std::move(canonical.terms), std::move(sites), serial});
                place(batch, {&probe, canonical.shift});
            }
            inventory.remaining += probe.current.size() * node_bytes(size);
            probe.current = std::move(next);
        }
        generation.stop();
        std::set<const Batch *> assigned;
        for (auto &[key, batch] : batches) {
            if (assigned.contains(&batch))
                continue;
            std::vector<Image> images;
            // The translated key includes probe-only spectators. A different
            // spectator set cannot use the same finite wave operator.
            for (std::size_t i = 1; i < sym.operations.size(); ++i) {
                auto &op = sym.operations[i];
                auto c = canonicalize(p, transform_cluster(op, key.terms));
                std::vector<Site> sites;
                for (auto s : key.sites)
                    sites.push_back(transform_site(op, s));
                std::sort(sites.begin(), sites.end());
                if (c.terms.empty())
                    c.shift = sites.front().cell;
                for (auto &site : sites)
                    site.cell = site.cell - c.shift;
                SolveKey target{std::move(c.terms), std::move(sites)};
                for (auto it = batches.lower_bound(target);
                     it != batches.end() && it->first.terms == target.terms &&
                     it->first.sites == target.sites;
                     ++it) {
                    if (!(key < it->first) || it->second.hamiltonian != batch.hamiltonian ||
                        assigned.contains(&it->second))
                        continue;
                    if (key.serial) {
                        // The unshared path solves one root at a time. Match the
                        // root itself as well as its full Hamiltonian support.
                        auto &from = batch.placements.front();
                        auto &to = it->second.placements.front();
                        std::vector<Site> mapped, actual = to.probe->sites;
                        for (auto site : from.probe->sites) {
                            site.cell = site.cell - from.shift;
                            site = transform_site(op, site);
                            site.cell = site.cell - c.shift + to.shift;
                            mapped.push_back(site);
                        }
                        std::sort(mapped.begin(), mapped.end());
                        std::sort(actual.begin(), actual.end());
                        if (mapped != actual)
                            continue;
                    }
                    assigned.insert(&it->second);
                    images.push_back({&it->first, &it->second, &op, c.shift});
                    break;
                }
            }
            reuse += images.size();
            solve_batch(p, key, batch, limits, resolved, order, result, pairs, joint,
                        std::move(images), jobs ? &*jobs : nullptr, graphs ? &*graphs : nullptr);
        }
        if (jobs)
            jobs->flush();
        inventory.remaining += temporary;
    }
    result.transitions.resize(names.size());
    if (pairs)
        pairs->transitions.resize(names.size());
    symmetry_detail::reused(limits, pass, reuse);
    if (joint && h != joint->clusters.size())
        throw std::logic_error("incomplete pair Hamiltonian traversal");
}
} // namespace glc
