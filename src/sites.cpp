#include "inventory_budget.hpp"
#include "abstract_sites.hpp"
#include "finite_kernels.hpp"
#include "glc/timing.hpp"
#include "linked_graphs.hpp"
#include "reference_diagonal.hpp"
#include "site_corners.hpp"
#include "site_measurements.hpp"
#include "site_order.hpp"
#include "site_pruning.hpp"
#include "support_workspace.hpp"
#include "transition_components.hpp"
#include "symmetry_internal.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <map>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <unordered_map>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
// Exact numerical colors encode the entire family of finite-support operators:
// H0 = sum_i local_energy_i(n_i) + sum_ij interaction_ij(n_i,n_j),
// V - V00 = sum_i V_i + sum_ij V_ij, Q-Q00 = sum_i q_i + sum_ij reduced_q_ij.
// Local energies and q_i include the frozen environment, independent of support.
class GraphModel {
    const Prepared &p_;
    std::vector<int> vertices_, forward_, reverse_;
    std::map<KernelKey, int> colors_;
    int color(KernelKey key) {
        auto [it, added] = colors_.emplace(std::move(key), colors_.size() + 1);
        return it->second;
    }
    static Matrix reverse(const Matrix &a, int da, int db) {
        Matrix out(a.rows(), a.cols());
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                out(i / da + db * (i % da), j / da + db * (j % da)) = a(i, j);
        return out;
    }

  public:
    explicit GraphModel(const Prepared &p, const detail::IsingCorners *corners = nullptr) : p_(p) {
        // H0 and the centered perturbation are independent. In particular a
        // diagonal exchange belongs to V when H0 consists of local fields.
        std::vector<const Matrix *> onsite(p.onsite.size()), bonds(p.bond_h.size());
        for (const auto &t : p.terms) {
            auto &slot = t.sites.size() == 1 ? onsite.at(t.sites.front().basis)
                                             : bonds.at(t.model_bond);
            if (slot)
                throw std::logic_error("duplicate perturbation support after centering");
            slot = &t.h;
        }
        for (std::size_t a = 0; a < p.model->atoms.size(); ++a) {
            const int d = p.model->atoms[a].twice_spin + 1;
            Basis one(*p.model, {{Cell{}, int(a)}}, d);
            KernelKey key{Real(d)};
            if (corners) {
                key.push_back(corners->twice[a]);
                key.push_back(corners->flip[a]);
            }
            auto energies = reference_energies(p, one);
            key.insert(key.end(), energies.begin(), energies.end());
            append_matrix(key, onsite[a] ? *onsite[a] : Matrix::Zero(d, d));
            if (p.has_observable) {
                Matrix q = support_observable(p, one);
                q -= q(0, 0) * Matrix::Identity(d, d);
                append_matrix(key, q);
            }
            vertices_.push_back(color(std::move(key)));
        }
        for (std::size_t b = 0; b < p.model->bonds.size(); ++b) {
            const auto &bond = p.model->bonds[b];
            const int da = p.model->atoms[bond.a].twice_spin + 1;
            const int db = p.model->atoms[bond.b].twice_spin + 1;
            const Matrix &h = p.bond_h[b];
            Matrix interaction = Matrix::Zero(da * db, da * db);
            // Group the two endpoint contributions before subtraction. Their
            // sum is invariant under exchanging equal sites, including in
            // floating point; sequential subtraction can spuriously split colors.
            if (p.ising)
                for (int i = 0; i < da * db; ++i)
                    interaction(i, i) =
                        h(i, i) - (h(i % da, i % da) + h(da * (i / da), da * (i / da))) + h(0, 0);
            const Matrix v = bonds[b] ? *bonds[b] : Matrix::Zero(da * db, da * db);
            Matrix q = Matrix::Zero(da * db, da * db);
            if (p.has_observable) {
                q = p.q_bonds[b];
                const Matrix original = q;
                for (int i = 0; i < da * db; ++i)
                    for (int j = 0; j < da * db; ++j) {
                        Complex removed = 0;
                        if ((i / da) == (j / da))
                            removed += original(i % da, j % da);
                        if ((i % da) == (j % da))
                            removed += original(da * (i / da), da * (j / da));
                        q(i, j) = original(i, j) - removed;
                        if (i == j)
                            q(i, j) += original(0, 0);
                    }
            }
            if (interaction.isZero(0) && v.isZero(0) && q.isZero(0) &&
                (!corners || corners->pair[b] == 0)) {
                forward_.push_back(0);
                reverse_.push_back(0);
            } else {
                KernelKey key{Real(da), Real(db)}, reversed{Real(db), Real(da)};
                if (corners) {
                    key.push_back(corners->pair[b]);
                    reversed.push_back(corners->pair[b]);
                }
                append_matrix(key, interaction);
                append_matrix(key, v);
                append_matrix(key, q);
                append_matrix(reversed, reverse(interaction, da, db));
                append_matrix(reversed, reverse(v, da, db));
                append_matrix(reversed, reverse(q, da, db));
                forward_.push_back(color(std::move(key)));
                reverse_.push_back(color(std::move(reversed)));
            }
        }
    }
    topology::Lattice lattice(const std::vector<Prepared> &probes) const {
        std::map<KernelKey, int> types;
        std::vector<int> vertices;
        for (int i = 0; i < int(vertices_.size()); ++i) {
            KernelKey key{Real(vertices_[i])};
            for (auto &q : probes)
                append_matrix(key, q.q_onsite[i]);
            vertices.push_back(types.try_emplace(key, int(types.size())).first->second);
        }
        topology::Lattice l(std::move(vertices));
        for (int i = 0; i < int(forward_.size()); ++i) {
            auto &b = p_.model->bonds[i];
            l.link(b.a, b.b, b.displacement, forward_[i], reverse_[i]);
        }
        return l;
    }
    Graph operator()(const std::vector<Site> &sites) const {
        return induced_graph(*p_.model,sites,vertices_,forward_,reverse_);
    }
};
// Called only after pair_creation_filter proved that every nonzero step
// changes exactly one level on each colour in the same direction. Thus the
// level difference is conserved and hopping endpoints have the same colour.
// Every vertex on the opposite colour needs two visits in a linked term:
// deleting a vertex frozen in its reference state changes no denominator.
// The vacuum shift and the subtractions are still needed on the other colour.
unsigned excluded_endpoints(const product_layout &layout, const Prepared &p, const Cluster &active,
                            std::size_t order) {
    const auto n = layout.sites.size();
    if (n <= order / 2 || n > 23)
        return 0;
    unsigned links[23]{};
    for (auto &instance : active) {
        auto &ends = p.terms[instance.term].sites;
        auto endpoint = [&](Site s) {
            s.cell = s.cell + instance.origin;
            return layout.index(s);
        };
        int a = endpoint(ends[0]), b = endpoint(ends[1]);
        links[a] |= 1u << b;
        links[b] |= 1u << a;
    }
    unsigned sides[2]{};
    unsigned all = (1u << n) - 1;
    while ((sides[0] | sides[1]) != all) {
        unsigned next = 1u << std::countr_zero(all ^ (sides[0] | sides[1]));
        for (int color = 0; next; color ^= 1) {
            sides[color] |= next;
            unsigned adjacent = 0;
            for (; next; next &= next - 1)
                adjacent |= links[std::countr_zero(next)];
            if (adjacent & sides[color])
                return 0;
            next = adjacent & ~sides[1 - color];
        }
    }
    for (int i : {0, 1})
        if (std::size_t(std::popcount(sides[i])) > order / 2)
            return sides[1 - i];
    return 0;
}
// Returning paths use floor(N/2) steps from the retained sector. With
// off-diagonal covariance each of the two vacuum legs can use N steps.
// Construct the reachable set before assembling the finite matrices.
struct RestrictedOperators {
    site_rows rows;
    std::vector<Real> diagonal;
    Sparse perturbation, observable;
    bool certified = false, corner = false, compact_operator = false;
};
RestrictedOperators restricted_operators(const Prepared &p, const Cluster &active,
                                         const product_layout &basis, std::size_t order,
                                         bool excitations, const Limits &limits, bool covariance,
                                         bool off_diagonal, const detail::IsingCorners *corners,
                                         site_steps &steps) {
    const unsigned exclude = steps.exclude;
    struct Local {
        int da, db;
        product_id sa, sb;
        std::vector<std::vector<std::pair<product_id, Complex>>> transitions;

        int shift_a = -1, shift_b = -1;
        int column(product_id state) const {
            if (shift_a >= 0)
                return ((state >> shift_a) & (da - 1)) + da * ((state >> shift_b) & (db - 1));
            return int((state / sa) % da) + da * int((state / sb) % db);
        }
    };
    std::vector<Local> terms;
    for (auto instance : active) {
        const auto &term = p.terms[instance.term];
        const bool onsite = term.sites.size() == 1;
        Site left = term.sites[0], right = onsite ? left : term.sites[1];
        left.cell = left.cell + instance.origin;
        right.cell = right.cell + instance.origin;
        const int a = basis.index(left), b = basis.index(right);
        // An onsite transition has a single dummy spectator level.
        // Each term replaces at most two digits. Its signed displacement,
        // every partial displacement and the final address are bounded by
        // the checked product minus one. Multiply in the address type.
        Local local{basis.dims[a], onsite ? 1 : basis.dims[b],
                    basis.strides[a], basis.strides[b], {}};
        if (local.da > std::numeric_limits<int>::max() / local.db)
            throw std::overflow_error("site operator exceeds the local index range");
        if (limits.induced_optimizations && std::has_single_bit(std::uint64_t(local.sa)) &&
            std::has_single_bit(std::uint64_t(local.sb)) &&
            std::has_single_bit(unsigned(local.da)) && std::has_single_bit(unsigned(local.db))) {
            local.shift_a = std::countr_zero(std::uint64_t(local.sa));
            local.shift_b = std::countr_zero(std::uint64_t(local.sb));
        }
        local.transitions.resize(term.h.cols());
        for (int col = 0; col < term.h.cols(); ++col)
            for (int row = 0; row < term.h.rows(); ++row)
                if (term.h(row, col) != Complex{})
                    local.transitions[col].push_back(
                        {(row % local.da - col % local.da) * local.sa +
                             (row / local.da - col / local.da) * local.sb,
                         term.h(row, col)});
        terms.push_back(std::move(local));
    }
    // In a binary basis each occupancy mask already is a product state.
    // The existing binary recurrence is cheaper there unless proof is required.
    std::optional<ReferenceDiagonal> costs;
    bool corner = false;
    if (limits.reference_certificate && (!basis.binary || limits.require_site_certificate)) {
        corner = corners && corners->certifies(basis.sites);
        costs.emplace(p, basis);
        // Never apply the ferromagnetic omitted-level bound to signed costs.
        // For an untruncated basis the original local bounds remain valid.
        if (!corner && ((corners && !p.bounded_frames.empty()) ||
                         !costs->certifies_sites(basis, excitations, p.full_ferromagnetic_twice_spin)))
            costs.reset();
    }
    if (!costs && limits.require_site_certificate)
        throw SiteCertificateFailure(
            "site reference certificate failed on " + std::to_string(basis.sites.size()) +
            " sites: cannot prove " +
            (excitations ? "vacuum stability and one-particle separation" : "vacuum stability") +
            (corners ? " from physical Ising corners" : " from local energy bounds") +
            "; full screening disabled by require_site_certificate");

    // The index is a visited set during breadth-first traversal and becomes
    // the compact row map after sorting. No product-sized arrays on success.
    RestrictedOperators out;
    auto &[queue, sparse, dense] = out.rows;
    std::optional<Basis> full;
    if (!costs) {
        if (basis.size > std::numeric_limits<int>::max())
            throw std::length_error("full reference screening exceeds the product-state index "
                                    "range without a site certificate");
        full.emplace(*p.model, basis.sites, limits);
        detail::check_support(full->size, sizeof(int) + sizeof(Real), basis.support_bytes);
        dense.assign(full->size, -1);
    }
    // Budget the queue's geometric growth, diagonal, hash node and buckets
    // together. The exhaustive path additionally keeps the full screen.
    const auto bytes = sizeof(Real) + 2 * sizeof(product_id) +
                       (costs ? sizeof(product_id) + sizeof(int) + 5 * sizeof(void *) : 0);
    const auto reserved = dense.size() * (sizeof(int) + sizeof(Real));
    const auto remaining = basis.support_bytes - reserved; // checked before dense.assign
    const auto cap = std::min<std::size_t>(std::numeric_limits<int>::max(), remaining / bytes);
    auto visit = [&](product_id state) -> int {
        if (queue.size() == cap) {
            // A previously visited state is legal even at the cap.
            const int row = queue.empty() ? -1 : out.rows.find(state);
            if (row >= 0)
                return row;
            detail::check_sparse_size(queue.size() + 1, bytes, remaining);
        }
        const int row = int(queue.size());
        if (costs) {
            const auto [it, fresh] = sparse.try_emplace(state, row);
            if (!fresh)
                return it->second;
        } else {
            if (dense[state] >= 0)
                return dense[state];
            dense[state] = row;
        }
        queue.push_back(state);
        return row;
    };
    // During discovery retain each directed transition once. Values live
    // in the immutable term tables. The final shell needs its own scan:
    // same-layer and diagonal transitions can contribute at odd order.
    struct arc {
        int row;
        const Complex *value;
    };
    std::vector<arc> arcs;
    std::vector<int> start;
    bool collect = limits.induced_optimizations && !off_diagonal;
    auto arc_limit = std::min<std::size_t>(basis.support_bytes / detail::triplet_bytes,
                                           std::numeric_limits<int>::max());
    auto remember = [&](int row, const Complex &value) {
        if (!collect)
            return;
        if (arcs.size() >= arc_limit) {
            collect = false;
            std::vector<arc>().swap(arcs);
            return;
        }
        arcs.push_back({row, &value});
    };
    visit(0);
    if (excitations)
        for (auto state : basis.strides)
            visit(state);
    std::size_t head = 0;
    // A transverse pair can close the path by changing two local states.
    // Each leg separately originates at the vacuum and can have length N.
    const auto distance = off_diagonal ? order : order / 2;
    for (std::size_t depth = 0; depth < distance && head < queue.size(); ++depth) {
        const std::size_t end = queue.size();
        for (; head < end; ++head) {
            const auto state = queue[head];
            if (collect)
                start.push_back(int(arcs.size()));
            // Keep the bare rows. Prune only returns to a proven absent
            // colour. The full omitted-state screen below still runs.
            if (exclude && !depth && head && (exclude & (1u << (head - 1))))
                continue;
            for (const auto &term : terms) {
                for (const auto &[delta, value] : term.transitions[term.column(state)]) {
                    const int row = visit(state + delta);
                    remember(row, value);
                }
            }
        }
    }
    // Complete the final shell without discovering any further states.
    // This gives a single allocation bound for the compressed operator,
    // including same-shell and diagonal transitions at odd order.
    if (collect && head) {
        for (std::size_t col = head; collect && col < queue.size(); ++col) {
            start.push_back(int(arcs.size()));
            const auto state = queue[col];
            for (const auto &term : terms)
                for (const auto &[delta, value] : term.transitions[term.column(state)]) {
                    int row = out.rows.find(state + delta);
                    if (row >= 0)
                        remember(row, value);
                }
        }
        start.push_back(int(arcs.size()));
    }
    // Retain the product order of observable contractions. Their compensated
    // block sums can be sensitive to the exact row grouping at high orders.
    std::vector<int> original;
    const bool sorted = !collect || !head || covariance || p.has_observable;
    if (sorted) {
        std::sort(queue.begin(), queue.end());
        if (collect && head) {
            // A relabeling needs both directions only while remapping arcs.
            if (queue.size() > remaining / (bytes + 3 * sizeof(int))) {
                collect = false;
                std::vector<arc>().swap(arcs);
            } else {
                original.reserve(queue.size());
                std::vector<int> remap(queue.size());
                for (auto state : queue) {
                    int old = out.rows.find(state);
                    remap[old] = int(original.size());
                    original.push_back(old);
                }
                for (auto &a : arcs)
                    a.row = remap[a.row];
            }
        }
    }
    out.certified = costs.has_value();
    out.corner = out.certified && corner;
    if (costs) {
        out.diagonal = costs->values(basis, queue);
    } else {
        // Inconclusive bounds must preserve the exhaustive reference screen.
        // A hidden resonance requires restoring the entire finite problem.
        const auto full_diagonal = reference_energies(p, *full);
        Real scale = 0;
        for (Real energy : full_diagonal)
            scale = std::max(scale, std::abs(energy));
        std::vector<Real> bare;
        if (excitations)
            for (int retained : full->strides)
                if (std::find(bare.begin(), bare.end(), full_diagonal[retained]) == bare.end())
                    bare.push_back(full_diagonal[retained]);
        bool restore_full = false;
        for (int state = 1; state < full->size && !restore_full; ++state) {
            if (dense[state] >= 0)
                continue;
            const Real energy = full_diagonal[state];
            if (energy <= 1e-14L * scale)
                restore_full = true;
            for (Real e : bare)
                if (std::abs(energy - e) <= 1e-13L * std::max(std::abs(energy), std::abs(e)))
                    restore_full = true;
        }
        if (restore_full) {
            collect = false;
            detail::check_sparse_size(full->size, bytes, remaining);
            queue.resize(full->size);
            std::iota(queue.begin(), queue.end(), product_id{0});
        }
        out.diagonal.reserve(queue.size());
        for (auto state : queue)
            out.diagonal.push_back(full_diagonal[state]);
    }
    if (sorted || !collect)
        for (std::size_t i = 0; i < queue.size(); ++i) {
            if (costs)
                sparse.at(queue[i]) = int(i);
            else
                dense[queue[i]] = int(i);
        }
    std::vector<Real> source;
    if (p.has_observable && !covariance) {
        source.resize(queue.size());
        for (std::size_t site = 0; site < basis.sites.size(); ++site) {
            const auto &h = p.onsite[basis.sites[site].basis];
            std::vector<Real> probe(h.rows());
            for (int level = 0; level < h.rows(); ++level) {
                probe[level] = checked_real(p.q_onsite[basis.sites[site].basis](level, level),
                                            "restricted onsite observable");
            }
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const int level = basis.digit(queue[i], site);
                source[i] += probe[level];
            }
        }
        std::set<std::pair<std::size_t, Cell>> touching;
        for (auto site : basis.sites)
            for (std::size_t b = 0; b < p.model->bonds.size(); ++b) {
                const auto &bond = p.model->bonds[b];
                if (site.basis == bond.a)
                    touching.emplace(b, site.cell);
                if (site.basis == bond.b)
                    touching.emplace(b, site.cell - bond.displacement);
            }
        for (const auto &[b, origin] : touching) {
            const auto &bond = p.model->bonds[b];
            const int a = basis.index({origin, bond.a});
            const int c = basis.index({origin + bond.displacement, bond.b});
            const int da = p.model->atoms[bond.a].twice_spin + 1;
            const auto &h = p.bond_h[b];
            std::vector<Real> probe(h.rows());
            for (int local = 0; local < h.rows(); ++local) {
                probe[local] =
                    checked_real(p.q_bonds[b](local, local), "restricted bond observable");
            }
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const int left = a < 0 ? 0 : basis.digit(queue[i], a);
                const int right = c < 0 ? 0 : basis.digit(queue[i], c);
                const int local = left + da * right;
                source[i] += probe[local];
            }
        }
    }
    if (collect && head) {
        // Sort compact row IDs and pointers, not full complex coefficients.
        // Stable order is required when several terms share an entry.
        auto &v = out.perturbation;
        v.resize(queue.size(), queue.size());
        v.reserve(int(arcs.size()));
        steps.indexed = true;
        // Move the component pass here only if its parents fit alongside
        // the live support. Otherwise the existing scan runs after assembly.
        if (excitations && limits.sector_blocks &&
            queue.size() <= remaining / (bytes + 3 * sizeof(int)) &&
            arcs.size() <=
                (remaining - queue.size() * (bytes + 3 * sizeof(int))) / detail::triplet_bytes) {
            steps.components.resize(queue.size());
            std::iota(steps.components.begin(), steps.components.end(), 0);
        }
        for (int col = 0; col < int(queue.size()); ++col) {
            const int k = original.empty() ? col : original[col];
            auto first = arcs.begin() + start[k], end = arcs.begin() + start[k + 1];
            if (end - first > 32)
                std::stable_sort(first, end,
                                 [](const arc &a, const arc &b) { return a.row < b.row; });
            else
                for (auto it = first; it != end; ++it) {
                    auto item = *it;
                    auto pos = it;
                    while (pos != first && item.row < (pos - 1)->row) {
                        *pos = *(pos - 1);
                        --pos;
                    }
                    *pos = item;
                }
            v.startVec(col);
            while (first != end) {
                const int row = first->row;
                Complex value = *first->value;
                ++first;
                while (first != end && row == first->row) {
                    value += *first->value;
                    ++first;
                }
                if (value == Complex{})
                    continue;
                v.insertBack(row, col) = value;
                if (!steps.components.empty())
                    detail::join_transition(steps.components, row, col);
            }
        }
        v.finalize();
        out.compact_operator = true;
    } else {
        std::vector<arc>().swap(arcs);
        std::vector<Eigen::Triplet<Complex>> entries;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const auto state = queue[i];
            for (const auto &term : terms) {
                for (auto [delta, value] : term.transitions[term.column(state)]) {
                    const int row = out.rows.find(state + delta);
                    if (row >= 0) {
                        detail::check_triplet_growth(entries, basis.support_bytes);
                        entries.emplace_back(row, int(i), value);
                    }
                }
            }
        }
        out.perturbation.resize(queue.size(), queue.size());
        out.perturbation.setFromTriplets(entries.begin(), entries.end());
        out.perturbation.prune(Complex{}, 0);
    }
    if (p.has_observable && !covariance) {
        std::vector<Eigen::Triplet<Complex>> diagonal_source;
        for (std::size_t i = 0; i < source.size(); ++i)
            if (source[i] != 0) {
                detail::check_triplet_growth(diagonal_source, basis.support_bytes);
                diagonal_source.emplace_back(int(i), int(i), source[i]);
            }
        out.observable.resize(source.size(), source.size());
        out.observable.setFromTriplets(diagonal_source.begin(), diagonal_source.end());
    }
    if (!off_diagonal) {
        std::unordered_map<product_id, int>().swap(sparse);
        std::vector<int>().swap(dense);
    }
    return out;
}
struct Weight {
    Series energy, observable;
    std::optional<Series> curvature;
    Matrix means; // Rows are powers, columns are canonical vertices.
    std::vector<Sparse> matrix, amplitudes;
};
struct Embedded {
    std::shared_ptr<const Weight> weight;
    std::vector<int> permutation;
};
struct displacement_hash {
    std::size_t operator()(const HoppingKey &key) const {
        std::size_t h = key.a;
        h = h * 131 + key.b;
        for (int x : key.displacement)
            h = h * 131 + x;
        return h;
    }
};
using placement_counts = std::unordered_map<HoppingKey, std::vector<unsigned>, displacement_hash>;
struct Job {
    std::vector<Site> sites;
    Graph graph;
    std::vector<int> permutation;
    std::shared_ptr<Weight> weight;
    std::map<std::string, double> seconds;
    std::size_t largest = 0;
    Real residual = 0;
    std::exception_ptr error;
    bool certified = false, corner = false, compact_operator = false;
    std::size_t workspace = 0;
    int workers = 1;
    std::size_t id = 0, children = 0;
    std::vector<int> inverse{};
    bool composed = false;
    site_steps steps{};
    std::size_t placements = 0, restored = 0;
    placement_counts counts{};

    void record_kernels(GroundResult &result) const {
        result.packed_sectors += steps.packed;
        result.omitted_sectors += steps.omitted;
        result.metric_orders_saved += steps.metric_saved;
        result.compact_operators += compact_operator;
        result.tiled_sectors += steps.tiled;
        result.gathered_sectors += steps.gathered;
        result.indexed_operators += steps.indexed;
        result.reused_components += steps.reused;
    }
};
struct Pending {
    const Cluster *cluster;
    std::vector<Site> sites;
    CanonicalGraph canonical;
    std::vector<int> permutation;
    std::shared_ptr<const Weight> weight;
};
std::size_t weight_budget(int size, std::size_t order, bool excitations) {
    std::size_t bytes = sizeof(Weight) + 2 * (order + 1) * sizeof(Real);
    if (excitations) {
        bytes += (order + 1) * (sizeof(Sparse) + (size + 1) * sizeof(int));
        std::size_t nonzero_orders =
            order + 1 - std::min(order + 1, std::size_t(std::max(1, size - 1)));
        bytes += nonzero_orders * size * size * (sizeof(Complex) + sizeof(int));
    }
    return bytes;
}
} // namespace

topology::Lattice topology::spin_lattice(const Prepared &p) {
    auto l = GraphModel(p).lattice({});
    std::iota(l.colors.begin(), l.colors.end(), 0);
    return l;
}

GroundResult induced_site_graphs(const Prepared &p, const Prepared &inventory, std::size_t order,
                                 const Limits &limits, bool excitations, bool observable_extra,
                                 Progress progress, SiteMeasurements *measurement,
                                 const std::vector<Prepared> &probes, bool automatic) {
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    const bool curvature = measurement && measurement->curvature;
    const bool covariance = measurement && !curvature;
    const bool matrix_weights = excitations || covariance;
    const bool off_diagonal = covariance && observable_extra;
    if (measurement && excitations)
        throw std::logic_error("distinct finite kernels required for hopping and static probes");
    if (curvature)
        measurement->second = Series(order);
    if (covariance) {
        measurement->means.resize(p.q_onsite.size(), std::vector<Complex>(order + 1));
        for (int i = 0; i < int(p.q_onsite.size()); ++i) {
            const auto &op = p.q_onsite[i];
            measurement->means[i][0] = op(0, 0);
            Real var = op.col(0).tail(op.rows() - 1).squaredNorm();
            if (var) {
                auto &row = measurement->covariance[{i, i, {}}];
                row.resize(order + 1);
                row[0] = var;
            }
        }
    }
    auto started = Clock::now();
    if (limits.require_site_certificate && observable_extra)
        throw std::invalid_argument("require_site_certificate needs a diagonal observable");
    GroundResult result;
    result.used_sites = true;
    if (excitations)
        result.hopping_method = hopping_method(p, limits);
    const bool restrict_states =
        probes.empty() && limits.compact_states && (!observable_extra || covariance);
    result.compact_site_ground = restrict_states;
    if (!p.bounded_frames.empty())
        for (const auto &a : p.model->atoms)
            result.indexed_levels.push_back(a.twice_spin);
    result.energy = Series(order, p.background_energy);
    result.expectation = Series(order, p.background_observable);
    result.has_observable = p.has_observable;
    const auto pass = curvature ? "site_curvature" : covariance ? "site_covariance" : "sites";
    SymmetryInfo symmetry;
    if (limits.use_symmetry) {
        symmetry = symmetry_detail::spin_plan(p, limits, pass, excitations);
        result.symmetry.candidates = symmetry.candidates;
        result.symmetry.operations = symmetry.operations.size();
        for (auto &op : symmetry.operations) {
            op.term_map = op.basis_map;
            op.term_shift = op.basis_shift;
        }
    }
    const bool use_orbits =
        limits.use_symmetry && limits.site_orbits && symmetry.operations.size() > 1;
    Limits generation = limits;
    generation.selection_rules = false;
    // A column is a probe on a vertex or a directed bond starting there.
    // Bond columns are transported by the initial vertex. A marked colour
    // fixes the second endpoint, including on a zero-exchange link.
    struct Column {
        int channel, bond;
    };
    std::vector<Column> columns;
    for (int i = 0; i < int(probes.size()); ++i) {
        columns.push_back({i, -1});
        for (int b = 0; b < int(probes[i].q_bonds.size()); ++b)
            if (!probes[i].q_bonds[b].isZero(0))
                columns.push_back({i, b});
    }
    bool links = columns.size() != probes.size();
    auto filter = probes.empty() && limits.selection_rules && limits.site_charge_pruning
                      ? pair_creation_filter(p, order, excitations)
                      : ClusterFilter{};
    result.site_pair_creation_bound = bool(filter);
    if (!links && !filter && limits.selection_rules && limits.site_charge_pruning &&
        limits.site_independent_set_pruning) {
        filter = independent_set_filter(p, order, excitations);
        result.site_independent_set_bound = bool(filter);
    }
    // Two field or correlation insertions change at most one site each. On an
    // independent set they save at most two visits, including at odd orders.
    // A color imbalance restriction for one-particle hopping does not follow.
    if ((curvature || off_diagonal) && limits.selection_rules &&
        limits.site_independent_set_pruning) {
        auto plain = p;
        plain.q_bonds.clear();
        plain.q_onsite.clear();
        filter = independent_set_filter(plain, order, true);
        result.site_independent_set_bound = bool(filter);
    }
    const auto bound = site_order(p, limits, order,
                                  links                             ? 4
                                  : excitations || observable_extra ? 2
                                                                    : 0,
                                  excitations);
    result.site_onsite_bound = bound.onsite;
    result.site_support_limit = bound.limit;
    std::optional<detail::IsingCorners> corners;
    if (p.ising && detail::IsingCorners::needed(p)) {
        if (restrict_states && !excitations && !measurement && !observable_extra &&
            limits.reference_certificate)
            corners.emplace(p, symmetry);
        if (!p.bounded_frames.empty() && (!corners || !limits.require_site_certificate))
            throw std::invalid_argument("signed site_level_bound requires a certified Ising vacuum");
    }
    GraphModel graph_model(p, corners ? &*corners : nullptr);
    auto schedule = limits;
    if (limits.induced_optimizations && !limits.worker_batch_size)
        schedule.worker_batch_size = std::size_t(16 * limits.threads);
    std::optional<topology::Catalogue> catalogue;
    std::vector<std::shared_ptr<const Weight>> reduced;
    // Predict reuse from repeated outgoing edge and endpoint colours
    // (including all measured operators), not coordination number alone.
    // A chain has many repeated colours but no branching. Fully coloured
    // branches have many embeddings but little graph reuse.
    auto prefer_graphs = [&] {
#ifdef GLC_QUAD
        return false;
#else
        if (!automatic || p.terms.empty() || !limits.induced_optimizations || order < 6 ||
            order >= max_induced_sites || limits.max_support_workspace_bytes < (64u << 20))
            return false;
        bool periodic = false;
        for (auto &b : p.model->bonds)
            for (int x : b.displacement) {
                if (x > INT_MAX / 64 || x < -INT_MAX / 64)
                    return false;
                periodic |= x != 0;
            }
        if (!periodic)
            return false;
        auto l = graph_model.lattice({});
        for (const auto &links : l.links) {
            if (links.size() < 3)
                continue;
            const int reuse = order >= 8 ? 2 : 3;
            std::map<std::pair<int, int>, int> counts;
            for (const auto &e : links)
                if (++counts[{e.color, l.colors[e.step.basis]}] >= reuse)
                    return true;
        }
        return false;
#endif
    };
    if (limits.abstract_graphs || prefer_graphs()) {
        if (!limits.site_graphs || measurement || (limits.use_symmetry && !probes.empty()))
            throw std::invalid_argument("abstract_graphs requires site graphs, dedicated static "
                                        "measurements and no symmetry override");
        auto lattice = graph_model.lattice(probes);
        for (auto col : columns)
            if (col.bond >= 0) {
                auto &b = p.model->bonds[col.bond];
                lattice.mark({{{}, b.a}, {b.displacement, b.b}});
            }
        catalogue.emplace(std::move(lattice), std::max<std::size_t>(1, bound.limit), limits,
                          progress, std::move(filter), use_orbits ? &symmetry : nullptr);
        result.enumeration.candidates = catalogue->candidates;
        result.enumeration.accepted = catalogue->nodes.size();
        const auto window = catalogue->weights(schedule);
        // The estimate is uniform within a size. Keep the full topology
        // charge and all lower weights, plus the largest live final batch.
        for (std::size_t i = 0; i < window.retained + window.final_batch; ++i) {
            const auto size = catalogue->nodes[i].sites.size();
            catalogue->charge(weight_budget(size, order, matrix_weights), 1 + columns.size());
            catalogue->charge(sizeof(Real) + (covariance ? size * sizeof(Complex) : 0), order + 1);
        }
        reduced.resize(window.retained);
        for (auto &probe : probes) {
            auto &t = result.transitions.emplace_back();
            if (links) {
                for (const auto &a : p.model->atoms)
                    t.positions.push_back(a.position);
                for (const auto &b : p.model->bonds) {
                    Vec3 center = p.model->atoms[b.a].position + p.model->atoms[b.b].position;
                    for (int k = 0; k < 3; ++k)
                        center[k] += b.displacement[k];
                    t.positions.push_back(center / 2);
                }
                continue; // include the bare columns in subtraction below
            }
            for (int i = 0; i < int(p.model->atoms.size()); ++i) {
                auto &a = t.amplitudes[{i, i, {}}];
                a.resize(order + 1);
                a[0] = probe.q_onsite[i](1, 0);
            }
        }
    }
    auto clusters =
        catalogue
            ? std::vector<Cluster>{}
            : enumerate_clusters(inventory, bound.limit, generation, progress, true, excitations,
                                 use_orbits ? &symmetry : nullptr, std::move(filter),
                                 {.concurrent_filter = true, .stats = &result.enumeration});
    result.clusters = use_orbits ? 0 : clusters.size();
    result.cluster_orbits = use_orbits ? clusters.size() : 0;
    result.phase_seconds["enumeration"] = seconds_since(started);
    std::map<Cluster, Embedded> weights;
    glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
    storage.clusters(clusters);
    std::unordered_map<GraphKey, std::shared_ptr<const Weight>, GraphHash> cache;
    if (excitations)
        for (std::size_t a = 0; a < p.model->atoms.size(); ++a) {
            Basis one(*p.model, {{Cell{}, int(a)}}, limits);
            auto &coeff = result.hopping[{int(a), int(a), {}}];
            coeff.resize(order + 1);
            coeff[0] = reference_energies(p, one)[1];
        }
    result.worker_threads = 1;
    auto evaluate = [&](Job &job) {
#ifdef GLC_HAVE_OPENMP
        job.workers = omp_get_num_threads();
#endif
        const auto &sites = job.sites;
        const auto &graph = job.graph;
        const auto &permutation = job.permutation;
        int size = sites.size();
        ScopedTiming construction(job.seconds, "matrix_construction");
        product_layout layout(*p.model, sites, limits);
        std::optional<Basis> full;
        if (!restrict_states)
            full.emplace(*p.model, sites, limits);
        std::vector<Real> diagonal;
        site_rows restricted_states;
        Cluster active;
        for (std::size_t t = 0; t < p.terms.size(); ++t) {
            const auto &term = p.terms[t];
            for (auto site : sites)
                if (site.basis == term.sites[0].basis) {
                    Cell origin = site.cell - term.sites[0].cell;
                    bool internal = true;
                    for (auto endpoint : term.sites) {
                        endpoint.cell = endpoint.cell + origin;
                        if (layout.index(endpoint) < 0)
                            internal = false;
                    }
                    if (internal)
                        active.push_back({int(t), origin});
                }
        }
        Sparse v, q;
        if (restrict_states) {
            if (excitations && limits.induced_optimizations) {
                // Every reverse entry is assembled in the same term order.
                // Approximate Hermiticity does not certify a metric cutoff.
                job.steps.exact_adjoint = std::all_of(active.begin(), active.end(), [&](auto i) {
                    const auto &h = p.terms[i.term].h;
                    return h == h.adjoint();
                });
            }
            if (excitations && limits.induced_optimizations && result.site_pair_creation_bound &&
                limits.sector_blocks && result.hopping_method != HoppingMethod::unitary)
                job.steps.exclude = excluded_endpoints(layout, p, active, order);
            auto operators =
                restricted_operators(p, active, layout, order, excitations, limits, covariance,
                                     off_diagonal, corners ? &*corners : nullptr, job.steps);
            job.certified = operators.certified;
            job.corner = operators.corner;
            job.compact_operator = operators.compact_operator;
            restricted_states = std::move(operators.rows);
            diagonal = std::move(operators.diagonal);
            v = std::move(operators.perturbation);
            q = std::move(operators.observable);
            if (excitations && limits.induced_optimizations) {
                // The optional gather shares the state support budget. Reserve
                // space for the operator, labels, diagonal and component maps.
                auto &spare = job.steps.scratch_bytes;
                spare = layout.support_bytes;
                auto charge = [&](std::size_t count, std::size_t bytes) {
                    spare = count > spare / bytes ? 0 : spare - count * bytes;
                };
                charge(v.data().allocatedSize(), sizeof(int) + sizeof(Complex));
                charge(q.data().allocatedSize(), sizeof(int) + sizeof(Complex));
                charge(restricted_states.labels.capacity(), sizeof(product_id));
                charge(diagonal.size(), 2 * sizeof(Real) + 16 * sizeof(int));
            }
        } else {
            const Basis &basis = *full;
            diagonal = reference_energies(p, basis);
            v = sparse_cluster_operator(p, active, basis);
            if (p.has_observable && !covariance)
                q = sparse_support_observable(p, basis);
        }
        if (measurement) {
            const long double bytes =
                (off_diagonal ? sizeof(int) * static_cast<long double>(diagonal.size()) : 0) +
                sizeof(Complex) * (order + 1.L) *
                    (diagonal.size() * 6.L + (covariance ? 3.L * size * size + 2.L * size : 0.L));
            if (bytes > measurement->workspace_bytes)
                throw std::length_error("static site workspace exceeds max_local_workspace_bytes");
            job.workspace = std::size_t(bytes);
        }
        job.largest = std::max(job.largest, diagonal.size());
        construction.stop();
        auto w = job.weight;
        if (curvature) {
            w->energy = Series(order);
            w->observable = Series(order);
            w->curvature.emplace(order);
            finite_curvature(diagonal, v, q, w->energy, w->observable, *w->curvature);
        } else if (covariance) {
            w->energy = Series(order);
            w->observable = Series(order);
        } else {
            ScopedTiming ground_time(job.seconds, "ground_kernels");
            auto ground = finite_ground(diagonal, v, q, order, p.has_observable,
                                        limits.sector_blocks, layout.support_bytes,
                                        restrict_states && limits.induced_optimizations);
            w->energy = std::move(ground.first);
            w->observable = std::move(ground.second);
        }
        std::vector<Matrix> matrix, amplitudes;
        if (!probes.empty()) {
            const Basis &basis = *full;
            ScopedTiming excitation_time(job.seconds, "excitation_kernels");
            std::vector<Sparse> ops;
            for (auto col : columns)
                for (auto site : sites) {
                    auto &probe = probes[col.channel];
                    std::vector<Eigen::Triplet<Complex>> entries;
                    if (col.bond < 0)
                        add_embedded(entries, basis, {site}, probe.q_onsite[site.basis]);
                    else {
                        auto &b = p.model->bonds[col.bond];
                        Site end{site.cell + b.displacement, b.b};
                        if (site.basis == b.a && basis.index(end) >= 0)
                            add_embedded(entries, basis, {site, end}, probe.q_bonds[col.bond]);
                    }
                    Sparse op(basis.size, basis.size);
                    op.setFromTriplets(entries.begin(), entries.end());
                    ops.push_back(std::move(op));
                }
            long double wave_bytes =
                sizeof(Complex) * (order + 1.L) * basis.size * (4.L + 3.L * size + ops.size());
            if (wave_bytes > limits.dense_bytes_per_worker())
                throw std::length_error("abstract_graphs transition workspace exceeds dense limit");
            auto f = finite_response(basis, diagonal, v, w->energy, order, ops);
            matrix = std::move(f.hopping);
            matrix.front().setZero(); // bare levels already entered once per basis site
            amplitudes = std::move(f.transitions);
            w->amplitudes.resize(order + 1);
        } else if (excitations) {
            ScopedTiming excitation_time(job.seconds, "excitation_kernels");
            matrix = full ? finite_hopping(*full, diagonal, v, w->energy, order, limits,
                                           result.hopping_method)
                          : finite_hopping_restricted(
                                layout, restricted_states.labels, diagonal, v, w->energy, order,
                                limits, result.hopping_method,
                                limits.induced_optimizations ? &job.steps : nullptr);
        }
        std::vector<Vector> means;
        if (covariance) {
            auto solve = off_diagonal ? finite_onsite_covariance : finite_diagonal_covariance;
            matrix = solve(p, layout, restricted_states, diagonal, v, order, means);
            w->means = Matrix::Zero(order + 1, size);
        }
        ScopedTiming subtraction(job.seconds, "subcluster_subtraction");
        if (catalogue) {
            const auto &cat = *catalogue;
            job.composed = cat.children(cat.nodes[job.id], [&](const topology::Child &c) {
                ++job.children;
                auto &sw = *reduced.at(c.index);
                for (std::size_t n = 0; n <= order; ++n) {
                    w->energy.c[n] -= sw.energy.c[n];
                    w->observable.c[n] -= sw.observable.c[n];
                }
                auto map = [&](int i) { return job.inverse.at(c.into.at(i)); };
                if (matrix_weights)
                    for (std::size_t n = links ? 0 : 1; n <= order; ++n) {
                        for (int j = 0; n && j < sw.matrix[n].outerSize(); ++j)
                            for (Sparse::InnerIterator e(sw.matrix[n], j); e; ++e)
                                matrix[n](map(e.row()), map(j)) -= e.value();
                        if (!probes.empty()) {
                            int width = c.into.size();
                            for (int j = 0; j < sw.amplitudes[n].outerSize(); ++j)
                                for (Sparse::InnerIterator e(sw.amplitudes[n], j); e; ++e)
                                    amplitudes[n](map(e.row()),
                                                  size * (j / width) + map(j % width)) -= e.value();
                        }
                    }
            });
        } else
            each_site_subset(sites, graph, [&](Cluster sub, const std::vector<Site> &subset) {
                auto normalized = canonicalize(inventory, std::move(sub));
                auto representative =
                    use_orbits ? canonicalize_symmetry(inventory, normalized.terms, symmetry)
                               : SymmetryCanonical{normalized.terms, 0, {}};
                auto it = weights.find(representative.cluster);
                if (it == weights.end())
                    return;
                const auto &embedded = it->second;
                const auto &sw = *embedded.weight;
                for (std::size_t n = 0; n <= order; ++n) {
                    w->energy.c[n] -= sw.energy.c[n];
                    w->observable.c[n] -= sw.observable.c[n];
                }
                if (curvature)
                    *w->curvature = *w->curvature - *sw.curvature;
                if (matrix_weights) {
                    std::vector<int> mapping(subset.size());
                    auto representative_sites = cluster_sites(inventory, representative.cluster);
                    for (std::size_t i = 0; i < representative_sites.size(); ++i) {
                        Site original = representative_sites[i];
                        if (use_orbits)
                            original = inverse_transform_site(
                                symmetry.operations[representative.operation], original,
                                representative.shift);
                        original.cell = original.cell + normalized.shift;
                        auto at = std::lower_bound(sites.begin(), sites.end(), original);
                        if (at == sites.end() || *at != original)
                            throw std::logic_error("symmetry-mapped subcluster site is missing");
                        mapping[embedded.permutation[i]] = at - sites.begin();
                    }
                    if (covariance)
                        for (std::size_t n = 1; n <= order; ++n)
                            for (int j = 0; j < int(mapping.size()); ++j)
                                means[n][mapping[j]] -= sw.means(n, j);
                    for (std::size_t n = 1; n <= order; ++n)
                        for (int col = 0; col < sw.matrix[n].outerSize(); ++col)
                            for (Sparse::InnerIterator entry(sw.matrix[n], col); entry; ++entry)
                                matrix[n](mapping[entry.row()], mapping[entry.col()]) -=
                                    use_orbits ? symmetry_detail::transfer(
                                                     symmetry.operations[representative.operation],
                                                     sites[mapping[entry.row()]].basis,
                                                     sites[mapping[entry.col()]].basis,
                                                     entry.value(), true, covariance)
                                               : entry.value();
                }
            });
        // Omitted entries have no raw answer. Discard their entire linked
        // difference, including the scalar shift and all child contributions.
        if (job.steps.omitted)
            for (auto &h : matrix) {
                if (!h.allFinite())
                    throw std::runtime_error("nonfinite hopping during site subtraction");
                for (unsigned mask = job.steps.exclude; mask; mask &= mask - 1) {
                    int i = std::countr_zero(mask);
                    h.row(i).setZero();
                    h.col(i).setZero();
                }
            }
        subtraction.stop();
        const Real tolerance = 1e-9L * (1 + v.norm());
        auto forbid = [&](Real magnitude) {
            job.residual = std::max(job.residual, magnitude);
            if (magnitude > tolerance)
                throw std::runtime_error("site-graph cancellation failed");
        };
        if (matrix_weights)
            w->matrix.resize(order + 1);
        for (std::size_t n = 0; n <= order; ++n) {
            if (curvature && bound.sites(n, 2) < std::size_t(size)) {
                forbid(std::abs(w->curvature->c[n]));
                w->curvature->c[n] = 0;
            }
            if (bound.sites(n) < std::size_t(size)) {
                forbid(std::abs(w->energy.c[n]));
                w->energy.c[n] = 0;
            }
            if (bound.sites(n, observable_extra ? 2 : 0) < std::size_t(size)) {
                forbid(std::abs(w->observable.c[n]));
                w->observable.c[n] = 0;
            }
            if (covariance) {
                if (bound.sites(n, off_diagonal ? 1 : 0) < std::size_t(size))
                    forbid(means[n].norm());
                else
                    for (int j = 0; j < size; ++j)
                        w->means(n, permutation[j]) = means[n][j];
            }
            if (!probes.empty() && (n || links)) {
                if (bound.sites(n, links ? 4 : 2) < std::size_t(size)) {
                    forbid(amplitudes[n].norm());
                    amplitudes[n].setZero();
                }
                std::vector<Eigen::Triplet<Complex>> entries;
                for (int i = 0; i < size; ++i)
                    for (int j = 0; j < amplitudes[n].cols(); ++j)
                        if (amplitudes[n](i, j) != Complex{})
                            entries.emplace_back(permutation[i],
                                                 size * (j / size) + permutation[j % size],
                                                 amplitudes[n](i, j));
                w->amplitudes[n].resize(size, size * columns.size());
                w->amplitudes[n].setFromTriplets(entries.begin(), entries.end());
            }
            if (matrix_weights) {
                if (bound.sites(n, excitations || off_diagonal ? 2 : 0) < std::size_t(size)) {
                    forbid(matrix[n].norm());
                    matrix[n].setZero();
                }
                std::vector<Eigen::Triplet<Complex>> entries;
                for (int i = 0; i < size; ++i)
                    for (int j = 0; j < size; ++j)
                        if (matrix[n](i, j) != Complex{})
                            entries.emplace_back(permutation[i], permutation[j], matrix[n](i, j));
                w->matrix[n].resize(size, size);
                w->matrix[n].setFromTriplets(entries.begin(), entries.end());
            }
        }
    };
    if (catalogue) {
        auto make = [&](std::size_t id) {
            Job j;
            j.id = id;
            auto &node = catalogue->nodes[id];
            j.permutation = topology::sorted_indices(node.sites);
            j.inverse.resize(node.sites.size());
            for (auto v : j.permutation) {
                j.inverse[v] = j.sites.size();
                j.sites.push_back(node.sites[v]);
            }
            j.weight = std::make_shared<Weight>();
            return j;
        };
        const auto buffer = std::min<std::size_t>(
            4 << 20, catalogue->available() / topology::batch_capacity(schedule) / 2);
        auto solve = [&](Job &job) {
            evaluate(job);
            if (!limits.induced_optimizations)
                return;
            // Each graph owns its integer histogram, so the final reduction
            // has the same order for one or many threads. Every ordered pair
            // has a separate count at each signed displacement. A bond probe
            // is carried by its marked initial vertex exactly as in visit().
            ScopedTiming timer(job.seconds, "placement_counts");
            const auto &node = catalogue->nodes[job.id];
            int n = node.sites.size();
            const auto capacity = buffer / (192 + sizeof(unsigned) * n * n);
            if (excitations && capacity < 1)
                return;
            std::vector<unsigned> used(n);
            auto include = [&](const std::vector<Sparse> &matrices) {
                for (const auto &m : matrices)
                    for (int j = 0; j < m.outerSize(); ++j)
                        for (Sparse::InnerIterator e(m, j); e; ++e)
                            used[j % n] |= 1u << e.row();
            };
            include(job.weight->matrix);
            include(job.weight->amplitudes);
            struct stream_instead {};
            try {
                catalogue->visit(
                    node,
                    [&](const topology::Sites &s) {
                        ++job.placements;
                        for (int j = 0; j < n; ++j)
                            for (unsigned b = used[j]; b; b &= b - 1) {
                                int i = std::countr_zero(b);
                                HoppingKey key{s[i].basis, s[j].basis, s[j].cell - s[i].cell};
                                auto it = job.counts.find(key);
                                if (it == job.counts.end()) {
                                    if (job.counts.size() >= capacity)
                                        throw stream_instead{};
                                    it = job.counts.try_emplace(key, n * n).first;
                                }
                                auto &copies = it->second[i + j * n];
                                if (copies == std::numeric_limits<unsigned>::max())
                                    throw stream_instead{};
                                ++copies;
                            }
                    },
                    false, &job.restored);
            } catch (const stream_instead &) {
                job.placements = 0;
                placement_counts{}.swap(job.counts);
            }
        };
        auto emit = [&](Job &job, std::size_t id) {
            auto &node = catalogue->nodes[id];
            auto &w = *job.weight;
            ++result.clusters;
            ++result.batched_kernels;
            if (job.certified)
                ++result.certified_reference_clusters;
            else
                ++result.full_reference_screens;
            result.corner_reference_clusters += job.corner;
            job.record_kernels(result);
            result.composed_parents += job.composed;
            result.abstract_subtractions += job.children;
            result.worker_threads = std::max(result.worker_threads, job.workers);
            result.largest_cluster_states = std::max(result.largest_cluster_states, job.largest);
            result.forbidden_weight_residual =
                std::max(job.residual, result.forbidden_weight_residual);
            for (auto &[phase, t] : job.seconds)
                result.phase_seconds[phase] += t;
            ScopedTiming embedding(result.phase_seconds, "embeddings");
            std::size_t count = job.placements;
            auto accumulate = [&](auto destinations) {
                const int size = node.sites.size();
                for (std::size_t n = links ? 0 : std::max(1, size - 1); n <= order; ++n) {
                    for (int j = 0; n && j < w.matrix[n].outerSize(); ++j)
                        for (Sparse::InnerIterator e(w.matrix[n], j); e; ++e)
                            destinations(e.row(), j, [&](HoppingKey key, unsigned copies) {
                                result.hopping.try_emplace(key, order + 1).first->second[n] +=
                                    Real(copies) * e.value();
                            });
                    if (!probes.empty())
                        for (int j = 0; j < w.amplitudes[n].outerSize(); ++j)
                            for (Sparse::InnerIterator e(w.amplitudes[n], j); e; ++e)
                                destinations(
                                    e.row(), j % size, [&](HoppingKey key, unsigned copies) {
                                        auto col = columns[j / size];
                                        if (col.bond >= 0)
                                            key.b = int(p.model->atoms.size()) + col.bond;
                                        auto &t = result.transitions[col.channel].amplitudes;
                                        t.try_emplace(key, order + 1).first->second[n] +=
                                            Real(copies) * e.value();
                                    });
                }
            };
            if (count) {
                result.symmetry.clusters_reused += job.restored;
                result.parallel_placements += job.workers > 1 ? count : 0;
                if (excitations)
                    accumulate([&](int i, int j, auto add) {
                        for (auto &[key, copies] : job.counts)
                            if (unsigned m = copies[i + j * node.sites.size()])
                                add(key, m);
                    });
            } else {
                catalogue->visit(node, [&](const topology::Sites &s) {
                    ++count;
                    if (excitations)
                        accumulate([&](int i, int j, auto add) {
                            add({s[i].basis, s[j].basis, s[j].cell - s[i].cell}, 1);
                        });
                });
            }
            if (!count)
                throw std::logic_error("missing graph embedding");
            result.abstract_embeddings += count;
            result.energy = result.energy + Real(count) * w.energy;
            result.expectation = result.expectation + Real(count) * w.observable;
            if (id < reduced.size())
                reduced[id] = std::move(job.weight);
        };
        topology::execute<Job>(*catalogue, schedule, make, solve, emit);
        result.deletion_maps = catalogue->deletion_maps;
        result.parallel_parents = catalogue->parallel_parents;
        result.cluster_batch_limit = catalogue->batch_limit;
        result.worker_batches = catalogue->batches;
        result.largest_worker_batch = catalogue->largest_batch;
        result.phase_seconds["total"] = seconds_since(started);
        return result;
    }
    if (limits.worker_batch_size > 65536)
        throw std::invalid_argument("worker_batch_size must be <=65536 (zero selects automatic)");
    const std::size_t batch_size = limits.worker_batch_size
                                       ? limits.worker_batch_size
                                       : std::size_t(std::max(16, 64 * limits.threads));
    result.cluster_batch_limit = batch_size;
    for (std::size_t begin = 0; begin < clusters.size();) {
        std::size_t end = begin;
        while (end < clusters.size() && end < begin + batch_size &&
               clusters[end].size() == clusters[begin].size())
            ++end;
        std::vector<Job> jobs;
        std::vector<Pending> pending;
        for (std::size_t index = begin; index < end; ++index) {
            const auto &c = clusters[index];
            auto sites = cluster_sites(inventory, c);
            const int size = sites.size();
            ScopedTiming graph_time(result.phase_seconds, "graph_isomorphism");
            auto graph = graph_model(sites);
            auto canonical = canonical_graph(graph);
            // permutation maps the geometric site's index into the canonical graph.
            std::vector<int> permutation(size);
            for (int i = 0; i < size; ++i)
                permutation[canonical.order[i]] = i;
            std::shared_ptr<const Weight> saved;
            if (limits.kernel_cache_bytes) {
                auto it = cache.find(canonical.key);
                if (it != cache.end()) {
                    saved = it->second;
                    ++result.cache.hits;
                } else
                    ++result.cache.misses;
            }
            graph_time.stop();
            if (!saved) {
                auto w = std::make_shared<Weight>();
                saved = w;
                std::size_t bytes = canonical.key.capacity() * sizeof(int) +
                                    weight_budget(size, order, matrix_weights) + 256 +
                                    (curvature ? (order + 1) * sizeof(Real) : 0) +
                                    (covariance ? size * (order + 1) * sizeof(Complex) : 0);
                if (bytes <= limits.kernel_cache_bytes &&
                    result.cache.bytes <= limits.kernel_cache_bytes - bytes) {
                    cache.emplace(canonical.key, saved);
                    result.cache.bytes += bytes;
                    ++result.cache.entries;
                }
                jobs.push_back({sites, std::move(graph), permutation, std::move(w), {}, 0, 0, {}});
            }
            pending.push_back({&c, std::move(sites), std::move(canonical), std::move(permutation),
                               std::move(saved)});
        }
        result.worker_batches += !jobs.empty();
        result.largest_worker_batch = std::max(result.largest_worker_batch, jobs.size());
        result.batched_kernels += jobs.size();
        evaluate_jobs(jobs, limits, evaluate);
        for (const auto &job : jobs) {
            if (job.error)
                std::rethrow_exception(job.error);
            // Each computed weight is shared by all its embeddings.
            const auto &value = *job.weight;
            storage.take(1, sizeof(Weight) + 4 * sizeof(void *));
            storage.payload(value.energy);
            storage.payload(value.observable);
            if (value.curvature)
                storage.payload(*value.curvature);
            storage.take(value.means.size(), sizeof(Complex));
            storage.payload(value.matrix);
            storage.payload(value.amplitudes);
            for (const auto &[phase, seconds] : job.seconds)
                result.phase_seconds[phase] += seconds;
            result.worker_threads = std::max(result.worker_threads, job.workers);
            if (job.certified)
                ++result.certified_reference_clusters;
            else
                ++result.full_reference_screens;
            result.corner_reference_clusters += job.corner;
            job.record_kernels(result);
            result.composed_parents += job.composed;
            if (measurement)
                measurement->largest_workspace=std::max(measurement->largest_workspace,job.workspace);
            result.largest_cluster_states = std::max(result.largest_cluster_states, job.largest);
            result.forbidden_weight_residual =
                std::max(result.forbidden_weight_residual, job.residual);
        }
        // Publish completed weights and sum embeddings in enumeration order.
        // All subtractions above read only strictly smaller, completed supports.
        for (auto &item : pending) {
            const auto &c = *item.cluster;
            const auto &sites = item.sites;
            const auto &canonical = item.canonical;
            auto &permutation = item.permutation;
            auto &saved = item.weight;
            // Retain one representative in memory, but count each distinct
            // translation embedding once, including its transformed hopping endpoints.
            std::map<Cluster, std::pair<std::size_t, Cell>> images;
            if (use_orbits) {
                for (std::size_t op_index = 0; op_index < symmetry.operations.size(); ++op_index) {
                    Cluster transformed;
                    for (auto site : sites) {
                        site = transform_site(symmetry.operations[op_index], site);
                        transformed.push_back({site.basis, site.cell});
                    }
                    auto normalized = canonicalize(inventory, std::move(transformed));
                    images.emplace(std::move(normalized.terms),
                                   std::pair{op_index, normalized.shift});
                }
                result.clusters += images.size();
                result.symmetry.clusters_reused += images.size() - 1;
            } else
                images.emplace(c, std::pair{std::size_t{0}, Cell{}});
            for (const auto &[image, action] : images) {
                (void)image;
                result.energy = result.energy + saved->energy;
                result.expectation = result.expectation + saved->observable;
                if (curvature)
                    measurement->second = measurement->second + *saved->curvature;
                if (covariance)
                    for (int i = 0; i < int(sites.size()); ++i) {
                        Site site = sites[canonical.order[i]];
                        if (use_orbits)
                            site = transform_site(symmetry.operations[action.first], site);
                        auto &dest = measurement->means[site.basis];
                        for (std::size_t n = 1; n <= order; ++n)
                            dest[n] += saved->means(n, i);
                    }
                if (matrix_weights)
                    for (std::size_t n = 1; n <= order; ++n)
                        for (int col = 0; col < saved->matrix[n].outerSize(); ++col)
                            for (Sparse::InnerIterator entry(saved->matrix[n], col); entry;
                                 ++entry) {
                                auto a = sites[canonical.order[entry.row()]],
                                     b = sites[canonical.order[entry.col()]];
                                auto value = entry.value();
                                if (use_orbits) {
                                    value = symmetry_detail::transfer(
                                        symmetry.operations[action.first], a.basis, b.basis, value,
                                        false, covariance);
                                    a = transform_site(symmetry.operations[action.first], a);
                                    b = transform_site(symmetry.operations[action.first], b);
                                }
                                auto &coeff =
                                    (covariance
                                         ? measurement->covariance
                                         : result.hopping)[{a.basis, b.basis, b.cell - a.cell}];
                                if (coeff.empty())
                                    coeff.resize(order + 1);
                                coeff[n] += value;
                            }
            }
            storage.key(weights, c);
            storage.payload(permutation);
            weights.emplace(c, Embedded{std::move(saved), std::move(permutation)});
        }
        begin = end;
    }
    symmetry_detail::reused(limits, pass, result.symmetry.clusters_reused);
    result.phase_seconds["total"] = seconds_since(started);
    return result;
}
} // namespace glc
