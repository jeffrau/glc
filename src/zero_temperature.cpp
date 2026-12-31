#include "inventory_budget.hpp"
#include "affine_observable.hpp"
#include "bloch_operator.hpp"
#include "transition_components.hpp"
#include "compensated_sum.hpp"
#include "exact_dyadic.hpp"
#include "finite_kernels.hpp"
#include "glc/band_series.hpp"
#include "glc/expansions.hpp"
#include "glc/timing.hpp"
#include "ground_orders.hpp"
#include "high_field_graph.hpp"
#include "high_field_orbits.hpp"
#include "local_subsets.hpp"
#include "particle_grading.hpp"
#include "site_measurements.hpp"
#include "site_order.hpp"
#include "site_probe.hpp"
#include "spin_graph.hpp"
#include "symmetry_internal.hpp"
#include "workspace.hpp"
#include "support_workspace.hpp"
#include <Eigen/Eigenvalues>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <exception>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <variant>
namespace glc {
struct GroundWeight {
    Series energy, observable;
    std::vector<Sparse> hopping;
    std::vector<Site> sites;
    std::vector<Sparse> transitions;
};
namespace {
// The subtraction table only inserts immutable map nodes. Each image refers
// directly to an owning node, never to a batch, a cache entry or another image.
// sites[i] is the image of the owner's i-th site, not the sorted site list.
struct GroundImage {
    const GroundWeight &owner;
    std::vector<Site> sites;
};
using StoredWeight = std::variant<GroundWeight, GroundImage>;
struct WeightView {
    const GroundWeight &owner;
    const std::vector<Site> &sites;
};
WeightView weight_view(const StoredWeight &entry) {
    if (const auto *image = std::get_if<GroundImage>(&entry))
        return {image->owner, image->sites};
    const auto &owner = std::get<GroundWeight>(entry);
    return {owner, owner.sites};
}

// Compare the assembled image, including every internal probe channel. A
// channel occupies one block of site columns. No tolerance is appropriate:
// even a small change must survive later subcluster subtraction.
bool same_response(const std::vector<Sparse> &source, const std::vector<Sparse> &image,
                   const std::vector<int> &mapping) {
    if (source.size() != image.size() || mapping.empty())
        return false;
    const int sites = int(mapping.size());
    for (std::size_t n = 1; n < source.size(); ++n) {
        const auto &a = source[n], &b = image[n];
        if (a.rows() != sites || b.rows() != sites || a.cols() != b.cols() ||
            a.cols() % sites || a.nonZeros() != b.nonZeros())
            return false;
        for (int col = 0; col < a.outerSize(); ++col) {
            const int target = col - col % sites + mapping[col % sites];
            for (Sparse::InnerIterator e(a, col); e; ++e)
                // An explicit zero could match a missing coefficient and
                // hide a different stored entry despite equal counts.
                if (e.value() == Complex{} || e.value() != b.coeff(mapping[e.row()], target))
                    return false;
        }
    }
    return true;
}

// Restore a representative in a specified translated embedding. Both the
// translation inventory and the orbit traversal use this same spin action.
struct TransformedWeight {
    GroundWeight weight;
    std::vector<Site> sites;
    std::vector<int> mapping;
};
TransformedWeight transformed_weight(const GroundWeight &original,
                                     const std::vector<Site> &original_sites,
                                     const PermutationSymmetry &operation, Cell shift,
                                     std::size_t order, std::size_t probe_count) {
    GroundWeight w{original.energy, original.observable, {}, {}, {}};
    std::vector<Site> transformed;
    for (auto site : original_sites)
        transformed.push_back(inverse_transform_site(operation, site, shift));
    w.sites = transformed;
    std::sort(w.sites.begin(), w.sites.end());
    std::vector<int> mapping;
    for (auto site : transformed)
        mapping.push_back(std::lower_bound(w.sites.begin(), w.sites.end(), site) - w.sites.begin());
    if (!original.hopping.empty()) {
        w.hopping.resize(order + 1);
        for (std::size_t n = 1; n <= order; ++n) {
            std::vector<Eigen::Triplet<Complex>> entries;
            for (int col = 0; col < original.hopping[n].outerSize(); ++col)
                for (Sparse::InnerIterator entry(original.hopping[n], col); entry; ++entry)
                    entries.emplace_back(mapping[entry.row()], mapping[entry.col()],
                                         symmetry_detail::transfer(
                                             operation, transformed[entry.row()].basis,
                                             transformed[entry.col()].basis, entry.value(), true));
            w.hopping[n].resize(w.sites.size(), w.sites.size());
            w.hopping[n].setFromTriplets(entries.begin(), entries.end());
        }
    }
    if (!original.transitions.empty()) {
        w.transitions.resize(order + 1);
        for (std::size_t n = 1; n <= order; ++n) {
            std::vector<Eigen::Triplet<Complex>> entries;
            for (int col = 0; col < original.transitions[n].outerSize(); ++col)
                for (Sparse::InnerIterator entry(original.transitions[n], col); entry; ++entry) {
                    auto probe = entry.col() / w.sites.size();
                    auto column = entry.col() % w.sites.size();
                    if (!operation.action)
                        entries.emplace_back(mapping[entry.row()],
                                             probe * w.sites.size() + mapping[column],
                                             entry.value());
                    else {
                        auto &u = *operation.action;
                        auto f = symmetry_detail::phase(u, transformed[entry.row()].basis);
                        Complex z =
                            symmetry_detail::conjugate(std::conj(f) * entry.value(), u.anti);
                        for (auto &target :
                             u.inverse_channels.at({int(probe), original_sites[column].basis}))
                            entries.emplace_back(mapping[entry.row()],
                                                 target.key.first * w.sites.size() +
                                                     mapping[column],
                                                 z * target.factor);
                    }
                }
            w.transitions[n].resize(w.sites.size(), w.sites.size() * probe_count);
            w.transitions[n].setFromTriplets(entries.begin(), entries.end());
        }
    }
    return {std::move(w), std::move(transformed), std::move(mapping)};
}
} // namespace
template <class Scalar>
static std::pair<Series, Series>
ground_recursion_impl(const std::vector<Real> &diagonal, const Eigen::SparseMatrix<Scalar> &v,
                      const Eigen::SparseMatrix<Scalar> &q, std::size_t order, bool observable,
                      bool require_ground = true) {
    using State = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    int d = diagonal.size();
    Real diagonal_scale = 0;
    for (Real value : diagonal)
        diagonal_scale = std::max(diagonal_scale, std::abs(value));
    Series e(order), o(order);
    std::vector<State> psi(order + 1, State::Zero(d));
    ground_orders(
        psi, e.c, [&](const State &x) -> State { return v * x; },
        [](Scalar x) { return checked_real(x, "ground-state energy"); },
        [](State &rhs, Real e, const State &x) { rhs -= e * x; },
        [&](std::size_t, const State &rhs, State &next) {
            for (int i = 1; i < d; ++i) {
                if (std::abs(diagonal[i]) <= 1e-14L * diagonal_scale ||
                    (require_ground && diagonal[i] < 0)) {
                    if (std::abs(rhs[i]) > 1e-14L * rhs.norm())
                        throw std::runtime_error("reference state is degenerate or unstable in a "
                                                 "reachable configuration");
                } else
                    next[i] = -rhs[i] / diagonal[i];
            }
        });
    if (observable) {
        Series norm(order), numerator(order);
        std::vector<State> applied;
        for (const auto &x : psi)
            applied.push_back(q * x);
        for (std::size_t n = 0; n <= order; ++n) {
            // A single long dot product can lose the response before division
            // by the norm. Keep Eigen's conjugating dot on short contiguous
            // pieces and compensate across both states and perturbative orders.
            Scalar overlap = 0, value = 0, overlap_error = 0, value_error = 0;
            constexpr int block = 32;
            for (std::size_t k = 0; k <= n; ++k) {
                for (int i = 0; i < d; i += block) {
                    const int count = std::min(block, d - i);
                    const auto left = psi[k].segment(i, count);
                    detail::add_compensated(overlap, overlap_error,
                                            left.dot(psi[n - k].segment(i, count)));
                    detail::add_compensated(value, value_error,
                                            left.dot(applied[n - k].segment(i, count)));
                }
            }
            norm.c[n] = checked_real(overlap + overlap_error, "wavefunction norm");
            numerator.c[n] = checked_real(value + value_error, "observable expectation");
        }
        o = numerator / norm;
        o.c[0] -= checked_real(q.coeff(0, 0), "reference observable");
    }
    return {e, o};
}
// A vacuum-only cut is already closed for the requested coefficients.
// Unreached rows stay zero. Keep the assembled scalar type and avoid
// making another sparse matrix to restrict or convert it.
template <class Scalar>
static Series projected_energy(const std::vector<Real> &diagonal,
                               const Eigen::SparseMatrix<Scalar> &v, std::size_t order,
                               std::size_t support_bytes) {
    detail::check_support(diagonal.size(), (order + 2) * sizeof(Scalar), support_bytes);
    return ground_recursion_impl<Scalar>(diagonal, v, {}, order, false).first;
}
Series projected_ground_energy(const std::vector<Real> &diagonal, const Sparse &v,
                               std::size_t order, std::size_t support_bytes) {
    return projected_energy(diagonal, v, order, support_bytes);
}
Series projected_ground_energy(const std::vector<Real> &diagonal, const Eigen::SparseMatrix<Real> &v,
                               std::size_t order, std::size_t support_bytes) {
    return projected_energy(diagonal, v, order, support_bytes);
}
// Energy alone needs only the cone of states that can still return to
// the vacuum. Reuse its component walk directly instead of copying V to a
// principal submatrix. Sources can have different return radii.
template <class Scalar>
static Series returning_energy(const std::vector<Real> &diagonal, const Sparse &v,
                               std::size_t order, const std::vector<int> &queue,
                               const std::vector<int> &distance) {
    using state = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    std::vector<int> local(diagonal.size(), -1);
    for (int i = 0; i < int(queue.size()); ++i)
        local[queue[i]] = i;
    std::vector<state> waves;
    waves.reserve(order + 1);
    for (std::size_t n = 0; n <= order; ++n) {
        auto radius = std::min(n, order - n);
        auto end = std::upper_bound(queue.begin(), queue.end(), radius,
                                    [&](auto r, int i) { return r < std::size_t(distance[i]); });
        waves.push_back(state::Zero(end - queue.begin()));
    }
    Series energy(order);
    std::size_t next = 0;
    ground_orders(
        waves, energy.c,
        [&](const state &x) -> state & {
            auto &y = waves[++next];
            for (int i = 0; i < x.size(); ++i)
                if (x[i] != Scalar{})
                    for (Sparse::InnerIterator e(v, queue[i]); e; ++e) {
                        int row = local[e.row()];
                        if (row >= 0 && row < y.size())
                            y[row] += bloch_detail::coefficient<Scalar>(e.value()) * x[i];
                    }
            return y;
        },
        [](Scalar e) { return checked_real(e, "ground-state energy"); },
        [](state &y, Real e, const state &x) {
            auto rows = std::min(x.size(), y.size());
            if (e != 0)
                y.head(rows) -= e * x.head(rows);
        },
        [&](std::size_t, const state &, state &y) {
            y[0] = 0;
            for (int i = 1; i < y.size(); ++i)
                y[i] = -y[i] / diagonal[queue[i]];
        });
    return energy;
}

static std::pair<Series, Series> ground_recursion(const std::vector<Real> &diagonal,
                                                  const Sparse &v, const Sparse &q,
                                                  std::size_t order, bool observable,
                                                  bool require_ground, bool sector_blocks,
                                                  std::size_t support_bytes, bool compact = false) {
    if (sector_blocks) {
        // The vacuum wavefunction has support only in its exact V component.
        // Both sides of <psi|Q|psi> lie there even when Q itself changes sectors.
        bool cone = compact && !observable && require_ground;
        bool real = true;
        std::vector<int> distance(diagonal.size(), -1);
        std::vector<int> queue{0};
        distance[0] = 0;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const int col = queue[head];
            for (Sparse::InnerIterator entry(v, col); entry; ++entry) {
                if (entry.value() == Complex{})
                    continue;
                auto &d = distance[entry.row()];
                if (d == -1) {
                    d = distance[col] + 1;
                    queue.push_back(entry.row());
                }
                // No transition can jump over a return layer.
                cone &= d + 1 >= distance[col];
                real &= entry.value().imag() == 0;
            }
        }
        if (cone) {
            Real scale = 0;
            for (int i : queue)
                scale = std::max(scale, std::abs(diagonal[i]));
            for (int i : queue)
                if (i && !(diagonal[i] > 1e-14L * scale))
                    cone = false;
            if (cone) {
                detail::check_support(queue.size(),
                                      (order + 2) * (real ? sizeof(Real) : sizeof(Complex)),
                                      support_bytes);
                return {real ? returning_energy<Real>(diagonal, v, order, queue, distance)
                             : returning_energy<Complex>(diagonal, v, order, queue, distance),
                        Series(order)};
            }
        }
        if (queue.size() < diagonal.size()) {
            std::sort(queue.begin(), queue.end());
            std::vector<int> local(diagonal.size(), -1);
            std::vector<Real> energy(queue.size());
            for (std::size_t i = 0; i < queue.size(); ++i) {
                local[queue[i]] = i;
                energy[i] = diagonal[queue[i]];
            }
            auto restrict_operator = [&](const Sparse &op) {
                if (op.size() == 0)
                    return Sparse{};
                std::vector<Eigen::Triplet<Complex>> entries;
                for (std::size_t col = 0; col < queue.size(); ++col)
                    for (Sparse::InnerIterator entry(op, queue[col]); entry; ++entry)
                        if (local[entry.row()] >= 0)
                            entries.emplace_back(local[entry.row()], col, entry.value());
                Sparse out(queue.size(), queue.size());
                out.setFromTriplets(entries.begin(), entries.end());
                return out;
            };
            return ground_recursion(energy, restrict_operator(v), restrict_operator(q), order,
                                    observable, require_ground, false, support_bytes);
        }
    }
    bool real = true;
    for (const auto *op : {&v, &q})
        for (int col = 0; col < op->outerSize(); ++col)
            for (Sparse::InnerIterator entry(*op, col); entry; ++entry)
                if (entry.value().imag() != 0)
                    real = false;
    // Use the actual vacuum component and scalar type after reduction.
    const auto columns = (order + 1) * (observable ? 2 : 1) + 1;
    detail::check_support(diagonal.size(), columns * (real ? sizeof(Real) : sizeof(Complex)),
                          support_bytes);
    if (real) {
        Eigen::SparseMatrix<Real> rv = v.real(), rq = q.real();
        return ground_recursion_impl<Real>(diagonal, rv, rq, order, observable, require_ground);
    }
    return ground_recursion_impl<Complex>(diagonal, v, q, order, observable, require_ground);
}
// Order-by-order unitary block diagonalization of the low excitation sectors.
// The generator uses actual energy differences and is additive on disconnected
// supports. Unlike single-subspace projection, it also dresses the vacuum in the
// same tensor-product convention as the one-particle basis.
static std::vector<Matrix> effective_block(const std::vector<Real> &energy, const Matrix &v,
                                           const std::vector<int> &number, std::size_t order) {
    int d = energy.size();
    std::vector<Matrix> h(order + 1, Matrix::Zero(d, d));
    for (int i = 0; i < d; ++i)
        h[0](i, i) = energy[i];
    if (order)
        h[1] = v;
    for (std::size_t n = 1; n <= order; ++n) {
        Matrix generator = Matrix::Zero(d, d);
        Real scale = h[n].norm();
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                if (number[i] != number[j] && std::abs(h[n](i, j)) > 1e-14L * scale) {
                    Real denominator = energy[i] - energy[j];
                    if (std::abs(denominator) <=
                        1e-13L * std::max(std::abs(energy[i]), std::abs(energy[j]))) {
                        // Resonant higher-particle states may remain coupled. Only the
                        // vacuum and one-particle sectors are required to decouple.
                        if (number[i] <= 1 || number[j] <= 1)
                            throw std::runtime_error(
                                "resonance involving the vacuum or one-particle sector: this "
                                "reference requires a different excitation block");
                        continue;
                    }
                    generator(i, j) = h[n](i, j) / denominator;
                }
        if (generator.norm() == 0)
            continue;
        Sparse sparse_generator = generator.sparseView(0, 0);
        bool sparse_commutator = sparse_generator.nonZeros() < Eigen::Index(d) * d / 3;
        auto previous = h;
        for (std::size_t m = 0; m + n <= order; ++m) {
            if (previous[m].squaredNorm() == 0)
                continue;
            Matrix nested = previous[m];
            Real factorial = 1;
            for (std::size_t k = 1; m + k * n <= order; ++k) {
                if (sparse_commutator)
                    nested = Matrix(sparse_generator * nested - nested * sparse_generator);
                else
                    nested = Matrix(generator * nested - nested * generator);
                factorial *= k;
                h[m + k * n] += nested / factorial;
            }
        }
    }
    for (std::size_t n = 1; n <= order; ++n)
        for (int i = 0; i < d; ++i)
            if (number[i] <= 1)
                for (int j = 0; j < d; ++j)
                    if (number[i] != number[j] && std::abs(h[n](i, j)) > 1e-9L * (1 + h[n].norm()))
                        throw std::runtime_error("effective Hamiltonian failed to isolate the "
                                                 "requested excitation sectors");
    for (std::size_t n = 1; n <= order; ++n)
        if ((h[n] - h[n].adjoint()).norm() > 1e-9L * (1 + h[n].norm()))
            throw std::runtime_error("effective Hamiltonian lost Hermiticity");
    return h;
}
HoppingMethod hopping_method(const Prepared &p, const Limits &limits) {
    if (!limits.parity_bloch)
        return HoppingMethod::unitary;
    if (limits.projective_bloch)
        return HoppingMethod::projective;
    // A unitary solve and a Bloch solve can rotate the one-particle space
    // differently. Never choose between them inside a cluster or component.
    // Without sector splitting the component also contains the vacuum.
    if (!limits.sector_blocks)
        return HoppingMethod::unitary;
    for (const auto &term : p.terms)
        if (!particle_conservation(p, term).parity)
            return HoppingMethod::unitary;
    return HoppingMethod::parity_bloch;
}

template <class Layout>
static std::vector<Matrix>
effective_hopping(const Layout &basis, const std::vector<Real> &energy, const Sparse &v,
                  const Series &ground_energy, std::size_t order, const Limits &limits,
                  HoppingMethod method, const std::vector<product_id> *states = nullptr,
                  site_steps *steps = nullptr) {
    if (method == HoppingMethod::none)
        throw std::logic_error("missing one-particle hopping method");
    const bool bloch = method != HoppingMethod::unitary;
    const int d = energy.size(), sites = basis.sites.size();
    std::vector<int> number(d), parent;
    const bool reuse = steps && limits.sector_blocks && steps->components.size() == energy.size();
    if (reuse) {
        parent.swap(steps->components);
        steps->reused = true;
    } else {
        parent.resize(d);
        std::iota(parent.begin(), parent.end(), 0);
    }
    auto root = [&](int i) { return detail::component_root(parent, i); };
    std::vector<int> single(sites, -1);
    for (int i = 0; i < d; ++i) {
        const product_id state = states ? (*states)[i] : i;
        if (steps && basis.binary) {
            number[i] = std::popcount(static_cast<std::uint64_t>(state));
            if (number[i] == 1)
                single[std::countr_zero(static_cast<std::uint64_t>(state))] = i;
            continue;
        }
        for (int site = 0; site < sites; ++site) {
            number[i] += basis.digit(state, site);
            if (state == basis.strides[site])
                single[site] = i;
        }
    }
    for (int i : single)
        if (i < 0)
            throw std::logic_error("restricted basis omitted a one-particle state");
    if (!limits.sector_blocks) {
        std::fill(parent.begin(), parent.end(), 0);
    } else if (!reuse) {
        // Exact graph components of V are invariant under all BCH commutators.
        // No numerical threshold: even a tiny allowed transition joins blocks.
        for (int col = 0; col < v.outerSize(); ++col)
            for (Sparse::InnerIterator entry(v, col); entry; ++entry)
                if (entry.value() != Complex{})
                    detail::join_transition(parent, entry.row(), col);
    }
    std::set<int> needed;
    for (int site = 0; site < sites; ++site)
        needed.insert(root(single[site]));
    std::map<int, std::vector<int>> components;
    for (int i = 0; i < d; ++i)
        if (needed.contains(root(i)))
            components[root(i)].push_back(i);
    std::vector<Matrix> hopping(order + 1, Matrix::Zero(sites, sites));
    for (const auto &[label, indices] : components) {
        const int size = indices.size();
        std::vector<Real> diagonal(size);
        std::vector<int> counts(size), local(d, -1);
        for (int i = 0; i < size; ++i) {
            local[indices[i]] = i;
            diagonal[i] = energy[indices[i]];
            counts[i] = number[indices[i]];
        }
        const bloch_detail::Operator perturbation{v, indices, local, steps};
        if (steps && steps->exclude && bloch && limits.sector_blocks) {
            bool skip = true;
            for (int i = 0; i < sites; ++i) {
                if (local[single[i]] < 0)
                    continue;
                if (!(steps->exclude & (1u << i))) {
                    skip = false;
                    break;
                }
                Real e = energy[single[i]];
                for (int j : indices)
                    if (number[j] != 1 && std::abs(e - energy[j]) <=
                                              1e-13L * std::max(std::abs(e), std::abs(energy[j]))) {
                        skip = false;
                        break;
                    }
            }
            if (skip) {
                ++steps->omitted;
                continue;
            }
        }
        std::vector<Matrix> h;
        if (bloch) {
            // The projective overlap correction vanishes in an odd block.
            const bool odd_block = std::all_of(counts.begin(), counts.end(),
                                               [](int n) { return n % 2 != 0; });
            if (!odd_block && method == HoppingMethod::parity_bloch)
                throw std::logic_error("parity Bloch requires an invariant odd component");
            h = finite_bloch_block(diagonal, perturbation, counts, order, limits.compact_states,
                                   !odd_block);
        } else {
            // Only the full unitary comparison requires a dense component.
            local_detail::square_workspace(size, (2 * (order + 1) + 8) * sizeof(Complex),
                                           limits.dense_bytes_per_worker(), "unitary hopping");
            Matrix block = Matrix::Zero(size, size);
            for (int col = 0; col < size; ++col)
                perturbation.column(col, [&](int row, Complex value) { block(row, col) = value; });
            h = effective_block(diagonal, block, counts, order);
        }
        std::vector<int> retained_index(size, -1);
        int retained_count = 0;
        for (int i = 0; i < size; ++i)
            if (counts[i] == 1)
                retained_index[i] = retained_count++;
        for (int i = 0; i < sites; ++i)
            for (int j = 0; j < sites; ++j) {
                int a = local[single[i]], b = local[single[j]];
                if (a < 0 || b < 0)
                    continue;
                for (std::size_t n = 1; n <= order; ++n)
                    hopping[n](i, j) =
                        bloch ? h[n](retained_index[a], retained_index[b]) : h[n](a, b);
            }
    }
    // The independently dressed vacuum is the same scalar in every component.
    for (std::size_t n = 1; n <= order; ++n)
        for (int i = 0; i < sites; ++i)
            hopping[n](i, i) -= ground_energy.c[n];
    return hopping;
}
std::pair<Series, Series> finite_ground(const std::vector<Real> &diagonal, const Sparse &v,
                                        const Sparse &q, std::size_t order, bool observable,
                                        bool sector_blocks, std::size_t support_bytes,
                                        bool compact) {
    return ground_recursion(diagonal, v, q, order, observable, true, sector_blocks, support_bytes,
                            compact);
}
std::vector<Matrix> finite_hopping(const Basis &basis, const std::vector<Real> &diagonal,
                                   const Sparse &v, const Series &energy, std::size_t order,
                                   const Limits &limits, HoppingMethod method) {
    return effective_hopping(basis, diagonal, v, energy, order, limits, method);
}
std::vector<Matrix> finite_hopping_restricted(const product_layout &basis,
                                              const std::vector<product_id> &states,
                                              const std::vector<Real> &diagonal, const Sparse &v,
                                              const Series &energy, std::size_t order,
                                              const Limits &limits, HoppingMethod method,
                                              site_steps *steps) {
    return effective_hopping(basis, diagonal, v, energy, order, limits, method, &states, steps);
}
using detail::ExactDyadic;
std::optional<Real> affine_reference_observable(const Model &m, const Observable &q,
                                                 const Reference &reference) {
    if (!q.enabled || q.onsite.size() != m.atoms.size() || q.bonds.size() != m.bonds.size())
        return std::nullopt;
    for (const auto &op : q.bonds)
        for (int i = 0; i < op.size(); ++i)
            if (op.data()[i] != Complex{})
                return std::nullopt;
    std::vector<std::pair<ExactDyadic, ExactDyadic>> components;
    Real pivot_h = 0;
    std::size_t pivot = 0;
    for (std::size_t a = 0; a < m.atoms.size(); ++a) {
        const Matrix h = reference.high_field_onsite(m, a);
        const Matrix &op = q.onsite[a];
        if (op.rows() != h.rows() || op.cols() != h.cols() ||
            !h.allFinite() || !op.allFinite())
            return std::nullopt;
        for (int row = 0; row < h.rows(); ++row)
            for (int col = 0; col < h.cols(); ++col)
                if (h(row, col) != std::conj(h(col, row)) ||
                    op(row, col) != std::conj(op(col, row)))
                    return std::nullopt;
        for (int row = 0; row < h.rows(); ++row) {
            if (h(row, row).imag() != 0 || op(row, row).imag() != 0)
                return std::nullopt;
            for (int col = 0; col < h.cols(); ++col)
                for (int part = 0; part < 2; ++part) {
                    const auto component = [part](Complex z) { return part ? z.imag() : z.real(); };
                    const Real x = component(h(row, col)), y = component(op(row, col));
                    const Real x0 = row == col ? component(h(0, 0)) : 0;
                    const Real y0 = row == col ? component(op(0, 0)) : 0;
                    if (!std::isfinite(x - x0) || !std::isfinite(y - y0))
                        return std::nullopt;
                    if (std::abs(x - x0) > std::abs(pivot_h)) {
                        pivot_h = x - x0;
                        pivot = components.size();
                    }
                    // Subtract and multiply represented dyadics exactly. Rounded
                    // differences/products can conceal one-ULP nonaffinity.
                    components.emplace_back(ExactDyadic(x) - ExactDyadic(x0),
                                            ExactDyadic(y) - ExactDyadic(y0));
                }
        }
    }
    if (pivot_h == 0)
        return std::nullopt;
    const auto &[exact_h, exact_q] = components[pivot];
    for (const auto &[x, y] : components)
        if (!(y * exact_h == x * exact_q))
            return std::nullopt;
    boost::multiprecision::cpp_rational ratio(exact_q.mantissa);
    ratio /= exact_h.mantissa;
    const int shift = exact_q.exponent - exact_h.exponent;
    if (shift >= 0)
        ratio *= boost::multiprecision::cpp_int(1) << shift;
    else
        ratio /= boost::multiprecision::cpp_int(1) << -shift;
    const Real factor = ratio.convert_to<Real>();
    if (!std::isfinite(factor) || (exact_q.mantissa != 0 && !std::isnormal(factor)))
        return std::nullopt;
    return factor;
}
Real reference_observable_coefficient(Real factor, std::size_t order, Real energy) {
    if (!std::isfinite(factor) || !std::isfinite(energy))
        throw std::runtime_error("nonfinite reference-observable coefficient input");
    if (order == 1 || factor == 0 || energy == 0)
        return 0;
    int factor_exponent = 0, energy_exponent = 0;
    const Real a = std::frexp(factor, &factor_exponent);
    const Real e = std::frexp(energy, &energy_exponent);
    const Real value = std::ldexp(a * e * (1 - Real(order)), factor_exponent + energy_exponent);
    if (!std::isfinite(value))
        throw std::runtime_error("reference-observable coefficient overflow");
    return value;
}
// Eligibility for the path bound, independent of how the full physical
// reference will be screened on the induced supports.
bool bounded_vacuum_supported(const Model &m, const Reference &ref) {
    ref.has_auxiliary_field();
    if (ref.kind == Reference::Kind::HighField) {
        // Only the reference fields enter H0. No sign condition on the
        // physical exchanges or Zeeman terms is needed for this product gap.
        if (ref.fields.size() != m.atoms.size() || !ref.axes.empty())
            return false;
        for (std::size_t a = 0; a < m.atoms.size(); ++a) {
            const auto &h = ref.fields[a];
            if (m.atoms[a].onsite.size() || !h.allFinite() || h.isZero(0) ||
                !std::isfinite(h.stableNorm()))
                return false;
        }
        return true;
    }
    if (ref.kind != Reference::Kind::Ising || !ref.fields.empty() ||
        ref.axes.size() != m.atoms.size())
        return false;
    for (std::size_t a = 0; a < m.atoms.size(); ++a) {
        const auto &n = ref.axes[a];
        const auto &site = m.atoms[a];
        if (site.onsite.size() || !n.allFinite() || std::abs(n.norm() - 1) > 1e-10L)
            return false;
    }
    // This establishes the path bound only. Signed costs must pass the
    // full-multiplet vacuum screen separately on every evaluated support.
    return true;
}

// Each bilinear insertion changes S-m by at most one on each end. Only
// the index dimensions shrink. In particular the ladder amplitudes and
// all diagonal costs still use the physical spin at each basis site.
Prepared bounded_spin_sites(const Model &m, const Reference &reference, std::size_t order,
                            bool excitations, Model &indexing) {
    m.validate_site_input();
    if (order > 23)
        throw std::invalid_argument("induced-site order limit is 23");
    const bool ising = reference.kind == Reference::Kind::Ising;
    if (!bounded_vacuum_supported(m, reference) || (!ising && excitations)) {
        if (!ising)
            throw std::invalid_argument("site_level_bound with reference_fields needs an energy-only "
                                        "Zeeman and bilinear spin model with nonzero reference fields");
        throw std::invalid_argument("site_level_bound requires bilinear Ising exchange "
                                    "without onsite matrices");
    }
    if (excitations) {
        // Keep the existing, stricter one-particle proof.
        int axis = 0;
        while (axis < 3 && reference.axes.front() != Vec3::Unit(axis))
            ++axis;
        if (m.atoms.size() != 1 || axis == 3 || m.field != Vec3::Zero() || m.atoms[0].field ||
            reference.has_auxiliary_field())
            throw std::invalid_argument("one-particle site_level_bound needs one site, a positive "
                                        "Cartesian axis and zero field");
        for (const auto &b : m.bonds) {
            if (b.exchange(axis, axis) > 0)
                throw std::invalid_argument("one-particle site_level_bound needs nonpositive "
                                            "longitudinal bonds");
            for (int k = 0; k < 3; ++k)
                if (k != axis && (b.exchange(axis, k) != 0 || b.exchange(k, axis) != 0))
                    throw std::invalid_argument("one-particle site_level_bound forbids mixed exchange");
        }
    }
    indexing = m;
    Prepared p;
    p.model = &indexing;
    p.ising = ising;
    std::vector<std::array<Matrix, 3>> local;
    for (int a = 0; a < int(m.atoms.size()); ++a) {
        const int twice = m.atoms[a].twice_spin;
        const int cap = site_level_cap(twice, order, excitations);
        const int d = cap + 1;
        indexing.atoms[a].twice_spin = cap;
        p.physical_twice_spin.push_back(twice);
        p.full_ferromagnetic_twice_spin = std::max(p.full_ferromagnetic_twice_spin, twice);
        auto &axes = p.bounded_frames.emplace_back();
        const Real gap = ising ? 0 : reference.fields[a].stableNorm();
        if (ising)
            axes.col(2) = reference.axes[a].normalized();
        else
            axes.col(2) = reference.fields[a] / gap;
        Eigen::Index pivot;
        axes.col(2).cwiseAbs().maxCoeff(&pivot);
        const Vec3 trial = Vec3::Unit((pivot + 1) % 3);
        axes.col(1) = axes.col(2).cross(trial).normalized();
        axes.col(0) = axes.col(1).cross(axes.col(2));
        auto &spin = local.emplace_back(spin_matrices(twice, cap));
        auto &original = p.spins.emplace_back();
        for (int k = 0; k < 3; ++k)
            original[k] = axes(k, 0)*spin[0] + axes(k, 1)*spin[1] + axes(k, 2)*spin[2];
        const Vec3 field = axes.transpose() * m.atoms[a].spin_field(m.field, m.mu_b);
        Matrix h = -field[0]*spin[0] - field[1]*spin[1] - field[2]*spin[2];
        Matrix v;
        if (ising) {
            const Real counter = reference.auxiliary_field.empty() ? 0 : reference.auxiliary_field[a];
            p.longitudinal_fields.push_back(field[2] + counter);
            v = reference.split_ising_onsite(h, a, twice);
        } else {
            // H0 is the independent field. Keep all of the physical Zeeman
            // energy minus H0 in V, including diagonal matrix elements.
            v = h + gap * spin[2];
            h = -gap * spin[2];
        }
        if (!v.isZero(0))
            p.terms.push_back({-1, {{Cell{}, a}}, std::move(v), Matrix::Zero(d, d)});
        p.background_energy += checked_real(h(0, 0), "reference energy");
        p.onsite.push_back(std::move(h));
        p.q_onsite.push_back(Matrix::Zero(d, d));
    }
    for (int i = 0; i < int(m.bonds.size()); ++i) {
        const auto &b = m.bonds[i];
        const Tensor j = p.bounded_frames[b.a].transpose() * b.exchange * p.bounded_frames[b.b];
        Matrix h = exchange_matrix(local[b.a], local[b.b], j);
        p.bond_h.push_back(h);
        p.q_bonds.push_back(Matrix::Zero(h.rows(), h.cols()));
        p.diagonal_links.push_back(ising && j(2, 2) != 0);
        if (ising)
            p.longitudinal_exchange.push_back(j(2, 2));
        if (ising) {
            p.background_energy += checked_real(h(0, 0), "reference energy");
            h.diagonal().setZero();
        }
        if (!h.isZero(0))
            p.terms.push_back({i, {{Cell{}, b.a}, {b.displacement, b.b}}, h,
                               Matrix::Zero(h.rows(), h.cols())});
    }
    return p;
}

// The finite site Hamiltonian is the compression to the vacuum on every
// exterior site. Move each one-end matrix element with its other end in
// the vacuum into the translation-invariant onsite term. Subtract the
// same operator tensored with the spectator identity on the bond.
Real center_site_perturbation(Prepared &p) {
    // Only rewrite V. The onsite and bond matrices used to construct the
    // reference energies and verify the physical symmetry remain intact.
    Real first = 0;
    std::vector<Matrix> local;
    for (const auto &h : p.onsite)
        local.push_back(Matrix::Zero(h.rows(), h.cols()));
    for (auto &term : p.terms) {
        auto &v = term.h;
        const Complex constant = v(0, 0);
        first += checked_real(constant, "perturbation vacuum expectation");
        v.diagonal().array() -= constant;
        if (term.sites.size() == 1) {
            local[term.sites[0].basis] += v;
            continue;
        }
        const int a = term.sites[0].basis, b = term.sites[1].basis;
        const int da = p.onsite[a].rows(), db = p.onsite[b].rows();
        auto move_one_end = [&](int site, int d, int stride, int count, int step) {
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j) {
                    const Complex x = v(i * stride, j * stride);
                    if (x == Complex{})
                        continue;
                    local[site](i, j) += x;
                    for (int k = 0; k < count; ++k) {
                        const int row = k * step + i * stride, col = k * step + j * stride;
                        v(row, col) -= x;
                    }
                }
        };
        move_one_end(a, da, 1, db, da);
        move_one_end(b, db, da, da, 1);
    }
    std::erase_if(p.terms, [](const Term &term) { return term.sites.size() == 1; });
    for (int a = 0; a < int(local.size()); ++a) {
        if (!local[a].isZero(0))
            p.terms.push_back({-1, {{Cell{}, a}}, std::move(local[a]),
                               Matrix::Zero(p.onsite[a].rows(), p.onsite[a].rows())});
    }
    return first;
}

static bool observable_extends_support(const Prepared &p) {
    if (!p.has_observable)
        return false;
    // Test the actual local-frame matrices, including g tensors and weights.
    // An off-diagonal insertion can close a path on one extra site.
    // A diagonal counterterm preserves the local level at every site.
    for (const auto *operators : {&p.q_onsite, &p.q_bonds})
        for (const auto &op : *operators)
            for (int i = 0; i < op.rows(); ++i)
                for (int j = 0; j < op.cols(); ++j)
                    if (i != j && op(i, j) != Complex{})
                        return true;
    return false;
}

Prepared site_inventory(const Prepared &p) {
    Prepared inventory;
    inventory.model = p.model;
    inventory.ising = p.ising;
    for (std::size_t a = 0; a < p.model->atoms.size(); ++a) {
        const int d = p.model->atoms[a].twice_spin + 1;
        inventory.terms.push_back(
            {-1, {{Cell{}, int(a)}}, Matrix::Identity(d, d), Matrix::Zero(d, d)});
    }
    inventory.diagonal_links.assign(p.model->bonds.size(), true);
    return inventory;
}

// The same induced-site kernels handle ordinary and bounded measurements.
// Only the construction of H and Q differs. In particular Q is never a
// perturbation vertex and is not changed by center_site_perturbation.
GroundResult bounded_site_expectation(const Model &m, const SiteProbe &probe, const Reference &ref,
                                      std::size_t order, Limits limits, Progress progress) {
    if (!limits.site_clusters || !limits.site_graphs || !limits.compact_states ||
        !limits.reference_certificate || limits.abstract_graphs || ref.kind != Reference::Kind::Ising)
        throw std::invalid_argument("site_level_bound needs certified compact Ising site graphs");
    limits.site_level_bound = limits.require_site_certificate = true;
    Model indexing;
    auto p = bounded_spin_sites(m, ref, order, false, indexing);
    probe.apply(p);
    const Real first = center_site_perturbation(p);
    auto result = induced_site_graphs(p, site_inventory(p), order, limits, false, false, progress);
    if (order)
        result.energy.c[1] += first;
    return result;
}

GroundResult zero_temperature(const Model &m, const Observable &q, const Reference &reference,
                              std::size_t order, Limits limits, bool excitations, Progress progress,
                              const std::vector<Observable> &probes, const ExcitationSpace &space) {
    auto started = Clock::now();
    if (limits.use_symmetry && !limits.symmetry && !probes.empty())
        limits.symmetry = std::make_shared<SymmetryRequest>();
    auto resolved = resolve_excitation_space(m, space);
    bool multiple_levels =
        std::any_of(resolved.levels.begin(), resolved.levels.end(),
                    [](const auto &levels) { return levels != std::vector<int>{1}; });
    const bool ising = reference.kind == Reference::Kind::Ising;
    const bool vacuum = !excitations && !multiple_levels && probes.empty() && !q.enabled &&
                        q.onsite.empty() && q.bonds.empty();
    const bool automatic = ising && limits.automatic_ising_sites && !limits.site_clusters &&
                           !multiple_levels && probes.empty() && !reference.has_auxiliary_field() &&
                           (vacuum || excitations);
    if (ising ? limits.automatic_ising_sites &&
                    prefer_ising_sites(order, vacuum, !multiple_levels && probes.empty())
              : vacuum && !reference.fields.empty() && limits.automatic_reference_field_sites)
        limits.site_clusters = true;
    // Reject impossible orders before allocating series or forming n + 1.
    // Even an onsite perturbation needs floor(n/2) sites in the vacuum bound.
    if (limits.site_clusters && order / 2 > max_induced_sites)
        throw std::invalid_argument("onsite support exceeds the induced-site limit of " +
                                    std::to_string(max_induced_sites));
    const bool auxiliary = reference.has_auxiliary_field();
    if (auxiliary && (!limits.site_clusters || multiple_levels || !probes.empty() ||
                      (!q.enabled && (!q.onsite.empty() || !q.bonds.empty()))))
        throw std::invalid_argument("auxiliary_field requires Ising sites with energy, "
                                    "an observable or level-one excitations");
    if (limits.abstract_graphs &&
        (!limits.site_graphs || !limits.site_clusters || multiple_levels || auxiliary ||
         (limits.use_symmetry && !probes.empty())))
        throw std::invalid_argument(
            "abstract_graphs requires site graphs, first-level excitations and unrotated probes");
    if (!limits.abstract_graphs && limits.site_clusters && !ising &&
        (!vacuum || reference.fields.empty()))
        throw std::invalid_argument("high-field sites require reference_fields and energy only");
    const bool strict = limits.require_site_certificate;
    // Native callers may already have a complete physical matrix. Test the
    // full matrix, including levels omitted from the finite-order index.
    if (ising && limits.site_clusters && !limits.abstract_graphs && q.enabled &&
        !excitations && !multiple_levels && probes.empty() &&
        (limits.site_level_bound || limits.automatic_site_levels)) {
        m.validate_site_input();
        if (use_site_probe(m, reference, order, limits)) {
            m.validate();
            q.validate(m);
            SiteProbe probe(m);
            bool ok = true;
            for (std::size_t i = 0; i < q.onsite.size(); ++i)
                ok &= probe.matrix(m, reference, order, false, i, q.onsite[i]);
            for (std::size_t i = 0; i < q.bonds.size(); ++i)
                ok &= probe.matrix(m, reference, order, true, i, q.bonds[i]);
            if (ok) {
                check_site_preparation(m, order, true, limits.max_dense_workspace_bytes);
                try {
                    return bounded_site_expectation(m, probe, reference, order, limits, progress);
                } catch (const SiteCertificateFailure &) {
                    if (strict)
                        throw;
                }
            } else if (limits.site_level_bound)
                throw std::invalid_argument("site_level_bound needs a certified diagonal observable");
        }
        check_site_preparation(m, order, false, limits.max_dense_workspace_bytes);
    }
    if (vacuum && limits.automatic_site_levels && limits.site_clusters && limits.site_graphs &&
        !limits.site_level_bound && limits.compact_states && limits.reference_certificate &&
        std::any_of(m.atoms.begin(), m.atoms.end(), [order](const Atom &a) {
            return site_level_cap(a.twice_spin, order, false) < a.twice_spin;
        })) {
        m.validate_site_input();
        if (bounded_vacuum_supported(m, reference))
            limits.site_level_bound = limits.require_site_certificate = true;
    }
    if (limits.site_level_bound && (!limits.require_site_certificate || q.enabled ||
                                    !q.onsite.empty() || !q.bonds.empty()))
        throw std::invalid_argument(
            "site_level_bound needs require_site_certificate and a supported calculation");
    if (limits.require_site_certificate &&
        (!limits.site_clusters || !limits.site_graphs || !limits.compact_states ||
         !limits.reference_certificate || !probes.empty() || multiple_levels))
        throw std::invalid_argument(
            "require_site_certificate needs compact site graphs with reference_certificate "
            "enabled, level-1 excitations only and no dynamical probes");
    if (multiple_levels) {
        if (!limits.parity_bloch || !limits.projective_bloch)
            throw std::invalid_argument("selected local levels require the projective solver");
        // Ground/static observables retain their existing backend. The rooted
        // calculation shares each finite PCAT solve between hopping and probes.
        auto result = zero_temperature(m, q, reference, order, limits, false, progress);
        auto physical = prepare_zero_temperature(m, {}, reference);
        std::vector<Prepared> prepared;
        std::vector<std::string> names;
        for (const auto &probe : probes) {
            if (!probe.enabled)
                throw std::invalid_argument("dynamical probes must be enabled observables");
            prepared.push_back(prepare_zero_temperature(m, probe, reference));
            names.push_back(probe.name);
        }
        rooted_probe_response(physical, prepared, names, order, limits, result, resolved, true);
        result.phase_seconds["total"] = seconds_since(started);
        return result;
    }
    Model indexing;
    auto p = limits.site_level_bound ? bounded_spin_sites(m, reference, order, excitations, indexing)
                                     : prepare_zero_temperature(m, q, reference);
    const bool observable_extra = observable_extends_support(p);
    const Real first = limits.site_clusters ? center_site_perturbation(p) : 0;
    if (!p.ising && limits.reference_observable_identity)
        if (auto factor = affine_reference_observable(m, q, reference)) {
            // E(h,lambda)=h E(1,lambda/h), so <H0>_n=(1-n)E_n.
            // Offsets affect only Q0. Keep every dynamical request unchanged.
            limits.reference_observable_identity = false;
            auto result = zero_temperature(m, {}, reference, order, limits, excitations,
                                           progress, probes, space);
            result.has_observable = true;
            result.expectation = Series(order, p.background_observable);
            for (std::size_t n = 1; n <= order; ++n)
                result.expectation.c[n] = reference_observable_coefficient(*factor, n, result.energy.c[n]);
            result.observable_from_reference_energy = true;
            result.reference_observable_factor = *factor;
            result.phase_seconds["total"] = seconds_since(started);
            return result;
        }
    std::vector<Prepared> probe_data;
    bool bond_probes = false;
    for (const auto &probe : probes) {
        if (!probe.enabled)
            throw std::invalid_argument("dynamical probes must be enabled observables");
        for (const auto &bond : probe.bonds)
            bond_probes |= bond.squaredNorm() != 0;
        probe_data.push_back(prepare_zero_temperature(m, probe, reference));
    }
    if (!probes.empty()) {
        excitations = true;
        if (!limits.parity_bloch || !limits.projective_bloch)
            throw std::invalid_argument(
                "dynamical probes require the projective/Bloch excitation solver");
        if (bond_probes && !limits.abstract_graphs) {
            auto result = zero_temperature(m, q, reference, order, limits, true, progress);
            std::vector<std::string> names;
            for (const auto &probe : probes)
                names.push_back(probe.name);
            auto physical = prepare_zero_temperature(m, {}, reference);
            rooted_probe_response(physical, probe_data, names, order, limits, result);
            result.phase_seconds["total"] = seconds_since(started);
            return result;
        }
        // Response contractions need full waveoperators. Use geometric site
        // subtraction until graph-cache probe colors and response bounds exist.
        if (!limits.abstract_graphs)
            limits.site_graphs = false;
    }
    SymmetryInfo symmetry;
    if (limits.use_symmetry && !probes.empty()) {
        // Include any missing operator directions before building the Ising
        // spectator connectivity and finite-cluster response columns.
        std::vector<Prepared> extras;
        symmetry = symmetry_detail::spin_plan(p, limits, "ground", excitations, probe_data, {},
                                              false, false, &extras);
        for (auto &q : extras)
            probe_data.push_back(std::move(q));
    }
    const bool sites_mode = limits.site_clusters;
    Prepared inventory = sites_mode ? site_inventory(p) : p;
    Model response_connectivity;
    if (!probes.empty() && p.ising && !sites_mode) {
        // An external probe can join several perturbation components via
        // diagonal H0 bonds. Its conditional vacuum overlap is a product,
        // whose mixed coefficients require those otherwise disconnected sets.
        response_connectivity = m;
        for (std::size_t center = 0; center < m.atoms.size(); ++center) {
            bool active_probe = false;
            for (const auto &probe : probe_data)
                active_probe |= probe.q_onsite[center](1, 0) != Complex{};
            if (!active_probe)
                continue;
            std::set<Site> neighbors;
            for (std::size_t b = 0; b < m.bonds.size(); ++b) {
                if (p.bond_h[b].diagonal().squaredNorm() == 0)
                    continue;
                const auto &bond = m.bonds[b];
                if (bond.a == int(center))
                    neighbors.insert({bond.displacement, bond.b});
                if (bond.b == int(center))
                    neighbors.insert({Cell{} - bond.displacement, bond.a});
            }
            for (auto left = neighbors.begin(); left != neighbors.end(); ++left)
                for (auto right = std::next(left); right != neighbors.end(); ++right) {
                    Bond connection;
                    connection.a = left->basis;
                    connection.b = right->basis;
                    connection.displacement = right->cell - left->cell;
                    std::size_t existing = response_connectivity.bonds.size();
                    for (std::size_t b = 0; b < response_connectivity.bonds.size(); ++b) {
                        const auto &bond = response_connectivity.bonds[b];
                        if ((bond.a == connection.a && bond.b == connection.b &&
                             bond.displacement == connection.displacement) ||
                            (bond.a == connection.b && bond.b == connection.a &&
                             bond.displacement == Cell{} - connection.displacement)) {
                            existing = b;
                            break;
                        }
                    }
                    if (existing < response_connectivity.bonds.size())
                        inventory.diagonal_links[existing] = true;
                    else {
                        response_connectivity.bonds.push_back(connection);
                        inventory.diagonal_links.push_back(true);
                    }
                }
        }
        // This graph is only for enumeration; all physical operators and
        // denominators continue to use the original Prepared/model objects.
        inventory.model = &response_connectivity;
    }
    Limits enumeration_limits = limits;
    if (sites_mode)
        enumeration_limits.selection_rules = false;
    if (sites_mode && limits.site_graphs) {
        try {
            auto result =
                induced_site_graphs(p, inventory, order, limits, excitations, observable_extra,
                                    progress, nullptr, probe_data, automatic);
            for (std::size_t i = 0; i < probes.size(); ++i)
                result.transitions.at(i).name = probes[i].name;
            if (order)
                result.energy.c[1] += first;
            return result;
        } catch (const SiteCertificateFailure &) {
            if (strict || !limits.site_level_bound)
                throw;
            // A certificate on the smaller index is not a stability test.
            // Repeat with all physical levels and the ordinary full-screen fallback.
            limits.automatic_site_levels = limits.site_level_bound =
                limits.require_site_certificate = false;
            return zero_temperature(m, q, reference, order, limits, excitations, progress,
                                    probes, space);
        }
    }
    auto enumeration_started = Clock::now();
    GroundResult result;
    result.used_sites = sites_mode;
    if (excitations)
        result.hopping_method = hopping_method(p, limits);
    const auto bound = sites_mode
                           ? site_order(p, limits, order, excitations || observable_extra ? 2 : 0,
                                        excitations)
                           : SiteOrder{};
    result.site_onsite_bound = bound.onsite;
    result.site_support_limit = bound.limit;
    if (limits.use_symmetry) {
        if (probes.empty())
            symmetry = symmetry_detail::spin_plan(p, limits, "ground", excitations, probe_data);
        result.symmetry.candidates = symmetry.candidates;
        result.symmetry.operations = symmetry.operations.size();
        if (sites_mode)
            for (auto &operation : symmetry.operations) {
                operation.term_map = operation.basis_map;
                operation.term_shift = operation.basis_shift;
            }
    }
    const auto orbits = detail::HighFieldOrbits::plan(p, symmetry, limits, probe_data.size());
    auto clusters = enumerate_clusters(
        inventory, sites_mode ? bound.limit : order, enumeration_limits, progress, true,
        excitations, orbits ? &symmetry : nullptr, {}, {.stats = &result.enumeration});
    result.phase_seconds["enumeration"] = seconds_since(enumeration_started);
    result.energy = Series(order, p.background_energy);
    if (order)
        result.energy.c[1] += first;
    result.expectation = Series(order, p.background_observable);
    result.has_observable = q.enabled;
    for (const auto &probe : probes)
        result.transitions.push_back({probe.name, {}, {}});
    for (std::size_t j = 0; j < probes.size(); ++j)
        for (std::size_t a = 0; a < m.atoms.size(); ++a) {
            auto &coefficient = result.transitions[j].amplitudes[{int(a), int(a), {}}];
            coefficient.resize(order + 1);
            coefficient[0] = probe_data[j].q_onsite[a](1, 0);
        }
    result.clusters = orbits ? 0 : clusters.size();
    result.cluster_orbits = orbits ? clusters.size() : 0;
    if (excitations)
        for (std::size_t a = 0; a < m.atoms.size(); ++a) {
            Basis one(m, {{Cell{}, int(a)}}, limits);
            auto e = reference_energies(p, one);
            auto &c = result.hopping[{int(a), int(a), {}}];
            c.resize(order + 1);
            c[0] = e[1];
        }
    KernelCache<std::pair<Series, Series>> ground_cache(limits.kernel_cache_bytes / 2);
    const auto excitation_bytes = limits.kernel_cache_bytes - limits.kernel_cache_bytes / 2;
    using GraphCache = spin_graph::Cache<FiniteResponse>;
    GraphCache graphs(p, limits, order, result.excitation_graphs,
                      excitations ? excitation_bytes : 0);
    if (graphs.enabled() && !p.ising)
        graphs.complete_onsite(std::vector<std::size_t>(m.atoms.size(), probe_data.size()));
    KernelCache<FiniteResponse> excitation_cache(graphs.enabled() ? 0 : excitation_bytes);
    auto identify = [&](std::size_t size, const Cluster &active, const std::vector<Site> &sites) {
        std::vector<LocalPairProbe> sources;
        for (const auto &probe : probe_data)
            for (auto site : sites)
                sources.push_back({{site}, &probe.q_onsite[site.basis]});
        return graphs.lookup(size, active, sites, sources);
    };
    std::optional<HighFieldGraphModel> high_field_graph;
    if (!sites_mode && limits.high_field_graphs && ground_cache.enabled() &&
        HighFieldGraphModel::eligible(p))
        high_field_graph.emplace(p);
    result.high_field_graphs = high_field_graph.has_value();
    auto ground_kernel = [&](const std::vector<Real> &diagonal, const Sparse &v, const Sparse &op,
                             bool observable, bool require_ground) {
        ScopedTiming timer(result.phase_seconds, "ground_kernels");
        KernelKey key;
        if (ground_cache.enabled()) {
            key = kernel_key(diagonal, v, op);
            key.push_back(observable);
            key.push_back(require_ground);
            if (auto saved = ground_cache.find(key))
                return *saved;
        }
        auto value = ground_recursion(diagonal, v, op, order, observable, require_ground,
                                      limits.sector_blocks, limits.support_bytes_per_worker());
        if (ground_cache.enabled())
            ground_cache.insert(std::move(key), value, 2 * (order + 1) * sizeof(Real));
        return value;
    };
    auto calculate_excitation = [&](const Basis &basis, const std::vector<Real> &diagonal,
                                    const Sparse &v, const Series &ground_energy) {
        FiniteResponse value;
        if (probes.empty())
            value.hopping = finite_hopping(basis, diagonal, v, ground_energy, order, limits,
                                           result.hopping_method);
        else {
            std::vector<Sparse> operators;
            for (const auto &probe : probe_data)
                for (auto site : basis.sites) {
                    std::vector<Eigen::Triplet<Complex>> entries;
                    add_embedded(entries, basis, {site}, probe.q_onsite[site.basis]);
                    Sparse op(basis.size, basis.size);
                    op.setFromTriplets(entries.begin(), entries.end());
                    operators.push_back(std::move(op));
                }
            value = finite_response(basis, diagonal, v, ground_energy, order, operators);
        }
        return value;
    };
    auto excitation_kernel = [&](const Basis &basis, const std::vector<Real> &diagonal,
                                 const Sparse &v, const Series &ground_energy) {
        ScopedTiming timer(result.phase_seconds, "excitation_kernels");
        KernelKey key;
        if (excitation_cache.enabled()) {
            key = kernel_key(diagonal, v, {}, basis.dims);
            for (const auto &probe : probe_data)
                for (auto site : basis.sites)
                    append_matrix(key, probe.q_onsite[site.basis]);
            if (auto saved = excitation_cache.find(key))
                return *saved;
        }
        auto value = calculate_excitation(basis, diagonal, v, ground_energy);
        if (excitation_cache.enabled())
            excitation_cache.insert(std::move(key), value,
                                    (order + 1) * basis.sites.size() * basis.sites.size() *
                                        (1 + probe_data.size()) * sizeof(Complex));
        return value;
    };
    auto accumulate = [&](WeightView view) {
        auto &[w, sites] = view;
        result.energy = result.energy + w.energy;
        result.expectation = result.expectation + w.observable;
        if (excitations && !w.hopping.empty())
            for (std::size_t n = 1; n <= order; ++n)
                for (int col = 0; col < w.hopping[n].outerSize(); ++col)
                    for (Sparse::InnerIterator entry(w.hopping[n], col); entry; ++entry) {
                        auto a = sites[entry.row()], b = sites[entry.col()];
                        auto &coeff = result.hopping[{a.basis, b.basis, b.cell - a.cell}];
                        if (coeff.empty())
                            coeff.resize(order + 1);
                        coeff[n] += entry.value();
                    }
        if (!w.transitions.empty())
            for (std::size_t n = 1; n <= order; ++n)
                for (int col = 0; col < w.transitions[n].outerSize(); ++col)
                    for (Sparse::InnerIterator entry(w.transitions[n], col); entry; ++entry) {
                        std::size_t probe = entry.col() / sites.size();
                        auto a = sites[entry.row()], b = sites[entry.col() % sites.size()];
                        if (probe >= probes.size())
                            continue;
                        auto &coefficient = result.transitions[probe]
                                                .amplitudes[{a.basis, b.basis, b.cell - a.cell}];
                        if (coefficient.empty())
                            coefficient.resize(order + 1);
                        coefficient[n] += entry.value();
                    }
    };

    // Site spans and any transformed matrices live through this synchronous
    // visit only. A mere permutation needs no matrix copies.
    auto visit_image = [&](WeightView view, std::size_t op, Cell shift, auto &&visit) {
        auto &[weight, sites] = view;
        if (!op || !excitations) {
            visit(view);
        } else if (orbits->relabel(op)) {
            std::vector<Site> image;
            image.reserve(sites.size());
            for (auto s : sites)
                image.push_back(inverse_transform_site(symmetry.operations[op], s, shift));
            visit(WeightView{weight, image});
        } else {
            auto image = transformed_weight(weight, sites, symmetry.operations[op], shift, order,
                                            probe_data.size());
            visit(WeightView{image.weight, image.weight.sites});
        }
    };
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    const bool parallel_ground = high_field_graph && limits.threads > 1;
    if (parallel_ground && limits.worker_batch_size > 65536)
        throw std::invalid_argument("worker_batch_size must be <=65536 (zero selects automatic)");
    const std::size_t batch_size = limits.worker_batch_size
                                       ? limits.worker_batch_size
                                       : std::size_t(std::max(16, 64 * limits.threads));
    if (parallel_ground) {
        result.worker_threads = limits.threads;
        result.cluster_batch_limit = batch_size;
    }
    struct GroundJob {
        const Cluster *cluster;
        std::vector<Site> sites;
        std::pair<Series, Series> value;
        FiniteResponse response;
        std::map<std::string, double> seconds;
        std::exception_ptr error;
    };
    std::vector<GroundJob> ground_jobs;
    std::unordered_map<KernelKey, std::size_t, KernelHash> ground_scheduled;
    std::vector<GraphCache::Use> scheduled_graphs;
    std::size_t ground_batch_begin = 0, ground_batch_end = 0;
    auto prepare_ground_batch = [&](std::size_t begin) {
        ScopedTiming scheduling(result.phase_seconds, "ground_graph_scheduling");
        ground_jobs.clear();
        ground_scheduled.clear();
        ground_batch_end = begin;
        while (ground_batch_end < clusters.size() && ground_batch_end < begin + batch_size &&
               clusters[ground_batch_end].size() == clusters[begin].size())
            ++ground_batch_end;
        ground_batch_begin = begin;
        scheduled_graphs.clear();
        if (graphs.enabled())
            scheduled_graphs.resize(ground_batch_end - begin);
        for (std::size_t index = begin; index < ground_batch_end; ++index) {
            const auto &cluster = clusters[index];
            if (limits.selection_rules && !can_contribute(p, cluster, order, excitations))
                continue;
            if (limits.use_symmetry && !orbits &&
                canonicalize_symmetry(inventory, cluster, symmetry).cluster != cluster)
                continue;
            auto sites = cluster_sites(p, cluster);
            auto key = excitations ? KernelKey{Real(index)} : (*high_field_graph)(cluster, sites);
            if (!excitations && ground_cache.peek(key))
                continue;
            // A scalar key cannot restore excitation endpoints. Schedule the
            // first occurrence of each fully labelled operator graph instead.
            if (graphs.enabled()) {
                auto &graph = scheduled_graphs[index - begin];
                graph = identify(cluster.size(), cluster, sites);
                if (graph.hit)
                    continue;
            }
            auto [at, added] = ground_scheduled.emplace(std::move(key), ground_jobs.size());
            if (added)
                ground_jobs.push_back(
                    {&cluster, std::move(sites), {Series(order), Series(order)}, {}, {}, {}});
        }
        scheduling.stop();
        result.worker_batches += !ground_jobs.empty();
        result.batched_kernels += ground_jobs.size();
        result.largest_worker_batch = std::max(result.largest_worker_batch, ground_jobs.size());
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(limits.threads)
#endif
        for (std::size_t index = 0; index < ground_jobs.size(); ++index) {
            auto &job = ground_jobs[index];
            try {
                ScopedTiming construction(job.seconds, "matrix_construction");
                Basis basis(m, job.sites, limits);
                auto diagonal = reference_energies(p, basis);
                auto v = sparse_cluster_operator(p, *job.cluster, basis);
                Sparse op;
                if (q.enabled)
                    op = sparse_support_observable(p, basis);
                construction.stop();
                ScopedTiming kernel(job.seconds, "ground_kernels");
                job.value =
                    finite_ground(diagonal, v, op, order, q.enabled, limits.sector_blocks, basis.support_bytes);
                kernel.stop();
                if (excitations) {
                    ScopedTiming response(job.seconds, "excitation_kernels");
                    job.response = calculate_excitation(basis, diagonal, v, job.value.first);
                }
            } catch (...) {
                job.error = std::current_exception();
            }
        }
        for (const auto &job : ground_jobs) {
            if (job.error)
                std::rethrow_exception(job.error);
            for (const auto &[phase, seconds] : job.seconds)
                result.phase_seconds[phase] += seconds;
        }
        // Results stay in this bounded batch until serial geometric traversal
        // admits them to the cache and subtracts smaller clusters. No worker
        // mutates the cache, weights, statistics or lattice accumulation.
    };
    // Bond observables can join disjoint perturbation components in the
    // high-field inventory. Only ordinary overlap permits connected subsets.
    const bool connected_children =
        orbits && std::none_of(p.diagonal_links.begin(), p.diagonal_links.end(),
                               [](bool link) { return link; });
    std::map<Cluster, const StoredWeight> weights;
    glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
    storage.clusters(clusters);
    auto retain = [&](const Cluster &c, StoredWeight w) {
        storage.key(weights, c);
        if (auto *owner = std::get_if<GroundWeight>(&w)) {
            storage.payload(owner->energy);
            storage.payload(owner->observable);
            storage.payload(owner->hopping);
            storage.payload(owner->sites);
            storage.payload(owner->transitions);
        } else
            storage.payload(std::get<GroundImage>(w).sites);
        weights.emplace(c, std::move(w));
    };
    for (std::size_t cluster_index = 0; cluster_index < clusters.size(); ++cluster_index) {
        if (parallel_ground && cluster_index == ground_batch_end)
            prepare_ground_batch(cluster_index);
        const auto &c = clusters[cluster_index];
        if (!sites_mode && limits.selection_rules && !can_contribute(p, c, order, excitations)) {
            if (orbits) {
                auto count = orbits->images(p, c, [](std::size_t) {});
                result.clusters += count;
                result.clusters_pruned += count;
                ++result.cluster_orbits_pruned;
            } else {
                retain(c, GroundWeight{Series(order), Series(order), {}, {}, {}});
                ++result.clusters_pruned;
            }
            continue;
        }
        if (limits.use_symmetry && !orbits) {
            auto representative = canonicalize_symmetry(inventory, c, symmetry);
            if (representative.cluster != c) {
                auto it = weights.find(representative.cluster);
                if (it == weights.end())
                    throw std::logic_error(
                        "symmetry representative missing from cluster enumeration");
                auto [original, original_sites] = weight_view(it->second);
                const auto &operation = symmetry.operations[representative.operation];
                auto [w, transformed, mapping] =
                    transformed_weight(original, original_sites, operation, representative.shift,
                                       order, probe_data.size());
                // Preserve the original accumulation order even when the
                // local matrices can subsequently be discarded.
                accumulate({w, w.sites});
                if (!original.hopping.empty() &&
                    same_response(original.hopping, w.hopping, mapping) &&
                    same_response(original.transitions, w.transitions, mapping)) {
                    retain(c, GroundImage{original, std::move(transformed)});
                    ++result.shared_response_weights;
                } else {
                    retain(c, std::move(w));
                }
                ++result.symmetry.clusters_reused;
                continue;
            }
        }
        ScopedTiming construction(result.phase_seconds, "matrix_construction");
        Basis basis(m, cluster_sites(inventory, c), limits);
        result.largest_cluster_states =
            std::max(result.largest_cluster_states, std::size_t(basis.size));
        KernelKey graph_key;
        const std::pair<Series, Series> *saved_ground = nullptr;
        const FiniteResponse *saved_response = nullptr;
        GraphCache::Use graph;
        if (parallel_ground && graphs.enabled())
            graph = std::move(scheduled_graphs[cluster_index - ground_batch_begin]);
        if (high_field_graph) {
            graph_key = (*high_field_graph)(c, basis.sites);
            saved_ground = ground_cache.find(graph_key);
            if (parallel_ground && !graph.hit && (!saved_ground || excitations)) {
                const auto key = excitations ? KernelKey{Real(cluster_index)} : graph_key;
                auto at = ground_scheduled.find(key);
                if (at == ground_scheduled.end())
                    throw std::logic_error("missing scheduled high-field finite kernel");
                if (!saved_ground) {
                    saved_ground = &ground_jobs[at->second].value;
                    ground_cache.insert(graph_key, *saved_ground, 2 * (order + 1) * sizeof(Real));
                }
                if (excitations)
                    saved_response = &ground_jobs[at->second].response;
            }
        }
        Cluster active = c;
        if (sites_mode) {
            active.clear();
            for (std::size_t t = 0; t < p.terms.size(); ++t) {
                const auto &term = p.terms[t];
                for (auto site : basis.sites)
                    if (site.basis == term.sites[0].basis) {
                        Cell origin = site.cell - term.sites[0].cell;
                        bool internal = true;
                        for (auto endpoint : term.sites) {
                            endpoint.cell = endpoint.cell + origin;
                            if (basis.index(endpoint) < 0)
                                internal = false;
                        }
                        if (internal)
                            active.push_back({int(t), origin});
                    }
            }
        }
        if (!parallel_ground && graphs.enabled())
            graph = identify(c.size(), active, basis.sites);
        std::vector<Real> diagonal;
        Sparse v, op;
        // Ising spectator corrections below always use this embedding.
        if (!saved_ground || (excitations && !saved_response && !graph.hit)) {
            diagonal = reference_energies(p, basis);
            v = sparse_cluster_operator(p, active, basis);
        }
        if (!saved_ground && q.enabled)
            op = sparse_support_observable(p, basis);
        construction.stop();
        std::pair<Series, Series> ground;
        if (saved_ground)
            ground = *saved_ground;
        else if (high_field_graph) {
            ScopedTiming timer(result.phase_seconds, "ground_kernels");
            ground =
                finite_ground(diagonal, v, op, order, q.enabled, limits.sector_blocks, basis.support_bytes);
            ground_cache.insert(std::move(graph_key), ground, 2 * (order + 1) * sizeof(Real));
        } else
            ground = ground_kernel(diagonal, v, op, q.enabled, true);
        auto &[energy, observable] = ground;
        GroundWeight w{energy, observable, {}, basis.sites, {}};
        std::vector<Matrix> dense_hopping, dense_transitions;
        if (excitations) {
            // A diagonal H0 bond can couple the active fluctuation to an external
            // spectator excitation. Its correction must be present even when no
            // perturbing term acts on the spectator, and must be subtracted in
            // larger clusters. Only its diagonal matrix element is nonzero.
            std::set<Site> output_sites(basis.sites.begin(), basis.sites.end());
            if (p.ising && !sites_mode)
                for (auto site : basis.sites)
                    for (std::size_t b = 0; b < m.bonds.size(); ++b)
                        if (p.bond_h[b].diagonal().norm() != 0) {
                            const auto &bond = m.bonds[b];
                            if (site.basis == bond.a)
                                output_sites.insert({site.cell + bond.displacement, bond.b});
                            if (site.basis == bond.b)
                                output_sites.insert({site.cell - bond.displacement, bond.a});
                        }
            w.sites.assign(output_sites.begin(), output_sites.end());
            auto output_index = [&](Site site) {
                return int(std::lower_bound(w.sites.begin(), w.sites.end(), site) -
                           w.sites.begin());
            };
            auto active = graph.hit        ? graph.restored()
                          : saved_response ? *saved_response
                                           : excitation_kernel(basis, diagonal, v, energy);
            graph.save(active);
            dense_hopping.assign(order + 1, Matrix::Zero(w.sites.size(), w.sites.size()));
            if (!probes.empty())
                dense_transitions.assign(
                    order + 1, Matrix::Zero(w.sites.size(), w.sites.size() * probe_data.size()));
            for (std::size_t i = 0; i < basis.sites.size(); ++i)
                for (std::size_t j = 0; j < basis.sites.size(); ++j)
                    for (std::size_t n = 1; n <= order; ++n)
                        dense_hopping[n](output_index(basis.sites[i]),
                                         output_index(basis.sites[j])) = active.hopping[n](i, j);
            if (!probes.empty())
                for (std::size_t j = 0; j < probe_data.size(); ++j)
                    for (std::size_t a = 0; a < basis.sites.size(); ++a)
                        for (std::size_t b = 0; b < basis.sites.size(); ++b)
                            for (std::size_t n = 1; n <= order; ++n)
                                dense_transitions[n](output_index(basis.sites[a]),
                                                     j * w.sites.size() +
                                                         output_index(basis.sites[b])) =
                                    active.transitions[n](a, j * basis.sites.size() + b);
            std::vector<Vector> vacuum;
            if (!probes.empty() && w.sites.size() > basis.sites.size())
                vacuum = finite_vacuum_state(diagonal, v, order);
            for (auto site : w.sites)
                if (basis.index(site) < 0) {
                    auto spectator_diagonal = reference_energies(p, basis, &site);
                    auto spectator =
                        ground_kernel(spectator_diagonal, v, Sparse{}, false, false).first;
                    int i = output_index(site);
                    for (std::size_t n = 1; n <= order; ++n)
                        dense_hopping[n](i, i) = spectator.c[n] - energy.c[n];
                    if (!probes.empty()) {
                        auto dressed = finite_vacuum_state(spectator_diagonal, v, order, false);
                        for (std::size_t n = 1; n <= order; ++n) {
                            Complex overlap = 0;
                            for (std::size_t k = 0; k <= n; ++k)
                                overlap += dressed[k].dot(vacuum[n - k]);
                            for (std::size_t j = 0; j < probe_data.size(); ++j)
                                dense_transitions[n](i, j * w.sites.size() + i) =
                                    probe_data[j].q_onsite[site.basis](1, 0) * overlap;
                        }
                    }
                }
        }
        ScopedTiming subtraction(result.phase_seconds, "subcluster_subtraction");
        auto subtract = [&](WeightView view, Cell shift) {
            auto &[sw, sites] = view;
            w.energy = w.energy - sw.energy;
            w.observable = w.observable - sw.observable;
            if (sw.hopping.empty() && sw.transitions.empty())
                return;
            std::vector<int> mapping;
            mapping.reserve(sites.size());
            for (auto site : sites) {
                site.cell = site.cell + shift;
                auto at = std::lower_bound(w.sites.begin(), w.sites.end(), site);
                if (at == w.sites.end() || *at != site)
                    throw std::logic_error("subcluster embedding mismatch");
                mapping.push_back(at - w.sites.begin());
            }
            if (excitations && !sw.hopping.empty()) {
                for (std::size_t n = 1; n <= order; ++n)
                    for (int col = 0; col < sw.hopping[n].outerSize(); ++col)
                        for (Sparse::InnerIterator entry(sw.hopping[n], col); entry; ++entry)
                            dense_hopping[n](mapping[entry.row()], mapping[entry.col()]) -=
                                entry.value();
            }
            if (!sw.transitions.empty()) {
                for (std::size_t n = 1; n <= order; ++n)
                    for (int col = 0; col < sw.transitions[n].outerSize(); ++col)
                        for (Sparse::InnerIterator entry(sw.transitions[n], col); entry; ++entry) {
                            auto probe = entry.col() / sites.size();
                            dense_transitions[n](mapping[entry.row()],
                                                 probe * w.sites.size() +
                                                     mapping[entry.col() % sites.size()]) -=
                                entry.value();
                        }
            }
        };
        // Retain mask order and every embedding, even for repeated children.
        const auto per_child =
            sizeof(Cluster) + sizeof(std::uint64_t) + sizeof(Instance) * c.size();
        auto children =
            connected_children
                ? local_detail::local_children(p, c, limits.dense_bytes_per_worker() / per_child)
                : proper_subsets(c);
        for (auto &sub : children) {
            auto canonical = canonicalize(inventory, std::move(sub));
            auto it = weights.find(canonical.terms);
            if (it != weights.end()) {
                subtract(weight_view(it->second), canonical.shift);
            } else if (orbits) {
                auto rep = canonicalize_symmetry(inventory, canonical.terms, symmetry);
                it = weights.find(rep.cluster);
                if (it == weights.end()) {
                    if (connected_children && !limits.selection_rules)
                        throw std::logic_error("connected child missing from high-field orbits");
                    continue; // forbidden or disconnected
                }
                visit_image(weight_view(it->second), rep.operation, rep.shift,
                            [&](WeightView child) { subtract(child, canonical.shift); });
            }
        }
        subtraction.stop();
        if (sites_mode) {
            // Use the same visit count for each Taylor prefix as for enumeration.
            const Real cancellation_tolerance = 1e-9L * (1 + v.norm());
            auto check_zero = [&](Real magnitude) {
                result.forbidden_weight_residual =
                    std::max(result.forbidden_weight_residual, magnitude);
                if (magnitude > cancellation_tolerance)
                    throw std::runtime_error("site-cluster forbidden-weight cancellation failed");
            };
            for (std::size_t n = 0; n <= order; ++n) {
                if (bound.sites(n) < c.size()) {
                    check_zero(std::abs(w.energy.c[n]));
                    w.energy.c[n] = 0;
                }
                if (bound.sites(n, observable_extra ? 2 : 0) < c.size()) {
                    check_zero(std::abs(w.observable.c[n]));
                    w.observable.c[n] = 0;
                }
                if (excitations && bound.sites(n, 2) < c.size()) {
                    check_zero(dense_hopping[n].norm());
                    dense_hopping[n].setZero();
                    if (!probes.empty()) {
                        check_zero(dense_transitions[n].norm());
                        dense_transitions[n].setZero();
                    }
                }
            }
        }
        if (excitations) {
            w.hopping.resize(order + 1);
            for (std::size_t n = 1; n <= order; ++n)
                w.hopping[n] = dense_hopping[n].sparseView(0, 0);
        }
        if (!probes.empty()) {
            w.transitions.resize(order + 1);
            for (std::size_t n = 1; n <= order; ++n)
                w.transitions[n] = dense_transitions[n].sparseView(0, 0);
        }
        if (orbits) {
            // A common translation cancels from both kinds of endpoint differences.
            auto count = orbits->images(p, c, [&](std::size_t op) {
                visit_image({w, w.sites}, op, {}, accumulate);
            });
            result.clusters += count;
            result.symmetry.clusters_reused += count - 1;
            // No larger connected cluster will request this final layer.
            if (c.size() == clusters.back().size())
                continue;
        } else {
            accumulate({w, w.sites});
        }
        retain(c, std::move(w));
    }
    result.cache = ground_cache.stats + excitation_cache.stats;
    symmetry_detail::reused(limits, "ground", result.symmetry.clusters_reused);
    result.phase_seconds["total"] = seconds_since(started);
    return result;
}
static Matrix hopping_matrix(const Model &m, const GroundResult &r, Vec3 k, Real lambda) {
    auto coeff = hopping_matrix_series(m, r, k);
    Matrix hk = coeff.back();
    for (int i = int(coeff.size()) - 2; i >= 0; --i)
        hk = lambda * hk + coeff[i];
    return hk;
}
std::vector<Real> excitation_bands(const Model &m, const GroundResult &r, Vec3 k, Real lambda) {
    Eigen::SelfAdjointEigenSolver<Matrix> es(hopping_matrix(m, r, k, lambda));
    if (es.info() != Eigen::Success)
        throw std::runtime_error("band eigensolver failed");
    return {es.eigenvalues().data(), es.eigenvalues().data() + es.eigenvalues().size()};
}
OneParticleSpectrum one_particle_spectrum(const Model &m, const GroundResult &r, Vec3 k,
                                          Real lambda) {
    if (r.transitions.empty())
        throw std::invalid_argument("no dynamical probe amplitudes were calculated");
    const std::size_t order = r.energy.order(), count = r.transitions.size();
    const int sites = r.normalization_sites ? r.normalization_sites : int(m.atoms.size());
    auto flavors = r.flavors.empty() ? excitation_flavors(m) : r.flavors;
    const int bands = flavors.size();
    std::vector<Matrix> f(order + 1, Matrix::Zero(bands, count));
    for (std::size_t j = 0; j < count; ++j)
        for (const auto &[key, coefficients] : r.transitions[j].amplitudes) {
            const auto &positions = r.transitions[j].positions;
            Vec3 center = positions.empty() ? m.atoms.at(key.b).position : positions.at(key.b);
            Vec3 displacement = center - m.atoms.at(flavors.at(key.a).basis).position;
            for (int a = 0; a < 3; ++a)
                displacement[a] += key.displacement[a];
            Complex phase =
                std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * k.dot(displacement)));
            for (std::size_t n = 0; n <= order; ++n)
                f[n](key.a, j) += phase * coefficients[n];
        }
    OneParticleSpectrum result;
    result.total_tensor_series.assign(order + 1, Matrix::Zero(count, count));
    for (std::size_t n = 0; n <= order; ++n)
        for (std::size_t a = 0; a <= n; ++a)
            result.total_tensor_series[n].noalias() += f[a].adjoint() * f[n - a] / Real(sites);
    Eigen::SelfAdjointEigenSolver<Matrix> es(hopping_matrix(m, r, k, lambda));
    if (es.info() != Eigen::Success)
        throw std::runtime_error("spectral-weight eigensolver failed");
    result.energies.assign(es.eigenvalues().data(), es.eigenvalues().data() + bands);
    Matrix evaluated = f.back();
    for (std::size_t n = order; n-- > 0;)
        evaluated = lambda * evaluated + f[n];
    Matrix amplitudes = es.eigenvectors().adjoint() * evaluated / std::sqrt(Real(sites));
    for (int band = 0; band < bands; ++band)
        result.band_tensors.push_back(amplitudes.row(band).adjoint() * amplitudes.row(band));
    return result;
}
} // namespace glc
