#include "support_workspace.hpp"
#include "glc/expansions.hpp"
#include "glc/timing.hpp"
#include "reference_diagonal.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace glc {
// Finite-lattice expansion with the infinite ordered reference outside each box.
// Every active site is flipped at least twice in a vacuum contribution. A
// connected set spanning w*h has at least w+h-1 sites, not w*h active sites.
GroundResult ising_rectangles(const Model &m, const Observable &q, const Reference &reference,
                              std::size_t order, Limits limits, Progress progress) {
    if (reference.has_auxiliary_field())
        throw std::invalid_argument("auxiliary_field does not support rectangles");
    if (limits.require_site_certificate || limits.site_level_bound)
        throw std::invalid_argument("require_site_certificate and site_level_bound need Ising sites");
    auto started = Clock::now();
    auto p = prepare_zero_temperature(m, q, reference);
    if (!p.ising || m.atoms.size() != 1 || m.atoms[0].twice_spin != 1 || m.dimension < 1 ||
        m.dimension > 2)
        throw std::invalid_argument(
            "finite rectangles require a one-site spin-half Ising reference in 1D or 2D");
    if (order > 24)
        throw std::invalid_argument(
            "finite rectangles support order <=24 with explicit state limits");
    for (std::size_t i = 0; i < m.bonds.size(); ++i) {
        const auto &bond = m.bonds[i];
        int length = 0;
        for (int d : bond.displacement)
            length += std::abs(d);
        if (length != 1 || bond.displacement[2] != 0 ||
            (m.dimension == 1 && bond.displacement[1] != 0))
            throw std::invalid_argument(
                "finite rectangles require nearest-neighbor Cartesian bonds");
        Matrix off = p.bond_h[i];
        off.diagonal().setZero();
        if (off.norm() != 0)
            throw std::invalid_argument("finite rectangles currently require diagonal Ising bonds "
                                        "and onsite perturbations");
        if (p.q_bonds[i].norm() != 0)
            throw std::invalid_argument(
                "finite rectangles currently support onsite observables only");
    }
    Matrix flip = p.onsite[0];
    flip.diagonal().setZero();
    const Matrix &local_q = p.q_onsite[0];
    Matrix q_off = local_q;
    q_off.diagonal().setZero();
    std::size_t span = (order + (q_off.norm() != 0 ? 1 : 0)) / 2;
    GroundResult result;
    result.energy = Series(order, p.background_energy);
    result.expectation = Series(order, p.background_observable);
    result.has_observable = q.enabled;
    if (flip.norm() == 0 || span == 0)
        return result;
    result.rectangle_order_cone = limits.rectangle_order_cone;
    using Weight = std::pair<Series, Series>;
    std::map<std::pair<int, int>, Weight> weights;
    for (int width = 1; width <= int(span); ++width)
        for (int height = 1; height <= int(span) - width + 1; ++height) {
            if (m.dimension == 1 && height != 1)
                continue;
            std::vector<Site> sites;
            for (int x = 0; x < width; ++x)
                for (int y = 0; y < height; ++y)
                    sites.push_back({{x, y, 0}, 0});
            Basis basis(m, sites, limits);
            // A sufficient full-spectrum certificate can avoid allocating
            // H0 on omitted states. Otherwise preserve the complete screen.
            ReferenceDiagonal reference_costs(p, basis);
            const bool certified = limits.reference_certificate && reference_costs.certified;
            detail::check_support(basis.size, sizeof(int) + (certified ? 0 : sizeof(Real)),
                                  basis.support_bytes);
            std::vector<Real> full_diagonal;
            if (certified)
                ++result.certified_reference_clusters;
            else {
                ++result.full_reference_screens;
                full_diagonal = reference_energies(p, basis);
                for (int state = 1; state < basis.size; ++state)
                    if (full_diagonal[state] <= 0)
                        throw std::runtime_error(
                            "finite-rectangle reference is degenerate or unstable");
            }
            std::vector<int> states, index(basis.size, -1);
            std::vector<int> prefix(sites.size() + 1);
            const unsigned state_limit = basis.size;
            // Popcount ordering makes every distance ball a contiguous prefix.
            // Enumerate fixed-weight bitstrings directly, avoiding a full scan
            // or a costly sort of the restricted state set.
            for (unsigned weight = 0; weight <= sites.size(); ++weight) {
                if (!limits.compact_states || weight <= span) {
                    if (!weight) {
                        index[0] = 0;
                        states.push_back(0);
                    } else {
                        unsigned state = (1U << weight) - 1;
                        while (state < state_limit) {
                            detail::check_support(states.size() + 1, sizeof(Real) + 2 * sizeof(int),
                                                  basis.support_bytes);
                            index[state] = states.size();
                            states.push_back(state);
                            const unsigned low = state & -state, raised = state + low;
                            if (raised >= state_limit)
                                break;
                            state = raised + (((raised ^ state) / low) >> 2);
                        }
                    }
                }
                prefix[weight] = states.size();
            }
            const int dimension = states.size();
            std::vector<Real> diagonal;
            if (certified)
                diagonal = reference_costs.values(basis, states);
            else {
                diagonal.resize(dimension);
                for (int i = 0; i < dimension; ++i)
                    diagonal[i] = full_diagonal[states[i]];
            }
            std::vector<Real>().swap(full_diagonal);
            result.largest_cluster_states =
                std::max(result.largest_cluster_states, std::size_t(dimension));
            if (progress)
                progress(sites.size(), dimension);
            // A returning word through N has at most floor(N/2) simultaneous
            // flips. An off-diagonal onsite probe supplies one extra flip,
            // giving floor((N+1)/2). These are exact support bounds, not cutoffs.
            auto solve = [&]<class Scalar>() {
                using State = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
                auto apply = [&](const State &input, const Matrix &complex_op,
                                 int output_dimension) {
                    Eigen::Matrix<Scalar, 2, 2> op;
                    if constexpr (std::is_same_v<Scalar, Real>)
                        op = complex_op.real();
                    else
                        op = complex_op;
                    State output = State::Zero(output_dimension);
                    for (int stride : basis.strides) {
                        if (op(0, 0) != Scalar{} || op(1, 1) != Scalar{})
                            for (int i = 0; i < std::min<int>(input.size(), output_dimension);
                                 ++i) {
                                int digit = (states[i] & stride) != 0;
                                output[i] += op(digit, digit) * input[i];
                            }
                        if (op(0, 1) != Scalar{} || op(1, 0) != Scalar{})
                            for (int i = 0; i < input.size(); ++i) {
                                const int row = index[states[i] ^ stride];
                                if (row >= 0 && row < output_dimension) {
                                    int digit = (states[i] & stride) != 0;
                                    output[row] += op(1 - digit, digit) * input[i];
                                }
                            }
                    }
                    return output;
                };
                Series energy(order), observable(order);
                std::vector<State> psi;
                std::vector<int> maximum_prefix(order + 1);
                std::size_t stored_entries = 0;
                for (std::size_t n = 0; n <= order; ++n) {
                    const auto radius = std::min(n, order - n + (q_off.norm() != 0 ? 1 : 0));
                    const int size = limits.rectangle_order_cone
                                         ? prefix[std::min(radius, sites.size())]
                                         : dimension;
                    detail::check_support(stored_entries + size, sizeof(Scalar), basis.support_bytes);
                    psi.push_back(State::Zero(size));
                    maximum_prefix[n] = std::max(n ? maximum_prefix[n - 1] : 0, size);
                    stored_entries += size;
                }
                result.largest_wavefunction_entries =
                    std::max(result.largest_wavefunction_entries, stored_entries);
                psi[0][0] = 1;
                for (std::size_t n = 1; n <= order; ++n) {
                    State rhs = apply(psi[n - 1], flip, psi[n].size());
                    energy.c[n] = checked_real(rhs[0], "rectangle energy");
                    for (std::size_t k = 1; k < n; ++k)
                        if (energy.c[k] != 0) {
                            const int common = std::min(rhs.size(), psi[n - k].size());
                            rhs.head(common) -= energy.c[k] * psi[n - k].head(common);
                        }
                    for (int state = 1; state < psi[n].size(); ++state)
                        psi[n][state] = -rhs[state] / diagonal[state];
                }
                if (q.enabled) {
                    Series norm(order), numerator(order);
                    for (std::size_t k = 0; k <= order; ++k) {
                        auto applied = apply(psi[k], local_q, maximum_prefix[order - k]);
                        for (std::size_t j = 0; j + k <= order; ++j) {
                            const int common = std::min(psi[j].size(), psi[k].size());
                            norm.c[j + k] += checked_real(
                                psi[j].head(common).dot(psi[k].head(common)), "rectangle norm");
                            // Q can raise distance; the output covers every required bra prefix.
                            numerator.c[j + k] +=
                                std::real(psi[j].dot(applied.head(psi[j].size())));
                        }
                    }
                    observable = numerator / norm;
                    observable.c[0] -=
                        sites.size() *
                        checked_real(local_q(0, 0), "rectangle reference observable");
                }
                return Weight{energy, observable};
            };
            bool real = limits.rectangle_real_arithmetic;
            for (const Matrix *op : std::array<const Matrix *, 2>{&flip, &local_q})
                for (int i = 0; i < op->size(); ++i)
                    if (op->data()[i].imag() != 0)
                        real = false;
            auto [energy, observable] =
                real ? solve.template operator()<Real>() : solve.template operator()<Complex>();
            for (const auto &[shape, weight] : weights) {
                auto [w, h] = shape;
                if (w <= width && h <= height) {
                    Real multiplicity = (width - w + 1) * (height - h + 1);
                    energy = energy - multiplicity * weight.first;
                    observable = observable - multiplicity * weight.second;
                }
            }
            // Coefficients below the support bound vanish identically. Setting
            // them explicitly avoids accumulation of subtraction roundoff.
            for (std::size_t n = 0; n < std::min(order + 1, std::size_t(2 * (width + height - 1)));
                 ++n)
                energy.c[n] = 0;
            auto observable_start =
                std::size_t(2 * (width + height - 1) - (q_off.norm() != 0 ? 1 : 0));
            for (std::size_t n = 0; n < std::min(order + 1, observable_start); ++n)
                observable.c[n] = 0;
            weights.emplace(std::pair{width, height}, Weight{energy, observable});
            result.energy = result.energy + energy;
            result.expectation = result.expectation + observable;
            ++result.clusters;
        }
    result.phase_seconds["total"] = seconds_since(started);
    return result;
}
} // namespace glc
