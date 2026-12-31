#include "bloch_products.hpp"
#include "finite_kernels.hpp"
#include "ground_moments.hpp"
#include <algorithm>
#include <bit>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
namespace glc {
using bloch_detail::Operator;
using bloch_detail::Wave;
#ifdef GLC_BLOCH_REFERENCE
static constexpr bool assemble_transitions = true;
#else
static constexpr bool assemble_transitions = false;
#endif

// For compact hopping only, B is the Bloch matrix and H = S B S^-1,
// where S = sqrt(G) = I + O(t^2). If G is truncated before degree m >= 2,
// R = S_truncated S^-1 = I + D with D = O(t^m), D - D^dagger = O(t^(m+2)).
// For H = e I + O(t^2), the first error in R H R^-1 is [D,H]. Its
// Hermitian part starts at m+4, and quadratic errors start no earlier.
// Thus G through N-4 suffices, provided the final two potentially skew
// orders are projected. Earlier orders must still pass the original check.
// This argument concerns H only. It does not recover S or rotated probes.
struct metric_window {
    std::size_t through, project_from;
};
template <class Dense>
static metric_window hopping_metric(const std::vector<Dense> &effective, const Operator &v) {
    const auto order = effective.size() - 1;
    metric_window window{order, order + 1};
    if (!order || !v.steps || assemble_transitions)
        return window;
    const auto &bare = effective.front();
    for (int i = 1; i < bare.rows(); ++i)
        if (bare(i, i) != bare(0, 0))
            return window;
    // The scalar constant commutes with every metric coefficient.
    --window.through;
    if ((effective[1].array() == typename Dense::Scalar{}).all()) {
        if (v.steps->exact_adjoint) {
            window.through = order > 4 ? order - 4 : 0;
            window.project_from = std::max<std::size_t>(2, window.through + 1) + 2;
        } else if (window.through)
            --window.through;
    }
    v.steps->metric_saved += order - window.through;
    return window;
}

static void finish_hopping(Matrix &h, bool project, const char *message) {
    if (project)
        h = (Real(.5) * h + Real(.5) * h.adjoint()).eval();
    if (!h.allFinite() || (!project && (h - h.adjoint()).norm() > 1e-9L * (1 + h.norm())))
        throw std::runtime_error(message);
}

// Canonically normalized Bloch wave operator in an invariant odd-parity block.
// With parity conserved on each disconnected support, vacuum factors cancel in
// the overlap metric, making this one-particle Hamiltonian cluster additive.
template <class Scalar>
static std::vector<Matrix>
normalize_bloch(const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &effective,
                const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &x,
                std::vector<Matrix> *inverse_root = nullptr,
                std::size_t project_from = std::numeric_limits<std::size_t>::max()) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    const std::size_t order = effective.size() - 1;
    const int count = effective[0].rows();
    using Polynomial = std::vector<Dense>;
    auto product = [&](const Polynomial &a, const Polynomial &b) {
        Polynomial result(order + 1, Dense::Zero(count, count));
        std::vector<bool> nonzero_a(order + 1), nonzero_b(order + 1);
        for (std::size_t n = 0; n <= order; ++n) {
            nonzero_a[n] = a[n].squaredNorm() != 0;
            nonzero_b[n] = b[n].squaredNorm() != 0;
        }
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k)
                if (nonzero_a[k] && nonzero_b[n - k])
                    result[n].noalias() += a[k] * b[n - k];
        return result;
    };
    Polynomial power(order + 1, Dense::Zero(count, count)), sqrt = power, invsqrt = power;
    power[0] = Dense::Identity(count, count);
    sqrt[0] = power[0];
    invsqrt[0] = power[0];
    Real forward = 1, backward = 1;
    for (std::size_t k = 1; 2 * k <= order; ++k) {
        power = product(power, x);
        forward *= ((Real(.5) - (k - 1)) / k);
        backward *= ((Real(-.5) - (k - 1)) / k);
        for (std::size_t n = 0; n <= order; ++n) {
            sqrt[n] += forward * power[n];
            invsqrt[n] += backward * power[n];
        }
    }
    if (inverse_root)
        for (const auto &coefficient : invsqrt)
            inverse_root->push_back(coefficient.template cast<Complex>());
    auto shifted = effective;
    Scalar offset = effective[0](0, 0);
    shifted[0] -= offset * Dense::Identity(count, count);
    auto hermitian = product(product(sqrt, shifted), invsqrt);
    hermitian[0] += offset * Dense::Identity(count, count);
    std::vector<Matrix> result;
    for (const auto &coefficient : hermitian) {
        result.push_back(coefficient.template cast<Complex>());
        finish_hopping(result.back(), result.size() - 1 >= project_from,
                       "Bloch effective Hamiltonian lost Hermiticity");
    }
    return result;
}
template <class Scalar>
static std::vector<Matrix> normalize_graded_bloch(
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &effective,
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &metric,
    const std::array<std::vector<int>, 2> &columns, std::size_t project_from) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using Polynomial = std::vector<std::array<Dense, 2>>;
    const std::size_t order = effective.size() - 1;
    const int count = effective[0].rows();
    auto zero = [&]() {
        Polynomial out(order + 1);
        for (std::size_t n = 0; n <= order; ++n)
            for (int g = 0; g < 2; ++g)
                out[n][g] = Dense::Zero(columns[(g + n) % 2].size(), columns[g].size());
        return out;
    };
    auto unpack = [&](const std::vector<Dense> &input) {
        auto out = zero();
        for (std::size_t n = 0; n <= order; ++n)
            for (int g = 0; g < 2; ++g) {
                int h = (g + n) % 2;
                for (std::size_t i = 0; i < columns[h].size(); ++i)
                    for (std::size_t j = 0; j < columns[g].size(); ++j)
                        out[n][g](i, j) = input[n](columns[h][i], columns[g][j]);
            }
        return out;
    };
    auto product = [&](const Polynomial &a, const Polynomial &b) {
        auto out = zero();
        std::vector<std::array<bool, 2>> nonzero_a(order + 1), nonzero_b(order + 1);
        for (std::size_t n = 0; n <= order; ++n)
            for (int g = 0; g < 2; ++g) {
                nonzero_a[n][g] = a[n][g].squaredNorm() != 0;
                nonzero_b[n][g] = b[n][g].squaredNorm() != 0;
            }
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k)
                for (int g = 0; g < 2; ++g) {
                    int h = (g + n - k) % 2;
                    if (nonzero_a[k][h] && nonzero_b[n - k][g])
                        out[n][g].noalias() += a[k][h] * b[n - k][g];
                }
        return out;
    };
    auto x = unpack(metric), a = unpack(effective), power = zero();
    Scalar offset = effective[0](0, 0);
    for (int g = 0; g < 2; ++g) {
        power[0][g].setIdentity();
        a[0][g] -= offset * power[0][g];
    }
    auto sqrt = power, invsqrt = power;
    Real forward = 1, backward = 1;
    for (std::size_t k = 1; 2 * k <= order; ++k) {
        power = product(power, x);
        forward *= (Real(.5) - (k - 1)) / k;
        backward *= (Real(-.5) - (k - 1)) / k;
        for (std::size_t n = 0; n <= order; ++n)
            for (int g = 0; g < 2; ++g) {
                sqrt[n][g] += forward * power[n][g];
                invsqrt[n][g] += backward * power[n][g];
            }
    }
    auto h = product(product(sqrt, a), invsqrt);
    std::vector<Matrix> out(order + 1, Matrix::Zero(count, count));
    for (std::size_t n = 0; n <= order; ++n) {
        for (int g = 0; g < 2; ++g) {
            int row_group = (g + n) % 2;
            for (std::size_t i = 0; i < columns[row_group].size(); ++i)
                for (std::size_t j = 0; j < columns[g].size(); ++j)
                    out[n](columns[row_group][i], columns[g][j]) = h[n][g](i, j);
        }
        if (n == 0)
            out[n] += Complex(offset) * Matrix::Identity(count, count);
        finish_hopping(out[n], n >= project_from,
                       "graded Bloch effective Hamiltonian lost Hermiticity");
    }
    return out;
}

// If V is bipartite as a graph of basis states, every insertion changes
// its graph parity. Store only the allowed row/retained-column parity blocks.
// This is detected from exact nonzero matrix elements, without lattice assumptions.
template <class Scalar>
static std::optional<std::vector<Matrix>>
bipartite_bloch(const std::vector<Real> &energy, const Operator &v,
                const std::vector<int> &retained, const std::vector<int> &distance,
                std::size_t order) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    const int d = energy.size(), count = retained.size();
    std::vector<int> parity(d, -1), queue;
    for (int root = 0; root < d; ++root)
        if (parity[root] < 0) {
            queue = {root};
            parity[root] = 0;
            for (std::size_t head = 0; head < queue.size(); ++head) {
                int col = queue[head];
                bool conflict = false;
                v.column(col, [&](int row, Complex) {
                    if (parity[row] < 0) {
                        parity[row] = 1 - parity[col];
                        queue.push_back(row);
                    } else if (parity[row] == parity[col])
                        conflict = true;
                });
                if (conflict)
                    return std::nullopt;
            }
        }
    std::array<std::vector<int>, 2> states, columns;
    for (int i = 0; i < d; ++i)
        states[parity[i]].push_back(i);
    for (int a = 0; a < count; ++a)
        columns[parity[retained[a]]].push_back(a);
    std::vector<int> index(d);
    for (int g = 0; g < 2; ++g) {
        std::stable_sort(states[g].begin(), states[g].end(),
                         [&](int a, int b) { return distance[a] < distance[b]; });
        for (std::size_t i = 0; i < states[g].size(); ++i)
            index[states[g][i]] = i;
    }
    std::vector<std::array<int, 2>> rows(order + 1);
    for (std::size_t n = 0; n <= order; ++n) {
        int radius = std::min(n, order - n);
        for (int g = 0; g < 2; ++g)
            rows[n][g] = std::count_if(states[g].begin(), states[g].end(),
                                       [&](int i) { return distance[i] <= radius; });
    }
    std::vector<std::array<Wave<Scalar>, 2>> omega(order + 1);
    std::vector<Dense> effective(order + 1, Dense::Zero(count, count));
    for (std::size_t n = 0; n <= order; ++n)
        for (int g = 0; g < 2; ++g)
            omega[n][g] = Wave<Scalar>::Zero(rows[n][(g + n) % 2], columns[g].size());
    for (int g = 0; g < 2; ++g)
        omega[0][g].setIdentity();
    for (int a = 0; a < count; ++a)
        effective[0](a, a) = energy[retained[a]];
    auto block = [&](const Dense &matrix, int row_group, int col_group) {
        Dense result(columns[row_group].size(), columns[col_group].size());
        for (std::size_t i = 0; i < columns[row_group].size(); ++i)
            for (std::size_t j = 0; j < columns[col_group].size(); ++j)
                result(i, j) = matrix(columns[row_group][i], columns[col_group][j]);
        return result;
    };
    // A common bare energy allows one inverse per non-retained row.
    // Compact mode already excluded all resonances. Fall back to division
    // for a non-representable reciprocal or inequivalent retained levels.
    bool shared_energy = v.steps && !assemble_transitions &&
                         std::all_of(retained.begin(), retained.end(),
                                     [&](int a) { return energy[a] == energy[retained.front()]; });
    std::vector<Real> inverse;
    if (shared_energy) {
        inverse.resize(d);
        for (int i = 0; i < d; ++i)
            if (distance[i]) {
                inverse[i] = Real(1) / (energy[retained.front()] - energy[i]);
                if (!std::isfinite(inverse[i]) || inverse[i] == 0) {
                    inverse.clear();
                    break;
                }
            }
    }
    const bool inplace = v.steps && !assemble_transitions;
    bloch_detail::wave_products<Scalar> products(v, inplace, d, count, order);
    if (inplace)
        ++v.steps->packed;
    for (std::size_t n = 1; n <= order; ++n)
        for (int g = 0; g < 2; ++g) {
            if (columns[g].empty())
                continue;
            int out = (g + n) % 2, in = 1 - out;
            Wave<Scalar> temporary;
            auto &rhs = inplace ? omega[n][g] : temporary;
            if (inplace) {
                if (!products.try_gather(v, states[out], index, omega[n - 1][g], rhs))
                    bloch_detail::scatter(v, states[in], index, omega[n - 1][g], rhs);
            } else
                rhs = bloch_detail::apply_wave<assemble_transitions>(v, states[in], index,
                                                                     rows[n][out], omega[n - 1][g]);
            for (std::size_t i = 0; i < columns[out].size(); ++i)
                for (std::size_t j = 0; j < columns[g].size(); ++j)
                    effective[n](columns[out][i], columns[g][j]) = rhs(i, j);
            for (std::size_t k = 1; k < n; ++k) {
                int h = (g + k) % 2;
                if (columns[h].empty())
                    continue;
                auto a = block(effective[k], h, g);
                if (a.squaredNorm() == 0)
                    continue;
                products.fold(rhs, omega[n - k][h], a, columns[out].size());
            }
            if (inplace)
                rhs.topRows(columns[out].size()).setZero();
            for (int i = columns[out].size(); i < rows[n][out]; ++i) {
                if (!inverse.empty())
                    rhs.row(i) *= inverse[states[out][i]];
                else
                    for (std::size_t a = 0; a < columns[g].size(); ++a)
                        omega[n][g](i, a) =
                            rhs(i, a) / (energy[retained[columns[g][a]]] - energy[states[out][i]]);
            }
        }
    const auto window = hopping_metric(effective, v);
    std::vector<Dense> x(order + 1, Dense::Zero(count, count));
    for (std::size_t n = 2; n <= window.through; ++n)
        for (std::size_t k = 1; 2 * k <= n; ++k) {
            Dense gram = Dense::Zero(count, count);
            for (int g = 0; g < 2; ++g) {
                int h = (g + n) % 2;
                if (columns[g].empty() || columns[h].empty())
                    continue;
                Dense product = products.template gram<Dense>(omega[k][h], omega[n - k][g]);
                for (std::size_t i = 0; i < columns[h].size(); ++i)
                    for (std::size_t j = 0; j < columns[g].size(); ++j)
                        gram(columns[h][i], columns[g][j]) = product(i, j);
            }
            x[n] += gram;
            if (2 * k != n)
                x[n] += gram.adjoint();
        }
    return normalize_graded_bloch<Scalar>(effective, x, columns, window.project_from);
}

template <class Scalar>
static std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>>
vacuum_wavefunction(const std::vector<Real> &energy, const Operator &v, std::size_t order,
                    int vacuum, bool require_ground, std::vector<Scalar> *energies = nullptr) {
    using State = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    const int d = energy.size();
    std::vector<State> phi(order + 1, State::Zero(d));
    std::vector<Scalar> ground(order + 1);
    phi[0][vacuum] = 1;
    Real scale = 0;
    for (Real e : energy)
        scale = std::max(scale, std::abs(e - energy[vacuum]));
    for (std::size_t n = 1; n <= order; ++n) {
        State rhs = State::Zero(d);
        for (int col = 0; col < d; ++col)
            v.column(col, [&](int row, Complex z) {
                rhs[row] += bloch_detail::coefficient<Scalar>(z) * phi[n - 1][col];
            });
        ground[n] = rhs[vacuum];
        for (std::size_t k = 1; k < n; ++k)
            rhs.noalias() -= ground[k] * phi[n - k];
        Real norm = rhs.norm();
        for (int i = 0; i < d; ++i) {
            if (i == vacuum)
                continue;
            Real denominator = energy[vacuum] - energy[i];
            if (std::abs(denominator) <= 1e-14L * scale || (require_ground && denominator > 0)) {
                if (std::abs(rhs[i]) > 1e-14L * norm)
                    throw std::runtime_error(
                        "vacuum resonance or instability in projective transformation");
            } else
                phi[n][i] = rhs[i] / denominator;
        }
    }
    if (energies) {
        ground[0] = energy[vacuum];
        *energies = std::move(ground);
    }
    return phi;
}
template <class Scalar>
static std::vector<Vector>
normalize_vacuum(const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>> &phi) {
    const std::size_t order = phi.size() - 1;
    Series x(order), inverse_norm(order, 1), power(order, 1);
    for (std::size_t n = 1; n <= order; ++n) {
        Complex value = 0;
        for (std::size_t k = 0; k <= n; ++k)
            value += phi[k].dot(phi[n - k]);
        x.c[n] = checked_real(value, "vacuum norm");
    }
    Real coefficient = 1;
    for (std::size_t k = 1; 2 * k <= order; ++k) {
        power = power * x;
        coefficient *= (Real(-.5) - (k - 1)) / k;
        inverse_norm = inverse_norm + coefficient * power;
    }
    std::vector<Vector> ground(order + 1, Vector::Zero(phi[0].size()));
    for (std::size_t n = 0; n <= order; ++n)
        for (std::size_t k = 0; k <= n; ++k)
            ground[n] += inverse_norm.c[k] * phi[n - k].template cast<Complex>();
    return ground;
}
std::vector<Vector> finite_vacuum_state(const std::vector<Real> &energy, const Sparse &v,
                                        std::size_t order, bool require_ground) {
    return normalize_vacuum<Complex>(
        vacuum_wavefunction<Complex>(energy, {v}, order, 0, require_ground));
}

std::vector<Vector> finite_vacuum_series(const std::vector<Real> &energy, const Sparse &v,
                                        std::size_t order, std::vector<Complex> &coefficients) {
    return normalize_vacuum<Complex>(
        vacuum_wavefunction<Complex>(energy, {v}, order, 0, true, &coefficients));
}

// Projective cluster-additive transformation (Hoermann and Schmidt, 2023).
// Omega has P1 Omega = I. With phi_0 = 1, let v=P1 phi and u=P0 Omega.
// W=Omega (I-vu)^(-1) remains in the excited invariant subspace. Canonical
// normalization of W, rather than of Omega, factors on disconnected clusters.
template <class Scalar>
static std::vector<Matrix> projective_normalize(
    const std::vector<Real> &energy, const Operator &perturbation, const std::vector<int> &number,
    const std::vector<int> &retained, const std::vector<int> &inverse,
    const std::vector<Wave<Scalar>> &omega,
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &effective,
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> &metric_delta,
    const std::vector<Sparse> *probes = nullptr, std::vector<Matrix> *amplitudes = nullptr) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using Polynomial = std::vector<Dense>;
    const std::size_t order = effective.size() - 1;
    const int count = retained.size(), d = energy.size();
    auto vacuum_it = std::find(number.begin(), number.end(), 0);
    if (vacuum_it == number.end())
        return normalize_bloch<Scalar>(effective, metric_delta);
    const int vacuum = vacuum_it - number.begin();
    auto phi = vacuum_wavefunction<Scalar>(energy, perturbation,
                                           probes ? order : (order ? order - 1 : 0), vacuum, true);
    auto product = [&](const Polynomial &a, const Polynomial &b) {
        Polynomial out(order + 1, Dense::Zero(count, count));
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k)
                if (a[k].squaredNorm() != 0 && b[n - k].squaredNorm() != 0)
                    out[n].noalias() += a[k] * b[n - k];
        return out;
    };
    Polynomial b(order + 1, Dense::Zero(count, count)), binv = b;
    b[0].setIdentity();
    binv[0].setIdentity();
    for (std::size_t n = 2; n <= order; ++n)
        for (std::size_t k = 1; k < n; ++k)
            for (int a = 0; a < count; ++a)
                b[n].row(a) -= phi[k][retained[a]] * omega[n - k].row(inverse[vacuum]);
    for (std::size_t n = 1; n <= order; ++n)
        for (std::size_t k = 1; k <= n; ++k)
            binv[n].noalias() -= b[k] * binv[n - k];
    Polynomial adjoint = binv, metric = metric_delta;
    for (auto &coefficient : adjoint)
        coefficient.adjointInPlace();
    metric[0].setIdentity();
    auto corrected_metric = product(product(adjoint, metric), binv);
    corrected_metric[0].setZero();
    auto corrected_effective = product(product(b, effective), binv);
    std::vector<Matrix> inverse_root;
    auto result = normalize_bloch<Scalar>(corrected_effective, corrected_metric,
                                          probes ? &inverse_root : nullptr);
    if (probes) {
        // T = Omega B^-1 G'^-1/2; contractions use the same isometry as H_eff.
        auto ground = normalize_vacuum<Scalar>(phi);
        std::vector<Matrix> right(order + 1, Matrix::Zero(count, count));
        std::vector<Matrix> raw(order + 1, Matrix::Zero(count, probes->size()));
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k)
                right[n].noalias() += binv[k].template cast<Complex>() * inverse_root[n - k];
        for (std::size_t j = 0; j < probes->size(); ++j) {
            std::vector<Vector> applied(order + 1, Vector::Zero(d));
            for (std::size_t n = 0; n <= order; ++n) {
                Vector original = (*probes)[j] * ground[n];
                for (int i = 0; i < d; ++i)
                    applied[n][inverse[i]] = original[i];
            }
            for (std::size_t n = 0; n <= order; ++n)
                for (std::size_t k = 0; k <= n; ++k)
                    raw[n].col(j).noalias() += omega[k].adjoint().template cast<Complex>() *
                                               applied[n - k].head(omega[k].rows());
        }
        amplitudes->assign(order + 1, Matrix::Zero(count, probes->size()));
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k)
                (*amplitudes)[n].noalias() += right[k].adjoint() * raw[n - k];
    }
    return result;
}

// The compressed one-particle recursion and the unpruned sector calculation
// share the same recurrence and metric. The first rows are in retained order.
template <class Dense>
static Real bloch_coefficients(const std::vector<Real> &energy, const Operator &v,
                               const std::vector<int> &retained, const std::vector<int> &ordered,
                               const std::vector<int> &inverse, const std::vector<int> &rows,
                               std::vector<Wave<typename Dense::Scalar>> &omega,
                               std::vector<Dense> &effective, std::vector<Dense> &x,
                               Real protected_norm = -1, metric_window *window = nullptr) {
    Real peak = 0;
    const int count = retained.size();
    const std::size_t order = rows.size() - 1;
    using Scalar = typename Dense::Scalar;
    const bool inplace = window && v.steps && !assemble_transitions;
    bloch_detail::wave_products<Scalar> products(v, inplace, ordered.size(), count, order);
    omega.reserve(order + 1);
    for (int r : rows)
        omega.push_back(Wave<Scalar>::Zero(r, count));
    effective.assign(order + 1, Dense::Zero(count, count));
    omega[0] = Dense::Identity(count, count);
    for (int a = 0; a < count; ++a)
        effective[0](a, a) = energy[retained[a]];
    for (std::size_t n = 1; n <= order; ++n) {
        Wave<Scalar> rhs;
        if (inplace) {
            rhs.resize(rows[n], count);
            if (!products.try_gather(v, ordered, inverse, omega[n - 1], rhs)) {
                rhs.setZero();
                bloch_detail::scatter(v, ordered, inverse, omega[n - 1], rhs);
            }
        } else
            rhs = bloch_detail::apply_wave<assemble_transitions>(v, ordered, inverse, rows[n],
                                                                 omega[n - 1]);
        effective[n] = rhs.topRows(count);
        for (std::size_t k = 1; k < n; ++k) {
            if (effective[k].squaredNorm() != 0)
                products.fold(rhs, omega[n - k], effective[k], count);
        }
        Real rhs_norm = rhs.norm();
        Real leakage = 0;
        if (protected_norm >= 0) {
            // This only diagnoses leakage on a previously proved zero block.
            // Bound the sizes of all terms *before* their cancellation.
            Real size = protected_norm * omega[n - 1].norm();
            for (size_t k = 1; k < n; ++k)
                size += omega[n - k].norm() * effective[k].norm();
            leakage = size * 4096 * std::numeric_limits<Real>::epsilon() * ordered.size();
            if (!std::isfinite(leakage))
                throw std::runtime_error("invalid representation residual scale");
        }
        for (int i = count; i < rows[n]; ++i)
            for (int a = 0; a < count; ++a) {
                Real denominator = energy[retained[a]] - energy[ordered[i]];
                Real scale = std::max(std::abs(energy[retained[a]]), std::abs(energy[ordered[i]]));
                if (protected_norm >= 0 && std::abs(denominator) <= representation_window * scale) {
                    const Real residual = std::abs(rhs(i, a));
                    peak = std::max(peak, residual);
                    if (!(residual <= leakage))
                        throw std::runtime_error(
                            "leakage into a symmetry-forbidden Bloch block at order " +
                            std::to_string(n));
                    continue;
                }
                if (std::abs(denominator) <= 1e-13L * scale) {
                    if (std::abs(rhs(i, a)) > 1e-13L * rhs_norm)
                        throw std::runtime_error("one-particle resonance in Bloch recursion");
                } else
                    omega[n](i, a) = rhs(i, a) / denominator;
            }
    }
    x.assign(order + 1, Dense::Zero(count, count));
    if (window)
        *window = hopping_metric(effective, v);
    const auto through = window ? window->through : order;
    for (std::size_t n = 2; n <= through; ++n)
        for (std::size_t k = 1; 2 * k <= n; ++k) {
            Dense gram = products.template gram<Dense>(omega[k], omega[n - k]);
            x[n] += gram;
            if (2 * k != n)
                x[n] += gram.adjoint();
        }
    return peak;
}

// A bit is one incoming bare column. Propagate its exact support through
// both V Omega and the folded Omega H terms. The union of retained rows
// determines the return radius, never which columns can reach a given row.
// Keeping the latter separate also sparsifies the Gram contractions.
template <class Dense>
static void endpoint_coefficients(const std::vector<Real> &energy, const Sparse &v,
                                  const std::vector<int> &ordered, const std::vector<int> &inverse,
                                  const std::vector<int> &rows, std::vector<Dense> &wave,
                                  std::vector<Dense> &effective, std::vector<Dense> &metric,
                                  std::size_t &skipped) {
    using Scalar = typename Dense::Scalar;
    using Mask = std::uint64_t;
    const int count = rows[0], order = rows.size() - 1;
    auto each = [](Mask m, auto f) {
        for (; m; m &= m - 1)
            f(std::countr_zero(m));
    };
    std::vector<std::vector<Mask>> support, folded;
    for (int r : rows) {
        wave.emplace_back(Dense::Zero(r, count));
        support.emplace_back(r, 0);
        folded.emplace_back(count, 0);
    }
    effective.assign(order + 1, Dense::Zero(count, count));
    metric = effective;
    wave[0].setIdentity();
    for (int a = 0; a < count; ++a) {
        support[0][a] = Mask(1) << a;
        effective[0](a, a) = energy[ordered[a]];
    }
    for (int n = 1; n <= order; ++n) {
        auto &rhs = wave[n];
        auto &live = support[n];
        for (int j = 0; j < rows[n - 1]; ++j) {
            Mask cols = support[n - 1][j];
            if (!cols)
                continue;
            for (Sparse::InnerIterator e(v, ordered[j]); e; ++e) {
                int i = inverse[e.row()];
                if (i >= rows[n] || e.value() == Complex{})
                    continue;
                auto z = bloch_detail::coefficient<Scalar>(e.value());
                live[i] |= cols;
                each(cols, [&](int a) { rhs(i, a) += z * wave[n - 1](j, a); });
            }
        }
        for (int i = 0; i < count; ++i) {
            each(live[i], [&](int a) {
                if (rhs(i, a) != Scalar{}) {
                    effective[n](i, a) = rhs(i, a);
                    folded[n][i] |= Mask(1) << a;
                }
            });
            live[i] = 0;
        }
        rhs.topRows(count).setZero();
        for (int k = 1; k < n; ++k)
            for (int i = count; i < std::min(rows[n], rows[n - k]); ++i)
                each(support[n - k][i], [&](int b) {
                    live[i] |= folded[k][b];
                    each(folded[k][b],
                         [&](int a) { rhs(i, a) -= wave[n - k](i, b) * effective[k](b, a); });
                });
        for (int i = count; i < rows[n]; ++i) {
            skipped += count - std::popcount(live[i]);
            each(live[i], [&](int a) {
                if (rhs(i, a) == Scalar{}) {
                    live[i] &= ~(Mask(1) << a);
                    return;
                }
                auto x = energy[ordered[a]], y = energy[ordered[i]];
                if (std::abs(x - y) <= 1e-13L * std::max(std::abs(x), std::abs(y)))
                    throw std::runtime_error("resonance in endpoint Bloch recursion");
                rhs(i, a) /= x - y;
            });
        }
        for (int k = 1; 2 * k <= n; ++k) {
            Dense gram = Dense::Zero(count, count);
            for (int i = count; i < std::min(rows[k], rows[n - k]); ++i)
                each(support[k][i], [&](int a) {
                    each(support[n - k][i], [&](int b) {
                        gram(a, b) += Eigen::numext::conj(wave[k](i, a)) * wave[n - k](i, b);
                    });
                });
            metric[n] += gram;
            if (2 * k != n)
                metric[n] += gram.adjoint();
        }
    }
}

SectorFrame finite_sector_frame(const std::vector<Real> &energy, const Sparse &v,
                                const std::vector<int> &retained, const std::vector<int> &projected,
                                std::size_t order, const std::vector<Matrix> &sources,
                                const std::vector<int> &distance, const std::vector<int> &domain,
                                const std::vector<int> &source_index,
                                std::vector<Vector> *vacuum_on_domain, bool protected_shells,
                                std::size_t *skipped) {
    const int full = energy.size(), count = retained.size();
    const int d = domain.empty() ? full : int(domain.size());
    // d is a sentinel beyond every active radius. Projected rows in a
    // different invariant component have identically zero overlap.
    std::vector<int> ordered = retained, inverse(full, d);
    for (int i = 0; i < count; ++i)
        inverse.at(retained[i]) = i;
    for (int j = 0; j < d; ++j) {
        int x = domain.empty() ? j : domain[j];
        if (inverse[x] == d) {
            inverse[x] = ordered.size();
            ordered.push_back(x);
        }
    }
    if (int(ordered.size()) != d)
        throw std::logic_error("retained state outside component");
    std::vector<int> rows(order + 1, d);
    rows[0] = count;
    if (!distance.empty()) {
        // A state must be reachable from an endpoint in both directions.
        // Distances allow one zero-cost probe edge when sources are present.
        if (int(distance.size()) != full)
            throw std::logic_error("invalid pair support size");
        std::stable_sort(ordered.begin() + count, ordered.end(),
                         [&](int a, int b) { return distance[a] < distance[b]; });
        for (int i = count; i < d; ++i)
            inverse[ordered[i]] = i;
        for (std::size_t n = 1; n <= order; ++n) {
            const int radius = std::min(n, order - n);
            rows[n] = std::upper_bound(ordered.begin() + count, ordered.end(), radius,
                                       [&](int r, int x) { return r < distance[x]; }) -
                      ordered.begin();
        }
    }
    // Test the actual Hamiltonian of this component, with no numerical
    // threshold. A complex probe does not require a complex wave operator.
    bool real = true;
    for (int i : ordered) {
        if (!real)
            break;
        for (Sparse::InnerIterator e(v, i); e; ++e)
            if (e.value().imag() != 0) {
                real = false;
                break;
            }
    }
    SectorFrame frame;
    auto solve = [&]<typename Scalar>() {
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        std::vector<Dense> omega, effective, metric;
        if (skipped && !protected_shells && count <= 64)
            endpoint_coefficients(energy, v, ordered, inverse, rows, omega, effective, metric,
                                  *skipped);
        else
            frame.peak_forbidden_rhs =
                bloch_coefficients(energy, {v}, retained, ordered, inverse, rows, omega, effective,
                                   metric, protected_shells ? v.norm() : -1);
        for (std::size_t n = 0; n <= order; ++n) {
            frame.effective.emplace_back(effective[n].template cast<Complex>());
            frame.metric_delta.emplace_back(metric[n].template cast<Complex>());
            frame.overlap.emplace_back(Matrix::Zero(projected.size(), count));
            for (std::size_t i = 0; i < projected.size(); ++i) {
                int row = inverse.at(projected[i]);
                if (row < rows[n])
                    frame.overlap.back().row(i) = omega[n].row(row).template cast<Complex>();
            }
        }
        if (vacuum_on_domain) {
            // For a certified compact support the same cut bound applies
            // on the vacuum side of a probe. Return the normalized column
            // on this component in its original domain order. Rows outside
            // the retained radii cannot enter a contraction through N.
            if (count != 1 || domain.empty() || distance.empty() || !sources.empty())
                throw std::logic_error("invalid compact vacuum request");
            std::vector<Matrix> scale;
            hermitian_sector(frame.effective, frame.metric_delta, &scale);
            auto &ground = *vacuum_on_domain;
            ground.assign(order + 1, Vector::Zero(d));
            for (int i = 0; i < d; ++i) {
                const int row = inverse[domain[i]];
                for (std::size_t k = 0; k <= order; ++k) {
                    if (row >= rows[k] || omega[k](row, 0) == Scalar{})
                        continue;
                    for (std::size_t n = k; n <= order; ++n)
                        ground[n][i] += scale[n - k](0, 0) * omega[k](row, 0);
                }
            }
        }
        if (sources.empty())
            return;
        frame.transitions.assign(order + 1, Matrix::Zero(count, sources.front().cols()));
        std::vector<std::pair<int, int>> gather;
        for (int i = 0; i < d; ++i) {
            int k = source_index.empty() ? ordered[i] : source_index.at(ordered[i]);
            if (k >= 0)
                gather.emplace_back(i, k);
        }
        if (gather.empty())
            return;
        Matrix sorted = Matrix::Zero(d, sources.front().cols());
        for (std::size_t j = 0; j <= order; ++j) {
            int used = 0;
            for (auto [i, k] : gather) {
                if (k < sources[j].rows()) {
                    sorted.row(i) = sources[j].row(k);
                    used = i + 1;
                } else
                    sorted.row(i).setZero();
            }
            if (!used)
                continue;
            // Both quadratures of a complex physical probe survive a real
            // Hamiltonian. Skip a quadrature only when exactly zero.
            auto contract = [&](const Dense &source, Complex factor) {
                if ((source.array() == Scalar{}).all())
                    return;
                for (std::size_t n = j; n <= order; ++n) {
                    const int r = std::min(used, rows[n - j]);
                    Dense contribution = omega[n - j].topRows(r).adjoint() * source.topRows(r);
                    frame.transitions[n] += factor * contribution.template cast<Complex>();
                }
            };
            if constexpr (std::is_same_v<Scalar, Real>) {
                contract(sorted.topRows(used).real(), 1);
                contract(sorted.topRows(used).imag(), Complex(0, 1));
            } else {
                contract(sorted.topRows(used), 1);
            }
        }
    };
    if (real)
        solve.template operator()<Real>();
    else
        solve.template operator()<Complex>();
    return frame;
}

std::vector<Matrix> hermitian_sector(const std::vector<Matrix> &effective,
                                     const std::vector<Matrix> &metric_delta,
                                     std::vector<Matrix> *inverse_root) {
    return normalize_bloch<Complex>(effective, metric_delta, inverse_root);
}

template <class Scalar>
static std::vector<Matrix> bloch_recursion(const std::vector<Real> &energy, const Operator &v,
                                           const std::vector<int> &number, std::size_t order,
                                           bool compact, bool projective = false,
                                           const std::vector<Sparse> *probes = nullptr,
                                           std::vector<Matrix> *amplitudes = nullptr) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    const int d = energy.size();
    std::vector<int> retained;
    for (int i = 0; i < d; ++i)
        if (number[i] == 1)
            retained.push_back(i);
    const int count = retained.size();
    // The projective overlap additionally involves paths from the vacuum.
    // Keep full waveoperators here until a joint support bound is implemented.
    if (projective)
        compact = false;
    // A virtual state needs a path from P and a path back to P. At order n
    // in an order-N calculation only distance <= min(n,N-n) is needed.
    // The same bound covers every overlap-metric contraction.
    std::vector<int> distance(d, d + 1), queue = retained;
    for (int i : retained)
        distance[i] = 0;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        int i = queue[head];
        v.column(i, [&](int row, Complex) {
            if (distance[row] > distance[i] + 1) {
                distance[row] = distance[i] + 1;
                queue.push_back(row);
            }
        });
    }
    // Preserve the reference algorithm's resonance diagnostics. A resonant
    // state cannot be eliminated by an ordinary return-distance argument.
    for (int i = 0; i < d && compact; ++i)
        if (number[i] != 1)
            for (int a : retained)
                if (std::abs(energy[a] - energy[i]) <=
                    1e-13L * std::max(std::abs(energy[a]), std::abs(energy[i])))
                    compact = false;
    if (compact)
        if (auto packed = bipartite_bloch<Scalar>(energy, v, retained, distance, order))
            return std::move(*packed);
    std::vector<int> ordered(d), inverse(d);
    std::iota(ordered.begin(), ordered.end(), 0);
    std::stable_sort(ordered.begin(), ordered.end(),
                     [&](int a, int b) { return distance[a] < distance[b]; });
    for (int i = 0; i < d; ++i)
        inverse[ordered[i]] = i;
    std::vector<int> rows(order + 1, d);
    rows[0] = count;
    if (compact)
        for (std::size_t n = 1; n <= order; ++n) {
            int radius = std::min(n, order - n);
            rows[n] =
                std::count_if(distance.begin(), distance.end(), [&](int r) { return r <= radius; });
        }
    std::vector<Wave<Scalar>> omega;
    std::vector<Dense> effective, x;
    metric_window window{order, order + 1};
    bloch_coefficients(energy, v, retained, ordered, inverse, rows, omega, effective, x, -1,
                       compact && !probes && !amplitudes ? &window : nullptr);
    if (projective)
        return projective_normalize<Scalar>(energy, v, number, retained, inverse, omega, effective,
                                            x, probes, amplitudes);
    return normalize_bloch<Scalar>(effective, x, nullptr, window.project_from);
}

std::vector<Matrix> finite_bloch_block(const std::vector<Real> &energy, const Operator &v,
                                       const std::vector<int> &number, std::size_t order,
                                       bool compact, bool projective) {
    bool real = true;
    for (int col = 0; real && col < int(energy.size()); ++col)
        v.column(col, [&](int, Complex z) { real &= z.imag() == 0; });
    if (real)
        return bloch_recursion<Real>(energy, v, number, order, compact, projective);
    return bloch_recursion<Complex>(energy, v, number, order, compact, projective);
}

FiniteResponse finite_response(const Basis &basis, const std::vector<Real> &energy, const Sparse &v,
                               const Series &ground_energy, std::size_t order,
                               const std::vector<Sparse> &probes, const ExcitationSpace &space) {
    auto retained = retained_states(basis, space);
    FiniteResponse response;
    if (retained.empty()) {
        response.hopping.assign(order + 1, Matrix::Zero(0, 0));
        response.transitions.assign(order + 1, Matrix::Zero(0, probes.size()));
        return response;
    }
    // These are sector labels, not a sum of local level numbers: every selected
    // state has exactly one occupied site, regardless of that site's level.
    std::vector<int> number(basis.size, 2);
    number[0] = 0;
    for (const auto &state : retained)
        number[state.state] = 1;
    if (probes.empty()) {
        response.hopping = finite_bloch_block(energy, {v}, number, order, false, true);
        response.transitions.assign(order + 1, Matrix::Zero(retained.size(), 0));
    } else
        response.hopping = bloch_recursion<Complex>(energy, {v}, number, order, false, true,
                                                    &probes, &response.transitions);
    for (std::size_t n = 1; n <= order; ++n)
        response.hopping[n].diagonal().array() -= ground_energy.c[n];
    return response;
}

} // namespace glc
