#include "inventory_budget.hpp"
#include "glc/static_response.hpp"
#include "compensated_sum.hpp"
#include "ground_moments.hpp"
#include "local_bridge.hpp"
#include "local_graphs.hpp"
#include "local_space.hpp"
#include "local_subsets.hpp"
#include "site_measurements.hpp"
#include "site_order.hpp"
#include "symmetry_internal.hpp"
#include "workspace.hpp"
#include <chrono>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
using namespace local_detail;
using Coefficients = std::vector<Complex>;
using Covariance = std::map<HoppingKey, Coefficients>;
using Means = std::map<int, Coefficients>;
template <class Table> void add_rows(Table &out, const Table &in, Real sign) {
    for (const auto &[key, c] : in) {
        auto &row = out.try_emplace(key, c.size()).first->second;
        for (std::size_t i = 0; i < c.size(); ++i)
            row[i] += sign * c[i];
    }
}
struct Weight {
    Series first, second;
    Covariance covariance;
    Means means;
    std::size_t states = 0, bytes = 0, removed = 0;
    bool compact = false;
    explicit Weight(int n) : first(n), second(n) {}
    void subtract(const Weight &child) {
        first = first - child.first;
        second = second - child.second;
        add_rows(covariance, child.covariance, -1);
        add_rows(means, child.means, -1);
    }
};
// The field power is independent of the perturbation order. A repeated insertion on
// the same support belongs to the one-marker cluster. Two different supports enter
// via their summed operator and the ordinary linked subtractions below.
void differentiate(Weight &out, const std::vector<Real> &gap, const Sparse &v, const Sparse &op,
                   bool quadratic, int power, Series *vacuum = nullptr) {
    int last = quadratic ? 1 : 2, order = int(out.first.order()) - power, d = int(gap.size());
    if (order < 0)
        return;
    Real scale = *std::max_element(gap.begin(), gap.end());
    for (int i = 1; i < d; ++i)
        if (!(gap[i] > 1e-14L * scale))
            throw std::domain_error(
                "static response requires a nondegenerate reference ground state");
    std::array<std::vector<Vector>, 3> psi;
    std::array<Coefficients, 3> energy;
    for (int r = 0; r <= last; ++r) {
        psi[r].resize(order + 1);
        energy[r].resize(order + 1);
        for (int n = 0; n <= order; ++n) {
            Vector &rhs = psi[r][n];
            if (!r && !n) {
                rhs = Vector::Unit(d, 0);
                continue;
            }
            rhs = Vector::Zero(d);
            if (n)
                rhs += v * psi[r][n - 1];
            if (r)
                rhs += op * psi[r - 1][n];
            Complex e = energy[r][n] = rhs[0];
            if (!r && vacuum)
                vacuum->c[n] = checked_real(e, "finite vacuum");
            if (r == 1 && quadratic)
                out.second.c[n + power] = checked_real(e, "direct second derivative");
            else if (r == 1)
                out.first.c[n + power] = checked_real(e, "first derivative");
            else if (r == 2 && n + 2 * power <= int(out.second.order()))
                out.second.c[n + 2 * power] = checked_real(Real(2) * e, "second derivative");
            for (int b = 0; b <= r; ++b)
                for (int k = 0; k <= n; ++k)
                    if ((b || k) && (b < r || k < n) && energy[b][k] != Complex{})
                        rhs -= energy[b][k] * psi[r - b][n - k];
            rhs[0] = 0;
            for (int i = 1; i < d; ++i)
                rhs[i] /= -gap[i];
        }
    }
}
struct Insertion {
    int component;
    Cell cell;
};
// Differentiate <psi|Oi|psi>/<psi|psi> using one first-order wave
// history per insertion. The reference amplitude of psi is one, so its
// derivative is zero. Do not assume the perturbed state stays normalized.
void susceptibility_matrix(Weight &w, const std::vector<Real> &gap, const Sparse &v,
                           const std::vector<Sparse> &ops, const std::vector<Insertion> &endpoints,
                           int power) {
    const int d = gap.size(), N = int(w.first.order()) - power;
    if (N < 0)
        return;
    auto maximum = *std::max_element(gap.begin(), gap.end());
    for (int i = 1; i < d; ++i)
        if (!(gap[i] > 1e-14L * maximum))
            throw std::domain_error(
                "static response requires a nondegenerate reference ground state");
    using Wave = std::vector<Vector>;
    Wave psi(N + 1);
    psi[0] = Vector::Unit(d, 0);
    Coefficients e(N + 1), norm(N + 1);
    auto divide = [&](Vector &rhs) {
        rhs[0] = 0;
        for (int i = 1; i < d; ++i)
            rhs[i] /= -gap[i];
    };
    for (int n = 1; n <= N; ++n) {
        psi[n] = v * psi[n - 1];
        e[n] = psi[n][0];
        for (int k = 1; k < n; ++k)
            psi[n] -= e[k] * psi[n - k];
        divide(psi[n]);
    }
    auto overlap = [&](const Wave &left, const Wave &right, int n) {
        Complex z{};
        for (int k = 0; k <= n; ++k)
            z += left[k].dot(right[n - k]);
        return z;
    };
    for (int n = 0; n <= N; ++n)
        norm[n] = overlap(psi, psi, n);
    std::vector<Wave> applied(ops.size(), Wave(N + 1));
    std::vector<Coefficients> mean(ops.size(), Coefficients(N + 1));
    for (std::size_t i = 0; i < ops.size(); ++i)
        for (int n = 0; n <= N; ++n) {
            applied[i][n] = ops[i] * psi[n];
            auto &x = mean[i][n];
            x = overlap(psi, applied[i], n);
            for (int k = 1; k <= n; ++k)
                x -= norm[k] * mean[i][n - k];
            w.first.c[n + power] += checked_real(x, "first derivative");
        }
    for (std::size_t j = 0; j < ops.size(); ++j) {
        Wave u(N + 1);
        Coefficients inner(N + 1);
        for (int n = 0; n <= N - power; ++n) {
            u[n] = applied[j][n];
            if (n)
                u[n] += v * u[n - 1];
            for (int k = 0; k <= n; ++k) {
                if (k)
                    u[n] -= e[k] * u[n - k];
                u[n] -= mean[j][k] * psi[n - k];
            }
            divide(u[n]);
            inner[n] = overlap(psi, u, n);
        }
        for (std::size_t i = 0; i < ops.size(); ++i) {
            Coefficients row(N + power + 1);
            for (int n = 0; n <= N - power; ++n) {
                Complex z = overlap(applied[i], u, n);
                for (int k = 0; k <= n; ++k)
                    z -= mean[i][k] * inner[n - k];
                auto &x = row[n + 2 * power];
                x = 2 * z.real();
                for (int k = 1; k <= n; ++k)
                    x -= norm[k].real() * row[n - k + 2 * power];
            }
            HoppingKey key{endpoints[i].component, endpoints[j].component, {}};
            auto &sum = w.covariance.try_emplace(key, row.size()).first->second;
            for (std::size_t n = 0; n < row.size(); ++n)
                sum[n] += row[n];
        }
    }
}
void correlate(Weight &w, const std::vector<Real> &gap, const Sparse &v,
               const std::vector<Sparse> &op, const std::vector<Insertion> &placed, bool bare) {
    const int N = bare ? 0 : int(w.first.order());
    const auto psi = finite_vacuum_state(gap, v, N);
    std::vector<std::vector<Vector>> applied(op.size());
    std::vector<Coefficients> mean(op.size(), Coefficients(N + 1));
    for (std::size_t i = 0; i < op.size(); ++i)
        for (int n = 0; n <= N; ++n) {
            applied[i].push_back(op[i] * psi[n]);
            for (int j = 0; j <= n; ++j)
                mean[i][n] += psi[j].dot(applied[i][n - j]);
        }
    // The isolated vertex supplies order zero once. Higher powers are
    // extensive sums over occurrences of each component on this support.
    for (std::size_t i = 0; i < op.size(); ++i) {
        auto &row = w.means.try_emplace(placed[i].component, w.first.c.size()).first->second;
        for (int n = bare ? 0 : 1; n <= N; ++n)
            row[n] += mean[i][n];
    }
    for (std::size_t i = 0; i < op.size(); ++i)
        for (std::size_t j = 0; j < op.size(); ++j) {
            HoppingKey key{placed[i].component, placed[j].component,
                           placed[j].cell - placed[i].cell};
            for (int n = bare ? 0 : 1; n <= N; ++n) {
                Complex z{};
                for (int k = 0; k <= n; ++k)
                    z += applied[i][k].dot(applied[j][n - k]) -
                         std::conj(mean[i][k]) * mean[j][n - k];
                if (z != Complex{})
                    w.covariance.try_emplace(key, w.first.c.size()).first->second[n] += z;
            }
        }
}
// Accumulate the Gram series of [psi, Q_1 psi, ..., Q_m psi] a product row
// at a time. Its first row gives the means. Only the ground-state history
// scales with the product space, independently of the number of probes.
template <class Scalar>
void gram_rows(Weight &w, const Space &space, const std::vector<Action> &transpose,
               const std::vector<Vector> &psi, const std::vector<Insertion> &placed) {
    const int n = int(psi.size()) - 1, m = int(transpose.size()) + 1;
    const int width = n + 1;
    std::vector<Scalar> row(m * width);
    std::vector<int> first(m);
    std::vector<Scalar> gram(std::size_t(m) * m * width);
    auto value = [](Complex z) -> Scalar {
        if constexpr (std::is_same_v<Scalar, Real>)
            return z.real();
        else
            return z;
    };
    auto adj = [](Scalar z) -> Scalar {
        if constexpr (std::is_same_v<Scalar, Real>)
            return z;
        else
            return std::conj(z);
    };
    for (int r = 0; r < int(space.size()); ++r) {
        std::fill(row.begin(), row.end(), Scalar{});
        for (int k = 0; k <= n; ++k)
            row[k] = value(psi[k][r]);
        for (int a = 1; a < m; ++a) {
            space.projected(r, transpose[a - 1], [&](int c, Complex z) {
                for (int k = 0; k <= n; ++k)
                    row[a * width + k] += value(z) * value(psi[k][c]);
            });
        }
        for (int a = 0; a < m; ++a) {
            int k = 0;
            while (k <= n && row[a * width + k] == Scalar{})
                ++k;
            first[a] = k;
        }
        for (int a = 0; a < m; ++a)
            for (int b = std::max(1, a); b < m; ++b) {
                if (first[a] + first[b] > n)
                    continue;
                auto *dest = gram.data() + (a * m + b) * width;
                for (int k = first[a]; k <= n - first[b]; ++k) {
                    auto z = adj(row[a * width + k]);
                    if (z == Scalar{})
                        continue;
                    for (int j = first[b]; j <= n - k; ++j)
                        dest[j + k] += z * row[b * width + j];
                }
            }
    }
    for (int a = 1; a < m; ++a) {
        auto &dest = w.means.try_emplace(placed[a - 1].component, w.first.c.size()).first->second;
        for (int k = n ? 1 : 0; k <= n; ++k)
            dest[k] += gram[a * width + k];
    }
    for (int a = 1; a < m; ++a)
        for (int b = 1; b < m; ++b) {
            auto left = placed[a - 1], right = placed[b - 1];
            HoppingKey key{left.component, right.component, right.cell - left.cell};
            for (int k = n ? 1 : 0; k <= n; ++k) {
                Scalar z =
                    a <= b ? gram[(a * m + b) * width + k] : adj(gram[(b * m + a) * width + k]);
                for (int j = 0; j <= k; ++j)
                    z -= adj(gram[a * width + j]) * gram[b * width + k - j];
                if (z != Scalar{})
                    w.covariance.try_emplace(key, w.first.c.size()).first->second[k] += z;
            }
        }
}
void streamed_covariance(Weight &w, const Space &space, const Sparse &v,
                         const std::vector<Action> &q, const std::vector<Insertion> &placed,
                         int order) {
    // Transpose the actual matrix entries, never infer a row by discarding
    // the imaginary part or assuming a phase convention.
    std::vector<FactoredOperator> transposed;
    transposed.reserve(q.size());
    std::vector<Action> actions;
    bool real = true;
    for (int k = 0; k < v.nonZeros(); ++k)
        if (v.valuePtr()[k].imag() != 0) {
            real = false;
            break;
        }
    for (const auto &probe : q) {
        if (probe.b != -1)
            throw std::logic_error("covariance requires single-vertex probes");
        auto &op = transposed.emplace_back(*probe.op);
        for (auto &factor : op.factors) {
            factor.left = factor.left.transpose();
            if (factor.c.imag() != 0 || !factor.left.real())
                real = false;
        }
        auto &t = actions.emplace_back(probe);
        t.use_transpose(op);
    }
    auto psi = finite_vacuum_state(space.energies, v, order);
    if (real)
        gram_rows<Real>(w, space, actions, psi, placed);
    else
        gram_rows<Complex>(w, space, actions, psi, placed);
}
struct Source {
    std::vector<Site> sites;
    Matrix dense;
    FactoredOperator factored;
};
struct Driver {
    Prepared graph;
    const CompiledModel *local = nullptr;
    BondTables tables;
    Limits limits;
    std::size_t budget;
    mutable Workspace workspace;
    int N, weak, first_B, a_power, b_power;
    Cell parity{};
    Vec3 mode = Vec3::Zero();
    bool joint = false, bridges = false, contact = false;
    std::vector<Source> derivative, components;
    std::vector<Vec3> derivative_centers;
    StaticResult out;
    template <class T>
    Driver(const StaticRequest<T> &req, std::size_t n, bool induced = false)
        : limits(req.limits), budget(req.workspace_bytes), workspace(req.workspace_bytes),
          N(int(n)), a_power(req.a_power), b_power(req.b_power) {
        if (req.method != "auto" && req.method != "direct" && req.method != "inverse_moment")
            throw std::invalid_argument("static response method must be auto, direct or inverse_moment");
        if (req.method == "inverse_moment" && (!limits.abstract_graphs || !req.A))
            throw std::invalid_argument("inverse_moment requires abstract_graphs and a linear source");
        // Two derivative roots can add two interaction terms. An induced
        // site graph needs at most one extra vertex (23 through order 22).
        const std::size_t cap =
            (induced || limits.site_clusters) ? max_induced_sites - 1 : (req.A || req.B ? 18 : 20);
        if (n > cap)
            throw std::invalid_argument("static order exceeds " + std::to_string(cap) +
                                        " for the requested solver and sources");
        if (a_power < 0 || a_power > 1 || b_power < 0 || b_power > 1)
            throw std::invalid_argument("static source powers must be 0 or 1");
        if (limits.threads < 1 || limits.threads > 256 || !budget || limits.site_level_bound)
            throw std::invalid_argument("invalid static solver limits");
#ifndef GLC_HAVE_OPENMP
        if (limits.threads > 1)
            throw std::invalid_argument("this build has no OpenMP support");
#endif
        if (!req.A && !req.B && req.correlations.empty())
            throw std::invalid_argument("missing static perturbations or correlations");
        parity = req.parity;
        for (int i = 0; i < 3; ++i)
            mode[i] = req.wavevector ? (*req.wavevector)[i] : Real(.5) * parity[i];
        if (parity != Cell{} && !req.A)
            throw std::invalid_argument("translation parity requires A");
        out.derivative = Series(n);
        out.second_derivative = Series(n);
        limits.site_clusters = false;
        if (limits.use_symmetry && !limits.symmetry && !req.correlations.empty())
            limits.symmetry = std::make_shared<SymmetryRequest>();
        limits.use_symmetry = symmetry_detail::enabled(limits);
    }
    template <class T, class F> void sources(const StaticRequest<T> &req, F collect) {
        for (int k = 0; k < 3; ++k)
            if (parity[k] < 0 || parity[k] > 1 || (parity[k] && k >= graph.model->dimension))
                throw std::invalid_argument("invalid static translation parity");
        weak = int(graph.terms.size());
        auto insert = [&](Source s, std::string, Vec3 center) {
            derivative_centers.push_back(center);
            graph.terms.push_back({-1, s.sites, {}, {}});
            derivative.push_back(std::move(s));
        };
        if (req.A)
            collect(*req.A, insert);
        first_B = int(graph.terms.size());
        if (req.B)
            collect(*req.B, insert);
        for (const auto &group : req.correlations) {
            int index = int(out.channels.size());
            out.channels.push_back(group.name);
            collect(group, [&](Source s, std::string id, Vec3 position) {
                if (s.sites.size() != 1 && !limits.abstract_graphs)
                    throw std::invalid_argument(
                        "static_structure currently requires onsite components");
                components.push_back(std::move(s));
                out.components.push_back({index, id, position});
            });
        }
    }
    bool allowed(const Cluster &c) const {
        int a = 0, b = 0, v = 0;
        for (auto i : c) {
            if (i.term < weak)
                ++v;
            else if (i.term < first_B)
                ++a;
            else
                ++b;
        }
        return a + 2 * b <= 2 && v + a * a_power + b * b_power <= N;
    }
    Weight solve(const Cluster &c, int isolated = -1,
                 const topology::Sites *vertices = nullptr) const {
        Weight w(N);
        auto sites = vertices ? *vertices : cluster_sites(graph, c);
        if (vertices)
            std::sort(sites.begin(), sites.end());
        if (isolated >= 0)
            sites.push_back({{}, isolated});
        Cluster h;
        std::vector<const Source *> ops;
        std::vector<Insertion> placed;
        bool quadratic = false;
        for (auto i : c) {
            if (i.term < weak)
                h.push_back(i);
            else {
                ops.push_back(&derivative[i.term - weak]);
                placed.push_back({-1, i.origin});
                quadratic = i.term >= first_B;
            }
        }
        auto present = [&](const Source &q, Site site) {
            if (q.sites.front().basis != site.basis)
                return false;
            if (!vertices || q.sites.size() == 1)
                return true;
            auto end = q.sites.at(1);
            end.cell = end.cell + site.cell;
            return std::binary_search(sites.begin(), sites.end(), end);
        };
        if (joint)
            for (auto site : sites)
                for (const auto &q : derivative)
                    if (present(q, site) &&
                        (!vertices || ((&q - derivative.data() >= first_B - weak) == contact))) {
                        ops.push_back(&q);
                        placed.push_back({-1, site.cell});
                    }
        bool marker = !ops.empty();
        if (!marker && !(vertices && joint))
            for (auto site : sites)
                for (int j = 0; j < int(components.size()); ++j)
                    if (present(components[j], site)) {
                        ops.push_back(&components[j]);
                        placed.push_back({j, site.cell});
                    }
        if (ops.empty())
            return w;
        const int n = isolated >= 0 && !joint ? 0 : N;
        auto labels = placed;
        if (vertices)
            for (std::size_t i = 0; i < ops.size(); ++i) {
                auto site = ops[i]->sites.front();
                site.cell = site.cell + placed[i].cell;
                auto at = std::find(vertices->begin(), vertices->end(), site);
                if (at == vertices->end())
                    throw std::logic_error("missing graph source vertex");
                labels[i] = {int((marker ? 0 : placed[i].component) * vertices->size() +
                                 (at - vertices->begin())),
                             {}};
            }
        std::optional<Workspace::Lease> lease;
        auto check = [&](std::size_t size, bool stream = false) {
            w.states = size;
            long double estimate =
                sizeof(Complex) * static_cast<long double>(size) * (n + 1) * (5 + ops.size());
            if (stream) {
                long double m = ops.size() + 1;
                estimate = sizeof(Complex) * (n + 1) * (5.L * size + m * m + m);
            }
            if (estimate > budget)
                throw std::length_error("static workspace exceeds max_local_workspace_bytes");
            w.bytes = std::size_t(estimate);
            lease.emplace(workspace, w.bytes);
        };
        std::vector<Real> gap;
        Sparse v;
        std::vector<Sparse> measured;
        if (local) {
            std::vector<Action> bonds, q;
            for (auto i : h)
                bonds.emplace_back(local->terms[i.term], i.origin, sites, tables[i.term].get());
            for (std::size_t i = 0; i < ops.size(); ++i)
                q.emplace_back(ops[i]->factored, placed[i].cell, sites);
            // B enters once. A may enter twice. Equal-time pairs have
            // adjacent insertions with no intervening perturbation.
            Space s(*local, sites, bonds, q, 0, n, limits, false, quadratic ? 1 : 2, !marker);
            w.removed = s.compact ? s.pre_filter_size - s.size() : 0;
            w.compact = s.compact;
            bool stream = !vertices && !marker && s.compact && (isolated >= 0 || n > 0);
            check(s.size(), stream);
            v = s.embed(bonds);
            if (stream) {
                streamed_covariance(w, s, v, q, placed, n);
                return w;
            }
            gap = std::move(s.energies);
            if (marker && !vertices) {
                for (std::size_t i = 0; i < q.size(); ++i)
                    if (!quadratic && sign_bit(parity, placed[i].cell))
                        q[i].scale = -1;
                measured.push_back(s.embed(q));
            } else
                for (const auto &item : q)
                    measured.push_back(s.embed({&item, 1}));
        } else {
            Basis basis(*graph.model, sites, limits);
            check(basis.size);
            gap = reference_energies(graph, basis);
            v = sparse_cluster_operator(graph, h, basis);
            for (std::size_t i = 0; i < ops.size(); ++i) {
                auto endpoints = ops[i]->sites;
                for (auto &s : endpoints)
                    s.cell = s.cell + placed[i].cell;
                std::vector<Eigen::Triplet<Complex>> entries;
                add_embedded(entries, basis, endpoints, ops[i]->dense);
                auto &a = measured.emplace_back(basis.size, basis.size);
                a.setFromTriplets(entries.begin(), entries.end());
                if (!vertices && marker && !quadratic && sign_bit(parity, placed[i].cell))
                    a *= -Real(1);
            }
        }
        if (vertices) {
            if (contact) {
                for (std::size_t i = 1; i < measured.size(); ++i)
                    measured[0] += measured[i];
                differentiate(w, gap, v, measured.front(), true, b_power);
            } else if (marker)
                susceptibility_matrix(w, gap, v, measured, labels, a_power);
            else {
                correlate(w, gap, v, measured, labels, false);
                correlate(w, gap, v, measured, labels, true);
            }
            return w;
        }
        if (marker) {
            for (std::size_t i = 1; i < measured.size(); ++i)
                measured.front() += measured[i];
            differentiate(w, gap, v, measured.front(), quadratic, quadratic ? b_power : a_power);
            if (joint && isolated < 0) {
                if (a_power <= N)
                    w.first.c[a_power] = 0;
                if (2 * a_power <= N)
                    w.second.c[2 * a_power] = 0;
            }
            // A first derivative at nonzero ordering momentum averages to
            // zero in a translation-invariant state. The product of two
            // signs is translation invariant and survives subtraction.
            if (parity != Cell{})
                w.first = Series(N);
        } else
            correlate(w, gap, v, measured, placed, isolated >= 0);
        return w;
    }
    SymmetryInfo plan() {
        symmetry_detail::Input in(graph);
        in.local = local;
        in.interactions = weak;
        in.parity = parity;
        auto matrix = [&](const Source &s) -> Matrix {
            return local ? s.factored.dense(limits.symmetry->max_bytes) : s.dense;
        };
        for (int i = 0; i < int(derivative.size()); ++i) {
            auto &s = derivative[i];
            bool a = i + weak < first_B;
            in.sources.push_back({{a ? -1 : -2, i},
                                  s.sites,
                                  derivative_centers[i],
                                  matrix(s),
                                  joint ? -1 : weak + i,
                                  true,
                                  a});
        }
        for (int i = 0; i < int(components.size()); ++i) {
            auto &s = components[i];
            auto &label = out.components[i];
            in.sources.push_back({{label.channel, i}, s.sites, label.position, matrix(s)});
        }
        in.append = [&](symmetry_detail::Source &t, const auto &, const auto &, bool) {
            int i = int(components.size());
            t.key = {int(out.channels.size()), i};
            Source extra;
            extra.sites = t.sites;
            if (local) {
                extra.factored.sites = t.sites;
                extra.factored.factors.push_back({1, t.matrix, {}});
            } else
                extra.dense = t.matrix;
            components.push_back(std::move(extra));
            out.components.push_back({t.key.first, "", t.center});
        };
        return symmetry_detail::verify(in, limits, "static");
    }
    Weight transport(const Weight &w, const PermutationSymmetry &op) const {
        using namespace symmetry_detail;
        auto &u = *op.action;
        Weight target(N);
        // The first derivative at a nonzero ordering vector has already
        // averaged to zero. Two staggered insertions give a positive sign.
        target.first = w.first;
        target.second = w.second;
        auto images = [&](int i) -> const std::vector<ChannelImage> & {
            return u.channels.at({out.components[i].channel, i});
        };
        for (auto &[key, values] : w.means)
            for (auto &a : images(key)) {
                auto &dest = target.means.try_emplace(a.key.second, values.size()).first->second;
                for (std::size_t i = 0; i < values.size(); ++i)
                    dest[i] += a.factor * conjugate(values[i], u.anti);
            }
        for (auto &[key, values] : w.covariance) {
            for (auto &a : images(key.a))
                for (auto &b : images(key.b)) {
                    HoppingKey k{a.key.second, b.key.second,
                                 rotate(op.rotation, key.displacement) + b.shift - a.shift};
                    auto &dest = target.covariance.try_emplace(k, values.size()).first->second;
                    for (std::size_t i = 0; i < values.size(); ++i)
                        dest[i] += std::conj(a.factor) * b.factor * conjugate(values[i], u.anti);
                }
        }
        return target;
    }
    // Finite source labels are (component, canonical vertex) packed with
    // the current graph width. Curvature has only one summed field channel.
    bool normalize_mode() {
        bool uniform = true;
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(mode[i]) || (i >= graph.model->dimension && mode[i] != 0))
                throw std::invalid_argument("static wavevector outside periodic dimensions");
            mode[i] = std::remainder(mode[i], Real(1));
            if (mode[i] != 0)
                uniform = false;
        }
        return uniform;
    }
    Real phase(Cell d) const {
        Real x = 0;
        for (int k = 0; k < 3; ++k)
            x += mode[k] * d[k];
        x = std::abs(std::remainder(x, Real(1)));
        if (!x)
            return 1;
        if (x == Real(.5))
            return -1;
        return std::cos(2 * std::numbers::pi_v<Real> * x);
    }

    // A static real modulation averages the two opposite momenta. The
    // source phase belongs to its original cell, even for a split bond.
    template <class T, class Moments>
    StaticResult inverse_run(const StaticRequest<T> &req, Progress progress, Moments moments) {
        if (limits.use_symmetry)
            throw std::invalid_argument("abstract_graphs requires translations only");
        const bool uniform = normalize_mode();
        auto opts = req.limits;
        opts.site_clusters = !local;
        opts.max_dense_workspace_bytes = std::min(opts.max_dense_workspace_bytes, budget);
        // The direct passes still supply the contact and any equal-time
        // correlations. Exclude the linear source from their catalogue.
        derivative.erase(derivative.begin(), derivative.begin() + (first_B - weak));
        derivative_centers.erase(derivative_centers.begin(),
                                 derivative_centers.begin() + (first_B - weak));
        first_B = weak;
        StaticResult response = req.B || !components.empty() ? run(progress) : std::move(out);
        response.periodic_dimensions = graph.model->dimension;
        // The first derivative needs the mean only for a uniform field.
        // Each linear insertion already contributes a_power to the order.
        const int shift = 2 * a_power;
        const int n = N - (uniform ? a_power : shift);
        if (n >= 0) {
            auto m = moments(n, opts, progress, uniform);
            response.enumeration.candidates += m.candidates;
            response.enumeration.accepted += m.topologies;
            response.abstract_embeddings += m.embeddings;
            response.abstract_subtractions += m.subtractions;
            response.clusters += m.solves;
            response.compact_solves += m.compact;
            response.max_states = std::max(response.max_states, m.states);
            response.max_workspace = std::max(response.max_workspace, m.workspace);
            response.workers = std::max(response.workers, m.workers);
            if (uniform)
                for (int i = 0; i <= n; ++i) {
                    Complex sum{}, correction{};
                    for (const auto &row : m.means)
                        detail::add_compensated(sum, correction, row[i]);
                    response.derivative.c[i + a_power] =
                        checked_real(sum + correction, "first derivative");
                }
            // H'' contributes separately below. The reduced resolvent
            // (H-E0)^(-1) enters the energy curvature with a minus sign.
            Series correction(N);
            for (const auto &[key, row] : m.moments.at(-1)) {
                Real f = -2 * phase(key.displacement);
                for (int i = shift; i <= N; ++i)
                    detail::add_compensated(response.second_derivative.c[i], correction.c[i],
                                            f * row[i - shift].real());
            }
            response.second_derivative = response.second_derivative + correction;
        }
        response.method = "inverse_moment";
        return response;
    }

    StaticResult graph_run(Progress progress) {
        if (limits.use_symmetry)
            throw std::invalid_argument("abstract_graphs requires translations only");
        graph.terms.resize(weak);
        auto lattice = local ? LocalGraphs(*local).lattice() : topology::spin_lattice(graph);
        bool bond = false;
        for (auto list : {&derivative, &components})
            for (auto &s : *list) {
                lattice.mark(s.sites);
                bond |= s.sites.size() == 2;
            }
        // Unsplit bond insertions can each add a spectator in addition to
        // the ordinary two external visits, even on a zero exchange.
        int extra = bond ? 3 : 1;
        int limit = local ? N + extra : site_order(graph, limits, N, 2 * extra, false).limit;
        topology::Catalogue cat(std::move(lattice), limit, limits, progress);
        out.enumeration.candidates = cat.candidates;
        out.enumeration.accepted = cat.nodes.size();
        bool uniform = normalize_mode();
        struct Task {
            std::size_t id;
            Weight w;
            std::exception_ptr error;
            std::size_t children = 0;
        };
        const auto window = cat.weights(limits);
        const auto weight_space = cat.available();
        bool counted = false;
        for (int pass : {0, 1, 2}) {
            if (pass == 0   ? first_B == weak
                : pass == 1 ? components.empty()
                            : first_B - weak == int(derivative.size()))
                continue;
            bool field = pass != 1;
            contact = pass == 2;
            joint = field;
            // Each pass owns a fresh table. Reserve only the largest live
            // total across passes, including the current final batch.
            glc::detail::inventory_budget retained{weight_space}, batch{weight_space};
            std::vector<std::optional<Weight>> reduced(window.retained);
            auto evaluate = [&](Task &t) {
                auto &node = cat.nodes[t.id];
                auto sites = node.sites;
                std::sort(sites.begin(), sites.end());
                int width = sites.size();
                auto h = topology::internal(graph, sites);
                auto &w = t.w;
                w = solve(h, -1, &node.sites);
                Real scale = std::max(topology::largest(w.first.c), topology::largest(w.second.c));
                for (auto &[k, row] : w.means)
                    scale = std::max(scale, topology::largest(row));
                for (auto &[k, row] : w.covariance)
                    scale = std::max(scale, topology::largest(row));
                cat.children(node, [&](const topology::Child &child) {
                    ++t.children;
                    int size = child.into.size();
                    auto map = [&](int a) { return (a / size) * width + child.into.at(a % size); };
                    auto &sub = reduced[child.index].value();
                    w.first = w.first - sub.first;
                    w.second = w.second - sub.second;
                    auto subtract = [&](auto &table, auto key, const Coefficients &row) {
                        auto &sum = table.try_emplace(key, N + 1).first->second;
                        for (int i = 0; i <= N; ++i)
                            sum[i] -= row[i];
                    };
                    for (auto &[k, row] : sub.means)
                        subtract(w.means, map(k), row);
                    for (auto &[k, row] : sub.covariance)
                        subtract(w.covariance, HoppingKey{map(k.a), map(k.b), {}}, row);
                });
                int minimum = std::max(0, width - extra);
                auto clear = [&](auto &row) { topology::forbid_powers(row, minimum, scale); };
                clear(w.first.c);
                clear(w.second.c);
                for (auto &[k, row] : w.means)
                    clear(row);
                for (auto &[k, row] : w.covariance)
                    clear(row);
            };
            auto emit = [&](Task &t, std::size_t id) {
                auto &node = cat.nodes[id];
                auto &w = t.w;
                int width = node.sites.size();
                out.abstract_subtractions += t.children;
                out.max_workspace = std::max(out.max_workspace, w.bytes);
                out.max_states = std::max(out.max_states, w.states);
                out.compact_solves += w.compact;
                out.removed_source_rows += w.removed;
                out.clusters += w.states != 0;
                std::size_t count = 0;
                cat.visit(node, [&](const topology::Sites &s) {
                    ++count;
                    for (auto &[k, row] : w.covariance) {
                        auto d = s[k.b % width].cell - s[k.a % width].cell;
                        if (field) {
                            Real f = phase(d);
                            for (int i = std::max(0, width - extra); i <= N; ++i)
                                out.second_derivative.c[i] += f * row[i].real();
                        } else {
                            HoppingKey key{k.a / width, k.b / width, d};
                            auto &dest = out.covariance.try_emplace(key, N + 1).first->second;
                            for (int i = std::max(0, width - extra); i <= N; ++i)
                                dest[i] += row[i];
                        }
                    }
                });
                if (!counted)
                    out.abstract_embeddings += count;
                if (contact)
                    out.second_derivative = out.second_derivative + Real(count) * w.second;
                if (uniform)
                    out.derivative = out.derivative + Real(count) * w.first;
                for (auto &[k, row] : w.means)
                    for (int i = std::max(0, width - extra); i <= N; ++i)
                        out.means[k / width][i] += Real(count) * row[i];
                const bool keep = id < window.retained;
                if (!keep && (id - window.retained) % window.final_batch == 0)
                    batch = retained;
                auto &live = keep ? retained : batch;
                live.take(1, 512);
                live.take(2 + w.covariance.size() + w.means.size(), 128 + (N + 1) * sizeof(Complex));
                if (live.remaining < cat.available())
                    cat.charge(cat.available() - live.remaining);
                if (keep)
                    reduced[id] = std::move(w);
            };
            topology::execute<Task>(
                cat, limits, [&](std::size_t i) { return Task{i, Weight(N), {}}; }, evaluate, emit);
            counted = true;
        }
        out.workers = cat.workers;
        return std::move(out);
    }
    StaticResult run(Progress progress) {
        const auto requested = int(components.size());
        out.periodic_dimensions = graph.model->dimension;
        out.means.resize(requested, Coefficients(N + 1));
        if (limits.abstract_graphs)
            return graph_run(progress);
        auto add = [&](const Weight &w) {
            out.derivative = out.derivative + w.first;
            out.second_derivative = out.second_derivative + w.second;
            add_rows(out.covariance, w.covariance, 1);
            for (auto &[i, row] : w.means)
                if (i < requested)
                    for (int n = 0; n <= N; ++n)
                        out.means[i][n] += row[n];
            ++out.clusters;
            out.compact_solves += w.compact;
            out.removed_source_rows += w.removed;
            out.max_states = std::max(out.max_states, w.states);
            out.max_workspace = std::max(out.max_workspace, w.bytes);
        };
        if (joint)
            graph.terms.resize(weak);
        SymmetryInfo symmetry;
        if (limits.use_symmetry) {
            symmetry = plan();
            if (limits.symmetry->inspect_only) {
                out.components.resize(requested);
                return std::move(out);
            }
        }
        std::size_t reuse = 0;
        if (joint || !components.empty())
            for (int a = 0; a < int(graph.model->atoms.size()); ++a)
                add(solve({}, a));
        auto filter = [&](const Cluster &c) {
            return allowed(c) &&
                   (!bridges || leaves_possible(graph, c, N, 2, out.rejected_extensions));
        };
        // Enumeration has its own marker rules. Preserve the requested
        // state-space reductions inside each finite problem.
        auto enumeration = limits;
        enumeration.selection_rules = false;
        auto clusters = enumerate_clusters(graph, N + (joint || derivative.empty() ? 0 : 2), enumeration,
                                           progress, true, false, nullptr, filter,
                                           {.concurrent_filter = true, .stats = &out.enumeration});
        if (bridges)
            out.pruned_bridges = prune_bridges(clusters, graph, N, true);
        auto rooted = [&](const Cluster &c) { return c.back().term >= weak; };
        if (!joint && components.empty())
            std::erase_if(clusters, [&](const Cluster &c) { return !rooted(c); });
        if (symmetry.operations.size() > 1)
            symmetry_detail::collate_orbits(graph, symmetry, clusters, limits.symmetry->max_bytes);
        std::map<Cluster, Weight> previous;
        glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
        storage.clusters(clusters);
        std::optional<LocalGraphs> graphs;
        if (joint && limits.high_field_graphs && limits.kernel_cache_bytes)
            graphs.emplace(*local);
        // A finite scalar kernel is independent of the embedding if all
        // site colors, field signs and oriented interactions agree.
        std::map<GraphKey, Weight> cache;
        std::size_t used_bytes = 0;
        int workers = 1;
#ifdef GLC_HAVE_OPENMP
        workers = limits.threads;
#endif
        for (std::size_t i = 0; i < clusters.size();) {
            std::size_t b = 1,
                        cap = limits.worker_batch_size ? limits.worker_batch_size : workers * 2;
            while (b < cap && i + b < clusters.size() &&
                   clusters[i + b].size() == clusters[i].size())
                ++b;
            if (i == 0 || clusters[i].size() != clusters[i - 1].size()) {
                cache.clear();
                used_bytes = 0;
            }
            auto images = symmetry_detail::group(graph, symmetry, clusters, i, b);
            std::vector<int> active;
            std::vector<const Weight *> saved(b);
            std::vector<Weight *> fresh(b);
            for (int j = 0; j < int(b); ++j) {
                if (images[j].op)
                    continue;
                if (graphs) {
                    auto &c = clusters[i + j];
                    auto key = (*graphs)(c, cluster_sites(graph, c), parity).key;
                    std::size_t bytes = sizeof(Weight) + key.capacity() * sizeof(int) +
                                        2 * (N + 1) * sizeof(Real) + 128;
                    auto it = cache.find(key);
                    if (it != cache.end()) {
                        saved[j] = &it->second;
                        continue;
                    }
                    if (bytes <= limits.kernel_cache_bytes - used_bytes) {
                        used_bytes += bytes;
                        fresh[j] = &cache.try_emplace(std::move(key), N).first->second;
                    }
                }
                active.push_back(j);
            }
            int threads = std::max(1, std::min(workers, int(active.size()))), used = 1;
            std::vector<std::exception_ptr> errors(b);
            std::vector<std::optional<Weight>> jobs(b);
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(dynamic)
#endif
            for (int k = 0; k < int(active.size()); ++k) {
                int j = active[k];
#ifdef GLC_HAVE_OPENMP
                if (!k)
                    used = omp_get_num_threads();
#endif
                try {
                    jobs[j] = solve(clusters[i + j]);
                    if (fresh[j])
                        *fresh[j] = *jobs[j];
                } catch (...) {
                    errors[j] = std::current_exception();
                }
            }
            (void)threads;
            out.workers = std::max(out.workers, used);
            for (auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
            for (std::size_t j = 0; j < b; ++j) {
                if (saved[j]) {
                    jobs[j] = *saved[j];
                    ++out.graph_hits;
                }
                if (images[j].op) {
                    jobs[j] = transport(jobs[images[j].parent].value(),
                                        symmetry.operations[images[j].op]);
                    ++reuse;
                }
            }
            for (std::size_t j = 0; j < b; ++j) {
                auto &w = *jobs[j];
                const auto &c = clusters[i + j];
                for (auto &sub : local && limits.high_field_graphs ? local_children(graph, c)
                                                                  : proper_subsets(c)) {
                    if (rooted(c) != rooted(sub))
                        continue;
                    auto it = previous.find(canonicalize(graph, sub).terms);
                    if (it != previous.end())
                        w.subtract(it->second);
                }
                // Source markers have zero cost here. All distinct
                // perturbations must occur in a linked monomial.
                const auto minimum = std::size_t(std::count_if(
                    c.begin(), c.end(), [&](const auto &i) { return i.term < weak; }));
                auto clear = [minimum](auto &values) {
                    std::fill_n(values.begin(), std::min(minimum, values.size()), 0);
                };
                clear(w.first.c);
                clear(w.second.c);
                for (auto &[key, values] : w.covariance)
                    clear(values);
                for (auto &[key, values] : w.means)
                    clear(values);
                if (bridges) {
                    // Both field insertions are onsite. Below this degree
                    // the support is forbidden even in a cyclic lattice.
                    auto first = bridge_minimum(graph, c, false);
                    auto second = bridge_minimum(graph, c, true);
                    std::fill_n(w.first.c.begin(), std::min(w.first.c.size(), first + a_power), 0);
                    std::fill_n(w.second.c.begin(),
                                std::min(w.second.c.size(), second + 2 * a_power), 0);
                }
                add(w);
                if (saved[j] || images[j].op) {
                    --out.clusters;
                    out.compact_solves -= w.compact;
                    out.removed_source_rows -= w.removed;
                }
                if (c.size() < clusters.back().size()) {
                    storage.key(previous, c);
                    storage.payload(w.first);
                    storage.payload(w.second);
                    storage.payload(w.covariance);
                    storage.payload(w.means);
                    previous.emplace(c, std::move(w));
                }
            }
            i += b;
        }
        if (int(components.size()) > requested) {
            out.components.resize(requested);
            std::erase_if(out.covariance, [&](const auto &entry) {
                return entry.first.a >= requested || entry.first.b >= requested;
            });
        }
        symmetry_detail::reused(limits, "static", reuse);
        return std::move(out);
    }
};
} // namespace
void finite_curvature(const std::vector<Real> &gap, const Sparse &v, const Sparse &q,
                      Series &energy, Series &first, Series &second) {
    Weight w(int(energy.order()));
    differentiate(w, gap, v, q, false, 0, &energy);
    first = std::move(w.first);
    second = std::move(w.second);
    // The intensive calculation counts the uniform vacuum once per cell.
    first.c[0] = 0;
}

// For a diagonal probe all moments follow from one probability series per
// configuration. Subtract the vacuum value at each vertex before contracting
// to keep unoccupied spectators exactly zero.
std::vector<Matrix> finite_diagonal_covariance(const Prepared &p, const product_layout &basis,
                                               const site_rows &states,
                                               const std::vector<Real> &gap, const Sparse &v,
                                               std::size_t N, std::vector<Vector> &mean) {
    int d = int(basis.sites.size());
    auto psi = finite_vacuum_state(gap, v, N);
    std::vector<Matrix> c(N + 1, Matrix::Zero(d, d));
    mean.assign(N + 1, Vector::Zero(d));
    std::vector<std::pair<int, Real>> entries;
    for (int i = 1; i < int(gap.size()); ++i) {
        const product_id state = states.label(i);
        entries.clear();
        for (int a = 0; a < d; ++a) {
            const Matrix &q = p.q_onsite[basis.sites[a].basis];
            int l = basis.digit(state, a);
            if (l)
                entries.emplace_back(a, (q(l, l) - q(0, 0)).real());
        }
        for (std::size_t n = 2; n <= N; ++n) {
            Real prob = 0;
            for (std::size_t k = 1; k < n; ++k)
                prob += std::real(std::conj(psi[k][i]) * psi[n - k][i]);
            if (!prob)
                continue;
            for (auto [a, x] : entries) {
                mean[n][a] += x * prob;
                for (auto [b, y] : entries)
                    c[n](a, b) += x * y * prob;
            }
        }
    }
    for (std::size_t n = 4; n <= N; ++n)
        for (std::size_t k = 2; k <= n - 2; ++k)
            c[n].noalias() -= mean[k] * mean[n - k].adjoint();
    return c;
}

// Off-diagonal probes join two different vacuum-wavefunction amplitudes.
// Stream local transitions between compact states instead of materializing
// Q_a or one product-space matrix per measured separation. For a=b form
// the local square before projecting. Its intermediate level may be outside
// the reachable vacuum sector.
std::vector<Matrix> finite_onsite_covariance(const Prepared &p, const product_layout &basis,
                                             const site_rows &states,
                                             const std::vector<Real> &gap, const Sparse &v,
                                             std::size_t N, std::vector<Vector> &mean) {
    const int d = int(basis.sites.size()), rows = int(gap.size()), last = int(N);
    auto psi = finite_vacuum_state(gap, v, N);
    std::vector<Matrix> c(N + 1, Matrix::Zero(d, d));
    mean.assign(N + 1, Vector::Zero(d));
    // Use D=Q-<0|Q|0>. The caller restores the bare mean and variance
    // exactly once per basis site. Distinct-site products have zero bare part.
    struct Step {
        product_id offset;
        Complex value;
    };
    using Moves = std::vector<std::vector<Step>>;
    std::vector<Moves> single(d), square(d);
    for (int a = 0; a < d; ++a) {
        Matrix h = p.q_onsite[basis.sites[a].basis];
        Complex h00 = h(0, 0);
        h.diagonal().array() -= h00;
        auto prepare = [&](Moves &moves, const Matrix &op) {
            moves.resize(op.cols());
            for (int k = 0; k < op.cols(); ++k)
                for (int j = 0; j < op.rows(); ++j)
                    if (op(j, k) != Complex{})
                        moves[k].push_back({(j - k) * basis.strides[a], op(j, k)});
        };
        prepare(single[a], h);
        Matrix h2 = h.adjoint() * h;
        Complex variance = h2(0, 0);
        h2.diagonal().array() -= variance;
        prepare(square[a], h2);
    }
    std::vector<int> first(rows, last + 1);
    for (int i = 0; i < rows; ++i)
        for (int n = 0; n <= last; ++n)
            if (psi[n][i] != Complex{}) {
                first[i] = n;
                break;
            }
    std::vector<int> digit(d);
    for (int i = 0; i < rows; ++i) {
        if (2 * first[i] > last)
            continue;
        const product_id state = states.label(i);
        for (int a = 0; a < d; ++a)
            digit[a] = basis.digit(state, a);
        // Each product is Hermitian. Count the conjugate pair once, using
        // the earliest nonzero power to choose its source and bound the sum.
        auto add = [&](int a, int b, product_id offset, Complex element) {
            const int j = states.find(state + offset);
            if (j < 0 || first[j] + first[i] > last || first[j] < first[i] ||
                (first[j] == first[i] && j < i))
                return;
            if (i != j)
                element *= 2;
            for (int k = first[i]; k <= last - first[j]; ++k) {
                auto amplitude = element * psi[k][i];
                if (amplitude == Complex{})
                    continue;
                for (int l = first[j]; l <= last - k; ++l) {
                    Real weight = std::real(std::conj(psi[l][j]) * amplitude);
                    if (b < 0)
                        mean[k + l][a] += weight;
                    else
                        c[k + l](a, b) += weight;
                }
            }
        };
        for (int a = 0; a < d; ++a) {
            for (auto x : square[a][digit[a]])
                add(a, a, x.offset, x.value);
            for (auto x : single[a][digit[a]]) {
                add(a, -1, x.offset, x.value);
                for (int b = a + 1; b < d; ++b)
                    for (auto y : single[b][digit[b]])
                        add(a, b, x.offset + y.offset, x.value * y.value);
            }
        }
    }
    for (int n = 1; n <= last; ++n) {
        for (int a = 0; a < d; ++a)
            for (int b = a + 1; b < d; ++b)
                c[n](b, a) = c[n](a, b);
        for (int k = 1; k < n; ++k)
            c[n].noalias() -= mean[k] * mean[n - k].adjoint();
    }
    return c;
}

namespace {
// A failed eligibility test can select interactions before enumeration.
// Once work starts, never reinterpret a numerical, reference or budget error.
bool select_static_sites(const Model &m, const Reference &ref, const StaticRequest<Observable> &req,
                         std::optional<Prepared> &linear) {
    const bool forced = req.limits.site_clusters;
    if (req.limits.abstract_graphs ||
        (!forced && (!req.limits.automatic_ising_sites || ref.kind != Reference::Kind::Ising)))
        return false;
    auto unavailable = [forced](const char *reason) {
        if (forced)
            throw std::invalid_argument(reason);
        return false;
    };
    if (req.parity != Cell{})
        return unavailable("use interaction clusters for spatially modulated Ising fields");
    if (!req.limits.site_graphs || req.limits.require_site_certificate)
        return unavailable(
            "static site measurements require site_graphs and ordinary reference screening");
    if (req.correlations.size() > 1)
        return unavailable("site static_structure supports one onsite channel, "
                           "use interaction clusters for more");
    if (req.A) {
        if (!req.A->enabled)
            throw std::invalid_argument("missing site observable");
        linear = prepare_zero_temperature(m, *req.A, ref);
        // A single insertion can supply at most one endpoint. The two field
        // insertions together can save two visits, so N+1 active sites suffice.
        for (int j = 0; j < int(m.bonds.size()); ++j) {
            int da = m.atoms[m.bonds[j].a].twice_spin + 1;
            const Matrix &a = linear->q_bonds[j];
            for (int i = 0; i < a.rows(); ++i)
                for (int k = 0; k < a.cols(); ++k)
                    if (i % da != k % da && i / da != k / da && a(i, k) != Complex{})
                        return unavailable("site response requires A to change at most one "
                                           "endpoint, use interaction clusters");
        }
    }
    return true;
}

StaticResult site_static(const Model &m, const Reference &ref, std::size_t N,
                         const StaticRequest<Observable> &req, const Progress &progress,
                         std::optional<Prepared> linear) {
    auto limits = req.limits;
    limits.site_clusters = true;
    StaticResult out;
    out.used_sites = true;
    out.periodic_dimensions = m.dimension;
    out.derivative = Series(N);
    out.second_derivative = Series(N);
    auto track = [&](const GroundResult &r) {
        out.max_states = std::max(out.max_states, r.largest_cluster_states);
        out.workers = std::max(out.workers, r.worker_threads);
        out.enumeration.workers = std::max(out.enumeration.workers, r.enumeration.workers);
        out.enumeration.candidates += r.enumeration.candidates;
        out.enumeration.accepted += r.enumeration.accepted;
        out.clusters += r.batched_kernels;
        out.graph_hits += r.cache.hits;
    };
    auto checked = [&](const Observable &q) {
        if (!q.enabled)
            throw std::invalid_argument("missing site observable");
        return prepare_zero_temperature(m, q, ref);
    };
    auto perform = [&](Prepared p, bool curvature, bool off_diagonal = false) {
        center_site_perturbation(p);
        SiteMeasurements measurement;
        measurement.curvature = curvature;
        measurement.workspace_bytes = req.workspace_bytes;
        if (symmetry_detail::enabled(limits) && limits.symmetry->inspect_only) {
            symmetry_detail::spin_plan(p, limits, curvature ? "site_curvature" : "site_covariance",
                                       false);
            return;
        }
        auto inventory = site_inventory(p);
        auto g = induced_site_graphs(p, inventory, N, limits, false, curvature || off_diagonal,
                                     progress, &measurement);
        track(g);
        out.max_workspace = std::max(out.max_workspace, measurement.largest_workspace);
        if (curvature) {
            for (int n = 0; n <= int(N); ++n) {
                if (n >= req.a_power)
                    out.derivative.c[n] = g.expectation.c[n - req.a_power];
                if (n >= 2 * req.a_power)
                    out.second_derivative.c[n] = measurement.second.c[n - 2 * req.a_power];
            }
        } else {
            out.covariance = std::move(measurement.covariance);
            out.means = std::move(measurement.means);
            if (limits.compact_states)
                out.compact_solves += g.batched_kernels;
        }
    };
    if (linear)
        perform(std::move(*linear), true);
    if (req.B) {
        if (!req.B->enabled)
            throw std::invalid_argument("missing site observable");
        if (symmetry_detail::enabled(limits) && limits.symmetry->inspect_only)
            symmetry_detail::spin_plan(checked(*req.B), limits, "site_contact", false);
        else {
            auto contact = zero_temperature(m, *req.B, ref, N, limits, false, progress);
            track(contact);
            for (int n = req.b_power; n <= int(N); ++n)
                out.second_derivative.c[n] += contact.expectation.c[n - req.b_power];
        }
    }
    for (const auto &q : req.correlations) {
        auto p = checked(q);
        for (const auto &x : p.q_bonds)
            if (!x.isZero(0))
                throw std::invalid_argument("static_structure requires onsite probes");
        out.channels.push_back(q.name);
        bool off_diagonal = false;
        for (int a = 0; a < int(m.atoms.size()); ++a) {
            Matrix off = p.q_onsite[a];
            off.diagonal().setZero();
            off_diagonal |= !off.isZero(0);
            out.components.push_back({0, "spin_" + std::to_string(a), m.atoms[a].position});
        }
        perform(p, false, off_diagonal);
    }
    return out;
}
} // namespace
StaticResult static_response(const CompiledModel &m, std::size_t N,
                             const StaticRequest<LocalProbe> &req, Progress progress) {
    Driver d(req, N);
    d.local = &m;
    d.tables = bond_tables(m, d.limits.kernel_cache_bytes);
    auto geometry = m.geometry();
    d.graph.model = &geometry;
    for (const auto &op : m.terms)
        d.graph.terms.push_back({-1, op.sites, {}, {}});
    d.sources(req, [&](const LocalProbe &q, auto insert) {
        if (q.components.empty())
            throw std::invalid_argument("empty static probe");
        for (const auto &item : q.components) {
            auto op = local_detail::rotate_component(m, item, geometry.dimension);
            insert(Source{op.sites, {}, std::move(op)}, item.id, item.position);
        }
    });
    if (req.limits.abstract_graphs && req.A && req.method != "direct")
        return d.inverse_run(req, progress, [&](int n, Limits opts, Progress report, bool means) {
            return experimental::ground_moments(m, n, {*req.A}, {-1}, opts, std::move(report), means);
        });
    d.joint = req.limits.reuse_response && req.A && !req.B && req.correlations.empty() &&
              std::all_of(d.derivative.begin(), d.derivative.end(),
                          [](const Source &s) { return s.sites.size() == 1; });
    d.bridges = d.joint && req.limits.selection_rules && odd_bridge_factors(m);
    return d.run(std::move(progress));
}
StaticResult static_response(const Model &m, const Reference &ref, std::size_t N,
                             const StaticRequest<Observable> &req, Progress progress) {
    if (ref.has_auxiliary_field())
        throw std::invalid_argument("auxiliary_field does not support static response");
    std::optional<Prepared> linear;
    const bool sites = select_static_sites(m, ref, req, linear);
    Driver d(req, N, sites);
    if (sites)
        return site_static(m, ref, N, req, progress, std::move(linear));
    linear.reset();
    d.graph = prepare_zero_temperature(m, {}, ref);
    if (req.limits.abstract_graphs)
        center_site_perturbation(d.graph);
    d.sources(req, [&](const Observable &q, auto insert) {
        if (!q.enabled)
            throw std::invalid_argument("empty static probe");
        auto p = prepare_zero_temperature(m, q, ref);
        for (int a = 0; a < int(p.q_onsite.size()); ++a)
            if (!p.q_onsite[a].isZero(0))
                insert(Source{{{{}, a}}, p.q_onsite[a], {}}, "spin_" + std::to_string(a),
                       m.atoms[a].position);
        for (int j = 0; j < int(p.q_bonds.size()); ++j)
            if (!p.q_bonds[j].isZero(0)) {
                const auto &b = m.bonds[j];
                insert(Source{{{{}, b.a}, {b.displacement, b.b}}, p.q_bonds[j], {}},
                       "bond_" + std::to_string(j),
                       (m.atoms[b.a].position + m.atoms[b.b].position +
                        symmetry_detail::vec(b.displacement)) /
                           2);
            }
    });
    if (req.limits.abstract_graphs && req.A && req.method != "direct")
        return d.inverse_run(req, progress, [&](int n, Limits opts, Progress report, bool means) {
            return experimental::ground_moments(m, ref, n, {*req.A}, {-1}, opts, std::move(report), means);
        });
    return d.run(std::move(progress));
}
std::vector<Complex> StaticResult::correlation(int a, int b, Cell delta) const {
    if (a < 0 || b < 0 || a >= int(means.size()) || b >= int(means.size()))
        throw std::invalid_argument("static pair component index out of range");
    for (int i = 0; i < 3; ++i)
        if (i >= periodic_dimensions && delta[i])
            throw std::invalid_argument("static pair outside periodic dimensions");
    auto &x = means[a], &y = means[b];
    const auto it = covariance.find({a, b, delta});
    auto count = std::min(x.size(), y.size());
    if (it != covariance.end())
        count = std::min(count, it->second.size());
    if (!count)
        throw std::invalid_argument("static pair needs nonempty component series");
    std::vector<Complex> result(count);
    for (std::size_t n = 0; n < count; ++n) {
        if (it != covariance.end())
            result[n] = it->second[n];
        for (std::size_t k = 0; k <= n; ++k)
            result[n] += std::conj(x[k]) * y[n - k];
    }
    return result;
}

std::vector<Matrix> StaticResult::tensor(Vec3 q) const {
    if (!q.allFinite())
        throw std::invalid_argument("nonfinite momentum");
    std::vector<Matrix> result(derivative.c.size(), Matrix::Zero(channels.size(), channels.size()));
    for (const auto &[key, c] : covariance) {
        const auto &l = components.at(key.a), &r = components.at(key.b);
        Vec3 delta = r.position - l.position;
        for (int i = 0; i < 3; ++i)
            delta[i] += key.displacement[i];
        auto phase = std::polar(Real(1), 2 * std::numbers::pi_v<Real> * q.dot(delta));
        for (std::size_t n = 0; n < c.size(); ++n)
            result.at(n)(l.channel, r.channel) += phase * c[n];
    }
    for (const auto &row : result)
        if (!row.allFinite() || (row - row.adjoint()).norm() > 1e-10L * (1 + row.norm()))
            throw std::runtime_error("non-Hermitian static covariance");
    return result;
}
} // namespace glc
