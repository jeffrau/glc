#include "pair_target.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>

namespace glc {
namespace {
using Polynomial = std::vector<Matrix>;

Polynomial product(const Polynomial &a, const Polynomial &b) {
    Polynomial result(a.size(), Matrix::Zero(a[0].rows(), b[0].cols()));
    for (std::size_t n = 0; n < result.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            result[n].noalias() += a[k] * b[n - k];
    return result;
}

// Solve A X = Y for an identity constant term, preserving multiplication order.
Polynomial solve_unit(const Polynomial &a, Polynomial y) {
    for (std::size_t n = 1; n < y.size(); ++n)
        for (std::size_t k = 1; k <= n; ++k)
            y[n].noalias() -= a[k] * y[n - k];
    return y;
}

// Solve the PCAT normalization and intertwining equations directly. If
// B is the Schur pivot and G = Omega^* Omega, the same gauge as project()
// is R = S B, S = sqrt(B^-* G B^-1). R^* R = G fixes the Hermitian
// part at each order. The anti-Hermitian part is already fixed by
// R_n - S_n, which contains only lower S and known B. This avoids three
// polynomial inversions and forming powers of a mostly empty metric.
template <class Scalar>
Polynomial endpoint_project(const SectorFrame &frame, const Polynomial &pivot) {
    using M = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    int d = frame.effective.front().rows(), order = frame.effective.size() - 1;
    auto convert = [](const Matrix &x) -> M {
        if constexpr (std::is_same_v<Scalar, Real>)
            return x.real();
        else
            return x;
    };
    std::vector<M> b, a, r(order + 1), h(order + 1), s(order + 1);
    for (auto &x : pivot)
        b.push_back(convert(x));
    for (auto &x : frame.effective)
        a.push_back(convert(x));
    // The bare energies are diagonal. Remove the common energy exactly
    // from the intertwiner, particularly important for degenerate bands.
    h[0] = a[0];
    r[0] = s[0] = M::Identity(d, d);
    std::vector<bool> active(order + 1);
    auto nonzero = [](const M &x) { return (x.array() != Scalar{}).any(); };
    bool degenerate = (a[0].diagonal().array() == a[0](0, 0)).all();
    for (int n = 1; n <= order; ++n) {
        // For a degenerate H0 the last rotation cancels identically.
        if (n < order || !degenerate) {
            M gram = convert(frame.metric_delta[n]);
            M known = b.empty() ? M::Zero(d, d).eval() : b[n];
            for (int k = 1; k < n; ++k) {
                if (active[k] && active[n - k])
                    gram.noalias() -= r[k].adjoint() * r[n - k];
                if (!b.empty() && nonzero(b[n - k]) && nonzero(s[k]))
                    known.noalias() += s[k] * b[n - k];
            }
            r[n] = (gram + known - known.adjoint()) * Scalar(.5);
            active[n] = nonzero(r[n]);
            if (!b.empty())
                s[n] = r[n] - known;
        }
        h[n] = a[n];
        if (!degenerate)
            for (int j = 0; j < d; ++j)
                for (int i = 0; i < d; ++i)
                    h[n](i, j) += r[n](i, j) * (a[0](j, j) - a[0](i, i));
        for (int k = 1; k < n; ++k)
            if (active[k]) {
                h[n].noalias() += r[k] * a[n - k];
                h[n].noalias() -= h[n - k] * r[k];
            }
        if ((h[n] - h[n].adjoint()).norm() > 1e-9L * (1 + h[n].norm()))
            throw std::runtime_error("endpoint effective Hamiltonian lost Hermiticity");
    }
    Polynomial result;
    for (auto &x : h)
        result.emplace_back(x.template cast<Complex>());
    return result;
}

Polynomial endpoint_project(const SectorFrame &frame, const Polynomial &pivot) {
    auto real = [](const Polynomial &p) {
        return std::all_of(p.begin(), p.end(),
                           [](auto &x) { return (x.imag().array() == 0).all(); });
    };
    if (real(frame.effective) && real(frame.metric_delta) && real(pivot))
        return endpoint_project<Real>(frame, pivot);
    return endpoint_project<Complex>(frame, pivot);
}
} // namespace

// The physical columns are F B^-1, with B the Schur complement of the
// combined lower-sector block. Only the overlap uses lower dressed states.
Polynomial pair_detail::project(SectorFrame &f, const Polynomial &lower, int offset, bool reduce) {
    const auto count = f.effective[0].rows();
    Polynomial ll, ls, sl;
    for (std::size_t n = 0; n < lower.size(); ++n) {
        ll.push_back(lower[n].topRows(offset));
        ls.push_back(f.overlap[n].topRows(offset));
        sl.push_back(lower[n].middleRows(offset, count));
    }
    // Some components contain no lower states. When either transfer
    // vanishes identically, the Schur complement is the identity.
    auto zero = [](const Polynomial &p) {
        return std::all_of(p.begin(), p.end(),
                           [](const Matrix &x) { return (x.array() == Complex{}).all(); });
    };
    if (offset == 0 || zero(sl) || zero(ls)) {
        if (reduce && f.transitions.empty())
            return endpoint_project(f, {});
        Polynomial root;
        auto h =
            hermitian_sector(f.effective, f.metric_delta, f.transitions.empty() ? nullptr : &root);
        if (!f.transitions.empty()) {
            for (auto &x : root)
                x.adjointInPlace();
            f.transitions = product(root, f.transitions);
        }
        return h;
    }
    auto pivot = product(sl, solve_unit(ll, std::move(ls)));
    for (auto &x : pivot)
        x = -x;
    pivot[0].setIdentity();
    if (reduce && f.transitions.empty())
        return endpoint_project(f, pivot);
    Polynomial identity(lower.size(), Matrix::Zero(count, count));
    identity[0].setIdentity();
    auto inverse = solve_unit(pivot, std::move(identity));
    auto adjoint = inverse;
    for (auto &x : adjoint)
        x.adjointInPlace();
    f.metric_delta[0].setIdentity();
    auto metric = product(product(adjoint, f.metric_delta), inverse);
    metric[0].setZero();
    Polynomial inverse_root;
    auto h = hermitian_sector(product(product(pivot, f.effective), inverse), metric,
                              f.transitions.empty() ? nullptr : &inverse_root);
    if (!f.transitions.empty()) {
        // The same isometry as for h, T = Omega B^-1 G'^-1/2.
        auto right = product(inverse, inverse_root);
        for (auto &x : right)
            x.adjointInPlace();
        f.transitions = product(right, f.transitions);
    }
    return h;
}

namespace {
// A zero denominator is harmless in a strictly disconnected invariant
// component. Screen all reachable states, even beyond the requested order.
void screen(const std::vector<Real> &energy, const Sparse &v,
            const std::array<std::vector<int>, 3> &states, std::size_t order) {
    const int d = energy.size();
    std::vector<int> component(d, -1), grade(d, -1), queue;
    for (int s = 0; s < 3; ++s)
        for (int i : states[s])
            grade[i] = s;
    for (int i = 0; i < d; ++i) {
        if (component[i] >= 0)
            continue;
        component[i] = i;
        queue.assign(1, i);
        for (std::size_t j = 0; j < queue.size(); ++j)
            for (Sparse::InnerIterator entry(v, queue[j]); entry; ++entry) {
                int x = entry.row();
                if (entry.value() != Complex{} && component[x] < 0) {
                    component[x] = i;
                    queue.push_back(x);
                }
            }
    }
    for (int s = 0; s < 3; ++s)
        for (int a : states[s])
            for (int x = 0; x < d; ++x) {
                if (grade[x] == s || component[a] != component[x])
                    continue;
                Real scale = std::max(std::abs(energy[a]), std::abs(energy[x]));
                if (std::abs(energy[a] - energy[x]) <= 1e-13L * scale) {
                    std::ostringstream msg;
                    msg.precision(std::numeric_limits<Real>::max_digits10);
                    msg << "two-particle resonance in sector " << s << " at requested order "
                        << order << ": retained mask " << a << " (energy " << energy[a]
                        << "), excluded mask " << x << " (energy " << energy[x] << "), tolerance "
                        << 1e-13L * scale
                        << ". Connected levels without a separation proof. A nonzero mixing "
                           "amplitude has not been established.";
                    throw std::runtime_error(msg.str());
                }
            }
}
} // namespace

void subtract_lift(Matrix &w, const Matrix &h, const std::vector<std::pair<int, int>> &pairs) {
    // Four contractions of the two symmetrized one-particle states.
    // Each equal-site endpoint contributes a normalization of 1/sqrt(2).
    for (std::size_t a = 0; a < pairs.size(); ++a) {
        auto [i, j] = pairs[a];
        for (std::size_t b = 0; b < pairs.size(); ++b) {
            auto [k, l] = pairs[b];
            Complex lift = 0;
            if (j == l)
                lift += h(i, k);
            if (j == k)
                lift += h(i, l);
            if (i == l)
                lift += h(j, k);
            if (i == k)
                lift += h(j, l);
            if (i == j && k == l)
                lift /= 2;
            else if (i == j || k == l)
                lift /= std::sqrt(Real(2));
            w(a, b) -= lift;
        }
    }
}

FinitePair finite_pair(const Basis &basis, const std::vector<Real> &energy, const Sparse &v,
                       std::size_t order, std::vector<Sparse> probes, std::size_t *skipped) {
    if (basis.sites.empty() || energy.size() != std::size_t(basis.size))
        throw std::invalid_argument("finite pair needs a matching nonempty product basis");
    PairBasis full;
    full.states[0] = {0};
    full.states[1] = basis.strides;
    for (int i = 0; i < int(basis.sites.size()); ++i)
        for (int j = i + (basis.dims[i] == 2); j < int(basis.sites.size()); ++j) {
            full.pairs.emplace_back(i, j);
            full.states[2].push_back(basis.strides[i] + basis.strides[j]);
        }
    if (skipped) {
        full.skipped = skipped;
        partition_sectors(full, v);
        if (probes.empty()) {
            // Prove separation on the entire product space BEFORE trimming.
            // Each folded segment returns through a retained state. Include
            // lower sectors too, since PCAT needs their cross overlaps.
            screen(energy, v, full.states, order);
            full.separation = Separation::spin;
            full.distance.assign(basis.size, basis.size + 1);
            std::vector<int> queue;
            for (auto &sector : full.states)
                for (int i : sector) {
                    queue.push_back(i);
                    full.distance[i] = 0;
                }
            for (std::size_t k = 0; k < queue.size(); ++k) {
                int i = queue[k];
                for (Sparse::InnerIterator e(v, i); e; ++e)
                    if (e.value() != Complex{} && full.distance[e.row()] > full.distance[i] + 1) {
                        full.distance[e.row()] = full.distance[i] + 1;
                        queue.push_back(e.row());
                    }
            }
        }
    }
    return finite_pair(full, energy, v, order, std::move(probes));
}

FinitePair conditioned_pair(const Basis &basis, const std::vector<Real> &energy, const Sparse &v,
                            std::size_t order, int frozen_grade) {
    PairBasis active;
    active.states[0] = {0};
    if (frozen_grade == 1)
        active.states[1] = basis.strides;
    return conditioned_pair(active, energy, v, order, frozen_grade);
}

FinitePair conditioned_pair(const PairBasis &active, const std::vector<Real> &energy,
                            const Sparse &v, std::size_t order, int frozen_grade) {
    if (frozen_grade == 1) {
        auto result = finite_pair(active, energy, v, order, {});
        // The no-pair return in finite_pair skips its usual final averaging.
        // Use identical conjugate entries before sparse boundary differences.
        for (auto &h : result.hopping)
            h = ((h + h.adjoint()) * Real(.5)).eval();
        return result;
    }
    if (frozen_grade != 2)
        throw std::logic_error("invalid exterior occupation");
    // A continued two-particle state need not minimize the conditional
    // energy. Check separation without requiring positive denominators.
    if (!active.certified())
        screen(energy, v, active.states, order);
    auto frame = finite_sector_frame(energy, v, {0}, {0}, order, {}, active.distance);
    FinitePair result;
    result.vacuum = Series(order);
    for (std::size_t n = 0; n <= order; ++n)
        result.vacuum.c[n] = checked_real(frame.effective[n](0, 0), "conditional vacuum");
    return result;
}

// Union both orientations. A roundoff-sized edge is still an edge.
// The diagonal reference, every bare sector projector and the resolvent
// preserve these components. The probes need not preserve them.
void partition_sectors(PairBasis &basis, int d, const VisitEdges &visit) {
    std::vector<int> parent(d);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (int i = 0; i < d; ++i)
        visit(i, [&](int j) {
            int a = find(i), b = find(j);
            parent[std::max(a, b)] = std::min(a, b);
        });
    basis.parts.clear();
    std::map<int, int> active;
    for (int sector = 0; sector < 3; ++sector)
        for (int j = 0; j < int(basis.states[sector].size()); ++j) {
            int root = find(basis.states[sector][j]);
            auto [it, fresh] = active.try_emplace(root, int(basis.parts.size()));
            if (fresh)
                basis.parts.emplace_back();
            basis.parts[it->second].columns[sector].push_back(j);
        }
    for (int i = 0; i < d; ++i)
        if (auto it = active.find(find(i)); it != active.end())
            basis.parts[it->second].rows.push_back(i);
}

void partition_sectors(PairBasis &basis, const Sparse &v) {
    partition_sectors(basis, v.rows(), [&](int i, const auto &edge) {
        for (Sparse::InnerIterator e(v, i); e; ++e)
            if (e.value() != Complex{})
                edge(e.row());
    });
    if (basis.parts.size() == 1 && int(basis.parts[0].rows.size()) == v.rows())
        basis.parts.clear();
}

FinitePair finite_pair(const PairBasis &basis, const std::vector<Real> &energy, const Sparse &v,
                       std::size_t order, std::vector<Sparse> probes, SectorProvider *provider) {
    const auto &states = basis.states;
    const int d = energy.size(), sites = states[1].size();
    if (provider && (basis.parts.empty() || basis.distance.empty() || !probes.empty()))
        throw std::logic_error("a sector provider requires certified partitioned states");
    if ((!provider && (v.cols() != d || v.rows() != d)) || !sites ||
        states[2].size() != basis.pairs.size())
        throw std::invalid_argument("invalid finite pair operator dimensions");
    FinitePair result;
    result.perturbation_norm = provider ? provider->perturbation_norm : v.norm();
    result.pairs = basis.pairs;
    // Compact construction has already certified separation on the *full*
    // multiplets. A graph truncated at finite order cannot prove separation.
    if (basis.protected_shells &&
        (provider ? basis.parts.size() != 1 || int(basis.parts[0].rows.size()) != d
                  : !basis.parts.empty()))
        throw std::logic_error("representation proof requires intact invariant domains");
    if (!basis.certified())
        screen(energy, v, states, order);
    std::vector<int> projected;
    for (const auto &sector : states)
        projected.insert(projected.end(), sector.begin(), sector.end());
    // Preserve each invariant component through the Schur complement,
    // metric and final rotation. Only the bare overlaps have to be
    // reassembled for use by the next higher sector. All probe columns
    // survive even when a source connects distinct Hamiltonian components.
    // The full vacuum recursion remains the reference path for
    // exhaustive bases and for unpartitioned calculations.
    std::vector<Vector> ground;
    const bool reuse_vacuum = !basis.source_index.empty() && !basis.distance.empty() &&
                              !basis.parts.empty() && !probes.empty();
    auto frame = [&](int sector, const Polynomial &sources, const Polynomial *lower) {
        auto &all = states[sector];
        const auto &distance =
            !sector && !basis.vacuum_distance.empty() ? basis.vacuum_distance : basis.distance;
        if (basis.parts.empty()) {
            auto full =
                finite_sector_frame(energy, v, all, projected, order, sources, basis.distance, {},
                                    {}, nullptr, basis.protected_shells, basis.skipped);
            result.peak_forbidden_rhs =
                std::max(result.peak_forbidden_rhs, full.peak_forbidden_rhs);
            if (lower)
                full.effective =
                    pair_detail::project(full, *lower, lower->front().cols(), basis.skipped);
            return full;
        }
        SectorFrame combined;
        auto count = all.size();
        combined.effective.assign(order + 1, Matrix::Zero(count, count));
        if (sector != 2)
            combined.overlap.assign(order + 1, Matrix::Zero(projected.size(), count));
        const int width = provider          ? provider->probes
                          : sources.empty() ? 0
                                            : int(sources.front().cols());
        if (width)
            combined.transitions.assign(order + 1, Matrix::Zero(count, width));
        for (const auto &part : basis.parts) {
            const auto &cols = part.columns[sector];
            if (cols.empty())
                continue;
            std::vector<int> retained;
            for (int i : cols)
                retained.push_back(all[i]);
            auto block = provider
                             ? provider->solve(sector, retained, projected, part.rows)
                             : finite_sector_frame(energy, v, retained, projected, order, sources,
                                                   distance, part.rows, basis.source_index,
                                                   !sector && reuse_vacuum ? &ground : nullptr,
                                                   false, basis.skipped);
            result.peak_forbidden_rhs =
                std::max(result.peak_forbidden_rhs, block.peak_forbidden_rhs);
            if (lower) {
                std::vector<int> below;
                int offset = 0;
                for (int s = 0; s < sector; ++s) {
                    for (int index : part.columns[s])
                        below.push_back(offset + index);
                    offset += states[s].size();
                }
                auto rows = below;
                for (int index : cols)
                    rows.push_back(offset + index);
                Polynomial local;
                for (std::size_t n = 0; n <= order; ++n) {
                    local.emplace_back((*lower)[n](rows, below));
                    // project reads only the lower rows of this overlap.
                    // Keep the original overlap until its global scatter.
                    if (sector != 2)
                        combined.overlap[n](Eigen::placeholders::all, cols) = block.overlap[n];
                    block.overlap[n] = block.overlap[n](below, Eigen::placeholders::all).eval();
                }
                block.effective = pair_detail::project(block, local, below.size(), basis.skipped);
            }
            for (std::size_t n = 0; n <= order; ++n) {
                combined.effective[n](cols, cols) = block.effective[n];
                for (int k = 0; k < int(cols.size()); ++k) {
                    if (!lower)
                        combined.overlap[n].col(cols[k]) = block.overlap[n].col(k);
                    if (width)
                        combined.transitions[n].row(cols[k]) = block.transitions[n].row(k);
                }
            }
        }
        return combined;
    };
    auto vacuum = frame(0, {}, nullptr);
    result.vacuum = Series(order);
    for (std::size_t n = 0; n <= order; ++n)
        result.vacuum.c[n] = checked_real(vacuum.effective[n](0, 0), "pair vacuum energy");
    Polynomial sources;
    if (provider)
        result.vacuum_transitions = std::move(vacuum.transitions);
    if (!probes.empty()) {
        if (!reuse_vacuum)
            ground = finite_vacuum_state(energy, v, order);
        if (ground.size() != order + 1)
            throw std::logic_error("missing normalized vacuum");
        const auto &index = basis.source_index;
        const int height = index.empty() ? d : basis.source_count;
        sources.reserve(order + 1);
        for (std::size_t n = 0; n <= order; ++n) {
            int rows = basis.source_height.empty() ? height : basis.source_height.at(n);
            sources.emplace_back(Matrix::Zero(rows, probes.size()));
        }
        for (std::size_t j = 0; j < probes.size(); ++j) {
            if (probes[j].rows() != d || probes[j].cols() != d)
                throw std::invalid_argument("invalid finite pair probe dimension");
            if (index.empty()) {
                for (std::size_t n = 0; n <= order; ++n)
                    sources[n].col(j) = probes[j] * ground[n];
            } else {
                int pos = 0;
                for (int col : basis.parts.front().rows) {
                    const int input = reuse_vacuum ? pos++ : col;
                    for (Sparse::InnerIterator e(probes[j], col); e; ++e) {
                        if (e.value() == Complex{})
                            continue;
                        const int row = index.at(e.row());
                        if (row < 0 || row >= height)
                            throw std::logic_error("probe row outside packed source");
                        for (std::size_t n = 0; n <= order; ++n)
                            if (row < sources[n].rows())
                                sources[n](row, j) += e.value() * ground[n][input];
                    }
                }
            }
        }
        if (!index.empty()) {
            for (std::size_t n = 0; n <= order; ++n) {
                auto &g = ground[n];
                Vector packed = Vector::Zero(sources[n].rows());
                int pos = 0;
                for (int i : basis.parts.front().rows) {
                    const int input = reuse_vacuum ? pos++ : i;
                    if (index[i] >= 0 && index[i] < packed.size())
                        packed[index[i]] = g[input];
                }
                g.swap(packed);
            }
        }
        result.vacuum_transitions.assign(order + 1, Matrix::Zero(1, probes.size()));
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t k = 0; k <= n; ++k) {
                const auto shared = std::min(ground[k].size(), sources[n - k].rows());
                if (shared)
                    result.vacuum_transitions[n].noalias() +=
                        ground[k].head(shared).adjoint() * sources[n - k].topRows(shared);
            }
    }
    // The source histories now contain every required probe entry.
    // Release uncontracted operators before the largest sector solve.
    probes.clear();
    ground.clear();
    auto singles = frame(1, sources, &vacuum.overlap);
    result.hopping = std::move(singles.effective);
    Polynomial lower(order + 1, Matrix(projected.size(), 1 + sites));
    for (std::size_t n = 0; n <= order; ++n) {
        lower[n].col(0) = vacuum.overlap[n];
        lower[n].rightCols(sites) = singles.overlap[n];
    }
    result.single_transitions = std::move(singles.transitions);
    if (states[2].empty()) {
        for (std::size_t n = 0; n <= order; ++n)
            result.hopping[n].diagonal().array() -= result.vacuum.c[n];
        return result;
    }
    auto pairs = frame(2, sources, &lower);
    result.interaction = std::move(pairs.effective);
    result.pair_transitions = std::move(pairs.transitions);
    for (std::size_t n = 0; n <= order; ++n) {
        auto &h = result.hopping[n];
        auto &w = result.interaction[n];
        Complex e = vacuum.effective[n](0, 0);
        h.diagonal().array() -= e;
        w.diagonal().array() -= e;
        subtract_lift(w, h, result.pairs);
        if (!h.allFinite() || !w.allFinite())
            throw std::runtime_error("nonfinite two-particle coefficient");
        // normalize_bloch already checks the raw Hermitian defect. Average
        // conjugate entries before sparse storage so a rounded zero on one
        // side cannot erase just one orientation of a nonzero pair key.
        h = ((h + h.adjoint()) * Real(0.5)).eval();
        w = ((w + w.adjoint()) * Real(0.5)).eval();
    }
    return result;
}
} // namespace glc
