#include "exact_dyadic.hpp"
#include "nlce_sectors.hpp"
#include "nlce_cuda.hpp"
#include "nlce_negativity.hpp"
#include <Eigen/Eigenvalues>
#include <bit>
#include <functional>
#include <numeric>
#include <set>
#ifdef GLC_HAVE_MKL
#define lapack_complex_double std::complex<double>
#include <mkl_lapacke.h>
#undef lapack_complex_double
#endif

namespace glc::experimental {
bool has_nlce_mkl() noexcept {
#ifdef GLC_HAVE_MKL
    return true;
#else
    return false;
#endif
}
} // namespace glc::experimental

namespace glc::experimental::nlce_detail {
namespace {
using Ket = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;

// The five-matrix ED reservation covers H plus four matrices for scratch.
// A forced solve on tiny blocks can have a larger fixed overhead.
constexpr Size mkl_small_scratch = 8192 * sizeof(double);

// Eigen owns its vectors; LAPACK overwrites the Hamiltonian in place.
// Retain exactly one matrix for the subsequent projected measurements.
template <class Dense> struct DenseSolver {
    Eigen::SelfAdjointEigenSolver<Dense> eigen;
    Dense inplace;
    CudaBlock gpu;
    const Dense &eigenvectors() const {
        return inplace.size() ? inplace : eigen.eigenvectors();
    }
};

#ifdef GLC_HAVE_MKL
// Use oneMKL's explicit 64-bit entry points so another linked LAPACKE
// provider cannot resolve the LP64 names. Query all three work arrays
// before allocating any of them. The sequential runtime lets the NLCE
// scheduler use its full cluster-worker budget without nested teams.
template <class Dense>
bool mkl_levels(Dense &h, Eigen::VectorXd &levels, bool vectors, bool forced, Job &job) {
    using Scalar = typename Dense::Scalar;
    constexpr bool complex = std::is_same_v<Scalar, std::complex<double>>;
    const MKL_INT64 n = h.rows();
    const char jobz = vectors ? 'V' : 'N';
    auto solve = [&](Scalar *work, MKL_INT64 lw, double *real, MKL_INT64 lr, MKL_INT64 *ints,
                     MKL_INT64 li) {
        if constexpr (complex)
            return LAPACKE_zheevd_work_64(LAPACK_COL_MAJOR, jobz, 'L', n, h.data(), n,
                                          levels.data(), work, lw, real, lr, ints, li);
        else if (vectors)
            return LAPACKE_dsyevd_work_64(LAPACK_COL_MAJOR, jobz, 'L', n, h.data(), n,
                                          levels.data(), work, lw, ints, li);
        else
            return LAPACKE_dsyev_2stage_work_64(LAPACK_COL_MAJOR, jobz, 'L', n, h.data(), n,
                                                levels.data(), work, lw);
    };
    Scalar w{};
    double rw = 0;
    MKL_INT64 iw = 0;
    const auto status = solve(&w, -1, &rw, -1, &iw, -1);
    auto valid = [](double x) { return std::isfinite(x) && x >= 1 && std::floor(x) == x; };
    check(!status && valid(std::real(w)) && (!complex || valid(rw)) &&
              (!(vectors || complex) || iw > 0),
          "oneMKL workspace query failed");
    const Size allowance = plus(product(product(Size(n), Size(n)), 4 * sizeof(Scalar)),
                                forced ? mkl_small_scratch : 0);
    const long double needed = sizeof(Scalar) * static_cast<long double>(std::real(w)) +
                               sizeof(double) * (static_cast<long double>(rw) + n) +
                               sizeof(MKL_INT64) * static_cast<long double>(iw);
    if (needed > allowance) {
        check(!forced, "oneMKL work arrays exceed ED reservation");
        return false;
    }
    const auto lw = static_cast<MKL_INT64>(std::real(w)), lr = static_cast<MKL_INT64>(rw);
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> work(lw);
    Eigen::VectorXd reals(lr);
    Eigen::Matrix<MKL_INT64, Eigen::Dynamic, 1> ints(iw);
    const auto info = solve(work.data(), lw, reals.data(), lr, ints.data(), iw);
    check(!info && levels.allFinite() && std::is_sorted(levels.data(), levels.data() + n) &&
              (!vectors || h.allFinite()),
          "oneMKL diagonalization failed (info=" + std::to_string(info) + ")");
    ++job.mkl_blocks[Size(n)];
    ++job.mkl_routines[complex ? (vectors ? "zheevd_V" : "zheevd_N")
                               : (vectors ? "dsyevd_V" : "dsyev_2stage_N")];
    return true;
}
#endif

template <class Dense>
Energies dense_levels(Dense &h, DenseSolver<Dense> &ed, bool vectors, Job &job,
                      const NLCERequest &r) {
    if constexpr (std::is_same_v<typename Dense::RealScalar, double>) {
        if (!r.ground_state && (!job.state || job.state->thermal_cut()) &&
            cuda_selected(r, Size(h.rows()), vectors)) {
            constexpr bool complex = Eigen::NumTraits<typename Dense::Scalar>::IsComplex;
            Eigen::VectorXd levels(h.rows());
            if (vectors)
                ed.inplace.resize(h.rows(), h.cols());
            if (ed.gpu.solve(r, job, int(h.rows()), complex, h.data(), levels.data(),
                             vectors ? ed.inplace.data() : nullptr, job.sector_density))
                return levels.cast<Real>();
            ed.inplace.resize(0, 0);
        }
    }
    const bool forced = r.dense_solver == NLCEDenseSolver::mkl;
#ifdef GLC_HAVE_MKL
    if constexpr (std::is_same_v<typename Dense::RealScalar, double>) {
        if (!r.ground_state && (!job.state || job.state->thermal_cut()) &&
            (forced || ((r.dense_solver == NLCEDenseSolver::automatic ||
                         r.dense_solver == NLCEDenseSolver::cpu) &&
                        Size(h.rows()) >= mkl_auto_dimension))) {
            Eigen::VectorXd levels(h.rows());
            if (mkl_levels(h, levels, vectors, forced, job)) {
                if (vectors)
                    ed.inplace.swap(h);
                return levels.cast<Real>();
            }
        }
    }
#else
    (void)job;
#endif
    check(!forced, "dense_solver=mkl requires double thermal equilibrium ED");
    ed.eigen.compute(h, vectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
    check(ed.eigen.info() == Eigen::Success && ed.eigen.eigenvalues().allFinite(),
          "finite diagonalization failed");
    return ed.eigen.eigenvalues().template cast<Real>();
}

bool ground_vector_only(const NLCERequest &r) {
    return r.ground_state &&
           (r.means.empty() || (r.susceptibilities && r.susceptibilities->empty()));
}
// Keep the model, symmetries and contractions in extended precision.
// Narrow only the dense Hamiltonian, eigensolver and Gibbs matrices.
template <class Scalar> Scalar projected_entry(Complex value, Real factor) {
    if constexpr (std::is_floating_point_v<Scalar>)
        return Scalar(value.real() * factor);
    else
        return Scalar(value * factor);
}

struct Spectrum {
    Ket ground;
    Energies energy;
    std::vector<int> origin; // a product state with the same measured charges
    Matrix basis;            // allocated only when insertions require eigenvectors
    explicit Spectrum(int d, bool vectors) : energy(d), basis(vectors ? d : 0, vectors ? d : 0) {
        basis.setZero();
    }
};

// A thermal consumer sees the complete basis of one connected component.
// Its rows are in the supplied product-state order, even on a transported copy.
using Consumer = std::function<void(const Spectrum &, int, const std::vector<int> &)>;

// Project product states into characters of the commuting involutions.
// Stabilizers can annihilate a projection. Count each surviving orbit once.
template <class Scalar>
Spectrum diagonalize(const Space &s, Job &job, const NLCERequest &r, bool vectors,
                     const Consumer &consume) {
    bool diagonal = job.h.diagonal && r.limits.sector_blocks;
    const bool single = vectors && !diagonal && ground_vector_only(r);
    Spectrum out(s.d, vectors && !diagonal && !single && !consume);
    std::vector<int> position(consume ? s.d : 0), transported;
    Real best = std::numeric_limits<Real>::infinity();
    if (job.labels || (!r.ground_state && job.has_labels && !consume)) {
        out.origin.resize(s.d);
        std::iota(out.origin.begin(), out.origin.end(), 0);
    }
    if (diagonal) {
        out.energy.setZero();
        for (auto &a : s.h.terms)
            for (int x = 0; x < s.d; ++x)
                s.column(a, x, [&](int, Complex v) { out.energy[x] += v.real(); });
        job.largest = 1;
        job.sectors = s.d;
        return out;
    }
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    auto sym = r.automorphisms && r.limits.sector_blocks ? permutations(s) : std::vector<Perm>{};
    auto components = s.components(r.limits.sector_blocks);
    std::vector<int> component(s.d), label(s.d, -1), sign(s.d), queue;
    std::vector<Real> amplitude(s.d);
    for (int i = 0; i < int(components.size()); ++i)
        for (int x : components[i])
            component[x] = i;
    job.generators = sym.size();
    // The number of retained levels can be smaller than the dimension.
    // Check coverage independently, including symmetry-related components.
    int start = 0, covered = 0;
    std::vector<int> offset(components.size(), -1), lengths(components.size()), orbit;
    for (int root = 0; root < int(components.size()); ++root) {
        if (offset[root] != -1)
            continue;
        const auto &indices = components[root];
        offset[root] = start;
        if (consume) {
            check(indices.size() <= job.stream_block, "component exceeds planned dimension");
            out.basis.setZero(indices.size(), indices.size());
            for (int k = 0; k < int(indices.size()); ++k)
                position[indices[k]] = k;
        }
        int component_size = 0;
        std::vector<const Perm *> active;
        for (auto &perm : sym) {
            if (indices.size() < 2 || component[perm[indices.front()]] != root ||
                !std::all_of(indices.begin(), indices.end(),
                             [&](int x) { return component[perm[x]] == root; }))
                continue;
            if (std::any_of(indices.begin(), indices.end(), [&](int x) { return perm[x] != x; }))
                active.push_back(&perm);
        }
        for (unsigned character = 0; character < (1u << active.size()); ++character) {
            int m = 0;
            for (int x : indices)
                label[x] = -1;
            for (int x : indices)
                if (label[x] == -1) {
                    queue.clear();
                    queue.push_back(x);
                    label[x] = m;
                    sign[x] = 1;
                    bool valid = true;
                    for (Size i = 0; i < queue.size(); ++i)
                        for (Size k = 0; k < active.size(); ++k) {
                            int u = queue[i], y = (*active[k])[u];
                            int z = (character & (1u << k)) ? -sign[u] : sign[u];
                            if (label[y] == -1) {
                                label[y] = m;
                                sign[y] = z;
                                queue.push_back(y);
                            } else
                                valid &= sign[y] == z && label[y] == m;
                        }
                    if (!valid) {
                        for (int u : queue)
                            label[u] = -2;
                        continue;
                    }
                    Real norm = 1 / std::sqrt(Real(queue.size()));
                    for (int u : queue)
                        amplitude[u] = norm * sign[u];
                    ++m;
                }
            if (!m)
                continue;
            check(m <= s.d - start, "invalid projected sector dimension");
            job.projected |= Size(m) < indices.size();
            job.largest = std::max(job.largest, Size(m));
            ++job.sectors;
            component_size += m;
            if (job.iterative_min && Size(m) >= job.iterative_min) {
                try {
                    auto pair = xdiag_lowest({s, indices, label, amplitude, m},
                                             std::is_floating_point_v<Scalar>, r.max_iterations);
                    out.energy[start] = pair.levels[0];
                    out.energy[start + 1] = pair.levels[1];
                    if (!out.origin.empty())
                        std::fill_n(out.origin.begin() + start, 2, indices.front());
                    if (single && pair.levels[0] < best) {
                        best = pair.levels[0];
                        out.ground = std::move(pair.ground);
                    }
                    ++job.iterative_blocks[m];
                    job.restarts += pair.restarted;
                    job.max_iterations = std::max(job.max_iterations, pair.iterations);
                    job.uncertainty = std::max(job.uncertainty, pair.uncertainty);
                    job.max_relative_residual =
                        std::max(job.max_relative_residual, pair.relative_residual);
                    start += 2;
                    continue;
                } catch (const IterationFailure &e) {
                    if (Size(m) > job.retry_limit)
                        throw std::runtime_error("NLCE: XDiag at order " +
                                                 std::to_string(job.grade) + ", sector dimension " +
                                                 std::to_string(m) + ": " + e.what());
                    ++job.dense_retries;
                    job.restarts += r.max_iterations > 1;
                }
            }
            job.dense_epsilon = std::numeric_limits<typename Dense::RealScalar>::epsilon();
            ++job.dense_blocks[m];
            Dense h = Dense::Zero(m, m);
            for (auto &a : s.h.terms)
                for (int x : indices)
                    if (label[x] >= 0) {
                        s.column(a, x, [&](int y, Complex z) {
                            if (label[y] < 0)
                                return;
                            h(label[y], label[x]) +=
                                projected_entry<Scalar>(z, amplitude[y] * amplitude[x]);
                        });
                    }
            check(h.allFinite(), "nonfinite dense Hamiltonian");
            DenseSolver<Dense> ed;
            out.energy.segment(start, m) = dense_levels(h, ed, vectors, job, r);
            if (!out.origin.empty())
                std::fill_n(out.origin.begin() + start, m, indices.front());
            // A repeated minimum will fail the uniqueness check. No copy
            // of its eigenvector is needed when transporting components.
            if (single && out.energy[start] < best) {
                best = out.energy[start];
                out.ground = Ket::Zero(s.d);
                for (int x : indices)
                    if (label[x] >= 0)
                        out.ground[x] = amplitude[x] * Complex(ed.eigenvectors()(label[x], 0));
            }
            if (out.basis.size())
                for (int x : indices)
                    if (label[x] >= 0)
                        out.basis.row(consume ? position[x] : x)
                            .segment(consume ? start - offset[root] : start, m) =
                            amplitude[x] * ed.eigenvectors().row(label[x]).template cast<Complex>();
            start += m;
        }
        check(component_size == int(indices.size()), "incomplete symmetry component");
        covered += component_size;
        lengths[root] = start - offset[root];
        if (consume)
            consume(out, offset[root], indices);
        if (!r.pair_sectors || sym.empty())
            continue;
        // Traverse the orbit of this entire connected component. Each edge
        // is an exact Hamiltonian symmetry. The probes need not be invariant.
        // Keep distinct columns, including the new product-state labels, so
        // that charge signs and off-block matrix elements survive.
        orbit = {root};
        for (Size j = 0; j < orbit.size(); ++j) {
            const int from = orbit[j];
            const auto &src = components[from];
            for (const auto &perm : sym) {
                const int to = component[perm[src.front()]];
                if (offset[to] >= 0 || components[to].size() != src.size() ||
                    !std::all_of(src.begin(), src.end(),
                                 [&](int x) { return component[perm[x]] == to; }))
                    continue;
                const int count = lengths[from];
                check(count <= s.d - start, "invalid component orbit");
                offset[to] = start;
                lengths[to] = count;
                covered += int(src.size());
                orbit.push_back(to);
                out.energy.segment(start, count) = out.energy.segment(offset[from], count);
                if (!out.origin.empty())
                    std::fill_n(out.origin.begin() + start, count, components[to].front());
                if (consume) {
                    // Compose permutations along the orbit, retaining only
                    // the root vectors. Probes stay in physical coordinates.
                    transported.resize(src.size());
                    for (int x : src) {
                        position[perm[x]] = position[x];
                        transported[position[x]] = perm[x];
                    }
                    consume(out, start, transported);
                } else if (out.basis.size())
                    for (int x : src)
                        out.basis.row(perm[x]).segment(start, count) =
                            out.basis.row(x).segment(offset[from], count);
                ++job.reused_components;
                job.reused_states += src.size();
                start += count;
            }
        }
    }
    check(covered == s.d && (start == s.d || !job.iterative_blocks.empty()),
          "incomplete finite spectrum");
    if (consume)
        out.basis.resize(0, 0);
    if (start != s.d)
        out.energy.conservativeResize(start);
    return out;
}

std::vector<Ensemble> thermodynamics(const Spectrum &ed, const NLCERequest &r, Values &raw) {
    std::vector<Ensemble> ensembles;
    Real e0 = ed.energy.minCoeff();
    Energies de = ed.energy.array() - e0;
    for (Real b : r.betas) {
        Energies p = (-b * de.array()).exp();
        Real z = p.sum();
        p /= z;
        Real u = p.dot(de);
        Real cv = p.dot(((de.array() - u) * b).square().matrix());
        raw[{Quantity::log_partition}].push_back(std::log(z) - b * e0);
        raw[{Quantity::energy}].push_back(e0 + u);
        raw[{Quantity::entropy}].push_back(std::log(z) + b * u);
        raw[{Quantity::heat_capacity}].push_back(cv);
        ensembles.push_back({std::move(p), b, z});
    }
    return ensembles;
}

// A diagonal charge is constant on a component if every local transition
// preserves its sum. Test the actual stored numbers, including weak fields.
using Source = std::vector<const Insertion *>;
bool scalar_on_components(const Problem &h, const Source &terms) {
    for (const auto *v : terms)
        if (!v->op->diagonal || !v->op->real)
            return false;
    if (terms.empty() || h.diagonal)
        return true;
    using glc::detail::ExactDyadic;
    std::vector<std::vector<ExactDyadic>> charge;
    for (int d : h.dims)
        charge.emplace_back(d);
    for (const auto *v : terms) {
        if (v->j >= 0)
            return false;
        for (int x = 0; x < h.dims[v->i]; ++x)
            charge[v->i][x] += ExactDyadic(v->op->local(x, x).real());
    }
    for (auto &a : h.terms) {
        int d = h.dims[a.i];
        auto value = [&](int x) {
            auto v = charge[a.i][x % d];
            if (a.j >= 0)
                v += charge[a.j][x / d];
            return v;
        };
        for (int x = 0; x < a.op->dimension; ++x) {
            bool conserved = true;
            a.op->column(x, [&](int y, Complex) {
                if (x != y && !(value(x) == value(y)))
                    conserved = false;
            });
            if (!conserved)
                return false;
        }
    }
    return true;
}

struct FiniteProbe {
    Source terms;
    bool label = false, transform = false;
};

// Means are sums. Spatially resolved insertions each require an independent
// certificate, even when their uniform sum is conserved.
std::vector<FiniteProbe> probes(const Problem &h, const Measurement &m, const NLCERequest &r) {
    std::vector<FiniteProbe> q(r.uniform_count());
    for (auto &v : m.ops) {
        auto &op = v.correlation ? q.emplace_back() : q.at(v.channel);
        // Retain the channel and placement even for a zero mask.
        // Its operator image and all its ordered products vanish.
        if (!v.op->zero)
            op.terms.push_back(&v);
    }
    if (r.limits.sector_blocks)
        for (auto &op : q)
            op.label = scalar_on_components(h, op.terms);
    // A mixed susceptibility with a component label needs only the
    // diagonal of its other operator, even if that operator changes sectors.
    if (r.susceptibilities) {
        for (auto [i, j] : *r.susceptibilities)
            if (!q.at(i).label && !q.at(j).label)
                q[i].transform = q[j].transform = true;
    } else {
        for (Size i = 0; i < r.means.size(); ++i)
            q[i].transform = !q[i].label;
    }
    for (auto [a, b] : r.time_pairs) {
        auto &x = q.at(r.means.size() + a), &y = q.at(r.means.size() + b);
        if (!x.label && !y.label)
            x.transform = y.transform = true;
    }
    return q;
}

// Accumulate one trace across all eigenvector batches. Normalization and
// disconnected terms use the complete ensemble, never a single batch.
struct Trace {
    std::vector<Complex> value, correction;
    explicit Trace(Size points) : value(points), correction(points) {}
    void add(Size k, Complex z) {
        detail::add_compensated(value[k], correction[k], z);
    }
    void scale(Size k, Real factor) {
        value[k] *= factor;
        correction[k] *= factor;
    }
    void finish() {
        for (Size i = 0; i < value.size(); ++i)
            value[i] += correction[i];
    }
};

// The first rows span the input component. Append every reachable target
// exactly once for all probes so their inner products include cross-sector
// transitions, including interference on a common target.
struct ImageRows {
    std::vector<int> index, states;
    explicit ImageRows(int d) : index(d, -1) {}
    void select(const Space &s, const std::vector<int> &input,
                const std::vector<FiniteProbe> &plan) {
        for (int x : states)
            index[x] = -1;
        states.clear();
        auto append = [&](int x) {
            if (index[x] < 0) {
                index[x] = int(states.size());
                states.push_back(x);
            }
        };
        for (int x : input)
            append(x);
        for (auto &p : plan)
            if (!p.label)
                for (auto *v : p.terms)
                    for (int x : input)
                        s.column(*v, x, [&](int y, Complex) { append(y); });
    }
};

struct Measured {
    Matrix op;
    std::vector<Complex> diagonal;
    Trace mean;
    explicit Measured(Size points) : mean(points) {}

    // The retained columns are O U_I for equal-time products and
    // U^dagger O U_I for Kubo and time correlations. A streamed equal-time
    // batch uses only reachable rows.
    void apply(const Space &s, const Spectrum &ed, const FiniteProbe &p, int first, int count,
               const ImageRows *rows, CudaBlock *gpu) {
        diagonal.assign(count, Complex{});
        if (p.label) {
            for (auto *v : p.terms)
                for (int c = 0; c < count; ++c)
                    s.column(*v, rows ? rows->states.front() : ed.origin[first + c],
                             [&](int, Complex z) { diagonal[c] += z; });
            return;
        }
        if (rows) {
            check(!p.transform, "energy-resolved transitions require the full basis");
            int dim = int(ed.basis.rows());
            op.setZero(rows->states.size(), count);
            for (auto *v : p.terms)
                for (int x = 0; x < dim; ++x)
                    s.column(*v, rows->states[x], [&](int y, Complex z) {
                        op.row(rows->index[y]) += z * ed.basis.row(x).segment(first, count);
                    });
            for (int c = 0; c < count; ++c)
                diagonal[c] = ed.basis.col(first + c).dot(op.col(c).head(dim));
            return;
        }
        op.setZero(s.d, count);
        for (auto *v : p.terms) {
            if (ed.basis.size()) {
                for (int x = 0; x < s.d; ++x)
                    s.column(*v, x, [&](int y, Complex z) {
                        op.row(y) += z * ed.basis.row(x).segment(first, count);
                    });
            } else {
                // A diagonal Hamiltonian has an implicit identity basis.
                for (int c = 0; c < count; ++c)
                    s.column(*v, first + c, [&](int y, Complex z) { op(y, c) += z; });
            }
        }
        if (p.transform && ed.basis.size() && !(gpu && gpu->transform(op)))
            op = (ed.basis.adjoint() * op).eval();
        for (int c = 0; c < count; ++c)
            diagonal[c] = !p.transform && ed.basis.size() ? ed.basis.col(first + c).dot(op.col(c))
                                                          : op(first + c, c);
    }
};

Size pair_count(const NLCERequest &r, Size correlations) {
    return plus(response_count(r), product(correlations, plus(correlations, 1)) / 2);
}

struct ProductTrace {
    Size a, b;
    bool kubo, scalar;
    Trace sum;

    void contract(const Spectrum &ed, const std::vector<Ensemble> &thermal,
                  const std::vector<Measured> &q, int first, int count) {
        const auto &x = q[a], &y = q[b];
        for (int c = 0; c < count; ++c) {
            int i = first + c;
            if (!kubo || scalar) {
                const Complex xy = scalar ? std::conj(x.diagonal[c]) * y.diagonal[c]
                                          : x.op.col(c).dot(y.op.col(c));
                for (Size k = 0; k < thermal.size(); ++k) {
                    const auto &t = thermal[k];
                    sum.add(k, (kubo ? t.beta : Real(1)) * t.weights[i] * xy);
                }
                continue;
            }
            // Only i is batched. Keep all final states, including degenerate
            // levels and transitions to different symmetry sectors.
            for (int j = 0; j < ed.energy.size(); ++j) {
                const Complex xy = std::conj(x.op(j, c)) * y.op(j, c);
                if (xy == Complex{})
                    continue;
                Real gap = std::abs(ed.energy[i] - ed.energy[j]);
                for (Size k = 0; k < thermal.size(); ++k) {
                    const auto &p = thermal[k].weights;
                    Real beta = thermal[k].beta;
                    Real f = gap == 0 ? beta * p[i]
                                      : std::max(p[i], p[j]) * (-std::expm1(-beta * gap) / gap);
                    sum.add(k, f * xy);
                }
            }
        }
    }
};

// Ordered equilibrium trace. Keep the signed excitation energy. In particular,
// neither the Kubo kernel nor conjugation of the reversed pair at the same
// time gives this correlator. A component label selects only j=i.
struct TimeTrace {
    Size a, b;
    bool scalar, reverse_time;
    Trace sum;

    void contract(const Spectrum &ed, const Ensemble &thermal, const std::vector<Measured> &q,
                  const std::vector<Real> &times, int first, int count) {
        const auto &x = q[a], &y = q[b];
        for (int c = 0; c < count; ++c) {
            const int i = first + c;
            const Real p = thermal.weights[i];
            if (p == 0)
                continue;
            if (scalar) {
                sum.add(0, p * (std::conj(x.diagonal[c]) * y.diagonal[c]));
                continue;
            }
            for (int j = 0; j < ed.energy.size(); ++j) {
                Complex xy = p * (std::conj(x.op(j, c)) * y.op(j, c));
                if (xy == Complex{})
                    continue;
                const Real gap = ed.energy[j] - ed.energy[i];
                for (Size k = 0; k < times.size(); ++k) {
                    const Real phase = (reverse_time ? gap : -gap) * times[k];
                    if (!std::isfinite(phase))
                        throw std::overflow_error("NLCE: nonfinite correlation phase");
                    sum.add(k, phase == 0 ? xy : xy * std::polar(Real(1), phase));
                }
            }
        }
    }
};

Size time_trace_bytes(const NLCERequest &r) {
    return product(r.time_pairs.size(),
                   plus(sizeof(TimeTrace), product(r.times.size(), 2 * sizeof(Complex))));
}

struct ThermalTrace {
    std::vector<FiniteProbe> plan;
    std::vector<Measured> q;
    std::vector<ProductTrace> pairs;
    std::vector<TimeTrace> timed;
    const std::vector<Real> &times;
    Size n, uniform;

    ThermalTrace(Job &job, const NLCERequest &r, const Measurement &m)
        : plan(probes(job.h, m, r)), times(r.times), n(r.means.size()), uniform(r.uniform_count()) {
        q.reserve(plan.size());
        for (Size i = 0; i < plan.size(); ++i)
            q.emplace_back(r.points());
        pairs.reserve(pair_count(r, q.size() - uniform));
        auto pair = [&](Size ia, Size ib, bool kubo) {
            const bool scalar = plan.at(ia).label || plan.at(ib).label;
            if (kubo && scalar)
                ++job.label_responses;
            pairs.push_back({ia, ib, kubo, scalar, Trace(r.points())});
        };
        if (r.susceptibilities) {
            for (auto [i, j] : *r.susceptibilities)
                pair(i, j, true);
        } else
            for (Size i = 0; i < n; ++i)
                for (Size j = i; j < n; ++j)
                    pair(i, j, true);
        for (Size i = uniform; i < q.size(); ++i)
            for (Size j = i; j < q.size(); ++j)
                pair(i, j, false);
        timed.reserve(r.time_pairs.size());
        for (auto [a, b] : r.time_pairs) {
            bool scalar = plan[n + a].label || plan[n + b].label;
            timed.push_back({n + a, n + b, scalar, m.anti, Trace(scalar ? 1 : times.size())});
        }
    }
    void scale(Size k, Real factor) {
        for (auto &op : q)
            op.mean.scale(k, factor);
        for (auto &p : pairs)
            p.sum.scale(k, factor);
        // Component streaming is possible only for time-independent label pairs.
        for (auto &p : timed) {
            check(p.scalar && k == 0, "cannot stream time-dependent transitions");
            p.sum.scale(0, factor);
        }
    }
    void add(const Space &s, const Spectrum &ed, const std::vector<Ensemble> &thermal,
             const Job &job, const ImageRows *rows = nullptr, CudaBlock *gpu = nullptr) {
        if (q.empty())
            return;
        int size = rows ? int(ed.basis.cols()) : s.d;
        check(job.batch_columns > 0, "missing measurement workspace");
        for (int first = 0; first < size;) {
            int count = std::min(int(job.batch_columns), size - first);
            for (Size a = 0; a < q.size(); ++a) {
                q[a].apply(s, ed, plan[a], first, count, rows, gpu);
                for (Size k = 0; k < thermal.size(); ++k)
                    for (int c = 0; c < count; ++c)
                        q[a].mean.add(k, thermal[k].weights[first + c] * q[a].diagonal[c]);
            }
            for (auto &p : pairs)
                p.contract(ed, thermal, q, first, count);
            for (auto &p : timed)
                p.contract(ed, thermal.front(), q, times, first, count);
            first += count;
        }
        // Release storage before the next signature or diagonalization.
        if (rows)
            for (auto &v : q) {
                v.op.resize(0, 0);
                std::vector<Complex>().swap(v.diagonal);
            }
    }

    Values finish(const std::vector<Ensemble> &thermal, bool normalize) {
        if (normalize)
            for (Size k = 0; k < thermal.size(); ++k)
                scale(k, 1 / thermal[k].partition);
        Values rows;
        for (auto &op : q)
            op.mean.finish();
        for (auto &p : pairs) {
            p.sum.finish();
            for (Size k = 0; k < thermal.size(); ++k)
                p.sum.value[k] -= (p.kubo ? thermal[k].beta : Real(1)) *
                                  std::conj(q[p.a].mean.value[k]) * q[p.b].mean.value[k];
            Channel key{p.kubo ? Quantity::susceptibility : Quantity::covariance,
                        int(p.kubo ? p.a : p.a - uniform),
                        int(p.kubo ? p.b : p.b - uniform),
                        {}};
            // <A^dagger B>_c and <B^dagger A>_c are conjugate even for
            // non-Hermitian insertions. Scatter both ordered entries with
            // their own displacements, retaining the full imaginary part.
            if (!p.kubo && key.a != key.b) {
                auto &reverse = rows[{Quantity::covariance, key.b, key.a}];
                reverse.reserve(thermal.size());
                for (auto z : p.sum.value)
                    reverse.push_back(std::conj(z));
            }
            rows[key] = std::move(p.sum.value);
        }
        for (auto &p : timed) {
            p.sum.finish();
            const Complex disconnected = std::conj(q[p.a].mean.value[0]) * q[p.b].mean.value[0];
            auto &row = rows[{Quantity::time_correlation, int(p.a - n), int(p.b - n)}];
            row.reserve(times.size());
            for (Size k = 0; k < times.size(); ++k)
                row.push_back(p.sum.value[p.scalar ? 0 : k] - disconnected);
        }
        for (Size i = 0; i < n; ++i)
            rows[{Quantity::mean, int(i)}] = std::move(q[i].mean.value);
        return rows;
    }
};

// A lower minimum shifts the common Boltzmann origin for *all* completed
// components. Divide by the global partition function only once, in finish.
struct ThermalStream {
    ImageRows rows;
    Real minimum = std::numeric_limits<Real>::infinity();
    std::map<Signature, ThermalTrace> traces;

    explicit ThermalStream(int d) : rows(d) {}

    void shift(const NLCERequest &r, Real next) {
        if (next >= minimum)
            return;
        if (std::isfinite(minimum))
            for (Size k = 0; k < r.betas.size(); ++k) {
                Real factor = std::exp(-r.betas[k] * (minimum - next));
                for (auto &[key, trace] : traces)
                    trace.scale(k, factor);
            }
        minimum = next;
    }
    std::vector<Ensemble> weights(const NLCERequest &r,
                                  const Eigen::Ref<const Energies> &levels) const {
        std::vector<Ensemble> result;
        result.reserve(r.betas.size());
        for (Real b : r.betas)
            result.push_back({(-b * (levels.array() - minimum)).exp().matrix(), b, 0});
        return result;
    }
    void add(const Space &s, const Job &job, const NLCERequest &r, const Spectrum &ed, int start,
             const std::vector<int> &input) {
        const auto levels = ed.energy.segment(start, input.size());
        check(levels.size() == ed.basis.cols(), "incomplete streamed eigenbasis");
        shift(r, levels.minCoeff());
        const auto batch = weights(r, levels);
        for (auto &[key, trace] : traces) {
            rows.select(s, input, trace.plan);
            trace.add(s, ed, batch, job, &rows);
        }
    }
};

// For short thermal grids with many insertions it is cheaper to form
// rho in one projected sector and apply the sparse product A^dagger B.
// Only its two *outer* indices belong to the projection. The intermediate
// index can be in any component. In particular, P A^dagger P B P is wrong.
template <class Dense>
void density_measure(const Space &s, const ThermalProjection &q, const std::vector<int> &input,
                     const Dense &rho, ThermalTrace &trace, Size k, Real beta,
                     std::vector<int> &source) {
    for (Size i = 0; i < input.size(); ++i)
        source[input[i]] = q.support[i];
    auto element = [&](int x, int z) {
        using Acc = std::conditional_t<std::is_floating_point_v<typename Dense::Scalar>, Real, Complex>;
        Acc value{};
        if (source[z] >= 0)
            q.row(source[x], [&](int i, Real a) {
                q.row(source[z], [&](int j, Real b) { value += a * b * Acc(rho(i, j)); });
            });
        return value;
    };
    // Many probe pairs have the same support. Trace out its spectators
    // once in product coordinates. A projected state can have several
    // components in a row, and a transported copy can permute the rows.
    // Only the two outer indices see this projection.
    struct Marginal {
        std::vector<int> offsets;
        std::vector<Complex> data;
    };
    using Support = std::array<int, 4>;
    std::map<Support, Marginal> cache;
    // Reuse at most one of the five dense matrices reserved by estimate().
    // The Hamiltonian and eigensolver scratch have already been released.
    Size remaining = Size(rho.size()) * sizeof(typename Dense::Scalar);
    auto marginal = [&](const Entry &a, const Entry &b) -> const Marginal * {
        if (input.size() < 16 || trace.pairs.size() < 8)
            return nullptr;
        Support sites{a.i, a.j, b.i, b.j};
        std::sort(sites.begin(), sites.end());
        auto end = std::unique(sites.begin(), sites.end());
        auto first = sites.begin() + int(sites[0] < 0);
        int d = 1;
        for (auto it = first; it != end; ++it) {
            if (s.h.dims[*it] > 16 / d)
                return nullptr;
            d *= s.h.dims[*it];
        }
        if (4 * Size(d) > input.size())
            return nullptr;
        std::fill(end, sites.end(), -1);
        if (auto it = cache.find(sites); it != cache.end())
            return &it->second;
        const Size bytes = 256 + sizeof(int) * d + sizeof(Complex) * d * d;
        // One temporary compensation array while populating this entry.
        if (bytes + sizeof(Complex) * d * d > remaining)
            return nullptr;
        remaining -= bytes;
        auto &part = cache[sites];
        auto &offset = part.offsets;
        offset.resize(d);
        int n = 1;
        for (auto it = first; it != end; ++it) {
            for (int u = 1; u < s.h.dims[*it]; ++u)
                for (int j = 0; j < n; ++j)
                    offset[u * n + j] = offset[j] + s.stride[*it] * u;
            n *= s.h.dims[*it];
        }
        part.data.resize(d * d);
        std::vector<Complex> correction(d * d);
        for (int x : input) {
            int row = 0;
            for (auto it = end; it != first;) {
                int i = *--it;
                row = row * s.h.dims[i] + x / s.stride[i] % s.h.dims[i];
            }
            int base = x - offset[row];
            for (int j = 0; j < d; ++j)
                detail::add_compensated(part.data[row * d + j], correction[row * d + j],
                                        element(x, base + offset[j]));
        }
        for (Size i = 0; i < correction.size(); ++i)
            part.data[i] += correction[i];
        return &part;
    };
    // Store the adjoints of individual small local terms, never global
    // operators. Large/factored insertions use the eigenvector-batch route.
    Size prev = trace.plan.size();
    std::vector<Action> adjoints;
    for (auto &p : trace.pairs) {
        const auto &a = trace.plan[p.a].terms, &b = trace.plan[p.b].terms;
        if (a.empty() || b.empty())
            continue;
        if (prev != p.a) {
            prev = p.a;
            adjoints.clear();
            for (auto v : a)
                adjoints.emplace_back().local = v->op->local.transpose(true);
        }
        for (auto v : b)
            for (Size i = 0; i < a.size(); ++i) {
                Entry op{a[i]->i, a[i]->j, &adjoints[i]};
                const auto *part = marginal(op, *v);
                const auto &states = part ? part->offsets : input;
                const Real scale = p.kubo ? beta : Real(1);
                for (Size l = 0; l < states.size(); ++l) {
                    int x = states[l];
                    s.column(*v, x, [&](int y, Complex byx) {
                        s.column(op, y, [&](int z, Complex azy) {
                            if (part) {
                                const Size j = std::lower_bound(states.begin(), states.end(), z) -
                                               states.begin();
                                p.sum.add(k, scale * azy * byx * part->data[l * states.size() + j]);
                            } else if (source[z] >= 0)
                                p.sum.add(k, scale * azy * byx * element(x, z));
                        });
                    });
                }
            }
    }
    for (Size i = 0; i < trace.plan.size(); ++i)
        for (auto v : trace.plan[i].terms)
            for (int x : input)
                s.column(*v, x, [&](int z, Complex value) {
                    if (source[z] >= 0)
                        trace.q[i].mean.add(k, value * element(x, z));
                });
    for (int x : input)
        source[x] = -1;
}

// Apply one character/tableau block at a time. No projection is applied to
// the *output* of an insertion: two different probes can interfere outside
// both the symmetry sector and the original connected component.
template <class Scalar>
Spectrum sector_ed(const Space &s, Job &job, const NLCERequest &r, bool vectors,
                   ThermalStream &stream) {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    Spectrum out(s.d, false);
    if (job.labels) {
        out.origin.resize(s.d);
        out.energy.setZero();
    }
    int start = 0;
    std::vector<int> position(s.d), input;
    auto consume = [&](const ThermalProjection &q, const std::vector<Perm> &copies) {
        const int m = q.dimension;
        DenseSolver<Dense> ed;
        Energies levels;
        {
            Dense h = Dense::Zero(m, m);
            for (const auto &a : s.h.terms)
                for (int x : q.support)
                    s.column(a, x, [&](int y, Complex z) {
                        if (q.head[y] < 0)
                            return;
                        q.row(x, [&](int col, Real u) {
                            q.row(y, [&](int row, Real w) {
                                h(row, col) += projected_entry<Scalar>(z, u * w);
                            });
                        });
                    });
            check(h.allFinite(), "nonfinite projected Hamiltonian");
            levels = dense_levels(h, ed, vectors, job, r);
        }
        ++job.dense_blocks[m];
        ++job.sectors;
        job.projected |= Size(m) < copies.front().size();
        for (const auto &copy : copies) {
            check(start <= s.d - m, "too many projected eigenvalues");
            out.energy.segment(start, m) = levels;
            if (job.labels)
                std::fill_n(out.origin.begin() + start, m, copy.front());
            start += m;
        }
        if (!vectors)
            return;
        for (Size i = 0; i < copies.front().size(); ++i)
            position[copies.front()[i]] = int(i);
        input.resize(q.support.size());
        auto place = [&](const auto &copy) {
            for (Size i = 0; i < input.size(); ++i)
                input[i] = copy[position[q.support[i]]];
        };
        stream.shift(r, levels[0]);
        if (job.sector_density) {
            // A transported copy has the same projected Gibbs matrix. Only
            // the embedding of the probe in product coordinates changes.
            for (Size k = 0; k < r.betas.size(); ++k) {
                const Real beta = r.betas[k];
                const Energies w = (-beta * (levels.array() - stream.minimum)).exp();
                Dense rho(m, m);
                if (!ed.gpu.density(w.data(), rho.data())) {
                    const Dense weighted = ed.eigenvectors() *
                        w.template cast<typename Dense::RealScalar>().asDiagonal();
                    rho.noalias() = weighted * ed.eigenvectors().adjoint();
                }
                for (const auto &copy : copies) {
                    place(copy);
                    for (auto &[key, trace] : stream.traces)
                        density_measure(s, q, input, rho, trace, k, beta, stream.rows.index);
                }
            }
            return;
        }
        for (const auto &copy : copies) {
            place(copy);
            // The set of reachable targets depends on the probe signature.
            for (auto &[key, trace] : stream.traces) {
                stream.rows.select(s, input, trace.plan);
                for (int first = 0; first < m;) {
                    int count = std::min(int(job.batch_columns), m - first);
                    Spectrum part(count, false);
                    part.energy = levels.segment(first, count);
                    part.basis.setZero(input.size(), count);
                    for (Size i = 0; i < input.size(); ++i)
                        q.row(q.support[i], [&](int row, Real w) {
                            part.basis.row(i) += w * ed.eigenvectors()
                                                         .row(row)
                                                         .segment(first, count)
                                                         .template cast<Complex>();
                        });
                    trace.add(s, part, stream.weights(r, part.energy), job, &stream.rows);
                    first += count;
                }
            }
        }
    };
    auto sizes=thermal_sectors(s,r,consume,job.projection_entries);
    check(start==s.d && sizes.blocks==job.planned_blocks,"projected spectrum differs from plan");
    job.generators=sizes.generators;
    job.largest=sizes.largest;
    job.reused_components=sizes.reused_components;
    job.reused_states=sizes.reused_states;
    return out;
}

// A finite ground-state solve has no temperature grid. Require a resolved,
// unique lowest level before assigning any expectation to a linked weight.
int ground_index(const Spectrum &ed, Job &job) {
    Eigen::Index k;
    const Real e0 = ed.energy.minCoeff(&k);
    check(ed.energy.allFinite(), "nonfinite finite-cluster spectrum");
    if (ed.energy.size() > 1) {
        Real gap = std::numeric_limits<Real>::infinity();
        for (int i = 0; i < ed.energy.size(); ++i)
            if (i != k)
                gap = std::min(gap, ed.energy[i] - e0);
        // Include independent roundoff between different symmetry blocks.
        Real floor = 64 * job.dense_epsilon * Real(job.largest) *
                     ed.energy.cwiseAbs().maxCoeff();
        check(std::isfinite(gap) && gap > std::max(floor, job.uncertainty),
              "degenerate or unresolved cluster ground state at order " +
                  std::to_string(job.grade) + " (" + std::to_string(job.h.dims.size()) +
                  " sites, dimension " + std::to_string(job.h.size) + ")");
        job.gap = gap;
    }
    return int(k);
}

// Form only O|0> for each insertion. Conserved labels use an arbitrary
// product representative within the ground component. All their connected
// fluctuations vanish. A diagonal Hamiltonian already uses the product basis.
Values measure_ground(const Space &s, const Spectrum &ed, int k, const NLCERequest &r,
                      const Measurement &m) {
    Ket psi = Ket::Zero(s.d);
    if (ed.basis.size())
        psi = ed.basis.col(k);
    else if (ed.ground.size())
        psi = ed.ground;
    else
        psi[ed.origin.empty() ? k : ed.origin[k]] = 1;
    const int n = int(r.means.size());
    std::vector<Ket> images(n, Ket::Zero(s.d));
    for (auto &op : m.ops) {
        if (op.correlation)
            images.emplace_back(Ket::Zero(s.d));
        auto &image = op.correlation ? images.back() : images.at(op.channel);
        for (int x = 0; x < s.d; ++x)
            if (psi[x] != Complex{})
                s.column(op, x, [&](int y, Complex z) { image[y] += z * psi[x]; });
    }
    Values rows;
    for (int i = 0; i < int(images.size()); ++i) {
        const Complex mean = psi.dot(images[i]);
        if (i < n)
            rows[{Quantity::mean, i}] = {mean};
        images[i] -= mean * psi;
        if (i < n && ed.basis.size())
            images[i] = (ed.basis.adjoint() * images[i]).eval();
    }
    for (int i = n; i < int(images.size()); ++i)
        for (int j = n; j < int(images.size()); ++j)
            rows[{Quantity::covariance, i - n, j - n}] = {images[i].dot(images[j])};
    auto response = [&](int a, int b) {
        Complex value = 0, error = 0;
        if (ed.origin.empty())
            for (int j = 0; j < s.d; ++j)
                if (j != k)
                    detail::add_compensated(
                        value, error,
                        Complex(2 * std::real(std::conj(images.at(a)[j]) * images.at(b)[j]) /
                                (ed.energy[j] - ed.energy[k])));
        rows[{Quantity::susceptibility, a, b}] = {value + error};
    };
    if (r.susceptibilities) {
        for (auto [a, b] : *r.susceptibilities)
            response(a, b);
    } else {
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
                response(i, j);
    }
    return rows;
}

void scatter(Measurement &placement, const Values &values) {
    for (const auto &[slot, row] : values) {
        if (slot.quantity != Quantity::covariance) {
            placement.raw[slot] = row;
            continue;
        }
        auto &a = placement.ops.at(slot.a), &b = placement.ops.at(slot.b);
        auto &v = placement.raw[{Quantity::covariance, a.channel, b.channel, b.origin - a.origin}];
        v.resize(row.size());
        for (Size i = 0; i < row.size(); ++i)
            v[i] += row[i];
    }
}
template <bool iterative> Size estimate(Job &job, const NLCERequest &r) {
    const Size d = job.h.size;
    const bool diagonal = job.h.diagonal && r.limits.sector_blocks;
    // Only the dense eigensolver scratch shrinks. A retained component
    // basis and all operator images still use the full Complex type.
    const Size dense_cost = 5 * (r.double_precision ? sizeof(std::complex<double>) : sizeof(Complex));
    const Size with_basis = dense_cost + sizeof(Complex);
    if (job.state && job.state->thermal_cut())
        return estimate_negativity(job, r, r.dense_solver == NLCEDenseSolver::mkl
                                             ? mkl_small_scratch : 0);
    if (job.state && job.state->evolving()) {
        // Coherences require all eigenvectors simultaneously, even when
        // every requested observable is diagonal in the original basis.
        Size scratch = plus(product(d, 768), product(job.width + 1, 256));
        if (job.state->krylov) {
            Size k = std::min(d, Size(job.state->vectors));
            scratch = plus(scratch, product(job.state->points(), 2 * sizeof(Size)));
            return plus(scratch, plus(product(product(d, k), sizeof(Complex)),
                                      product(product(k, k), 12 * sizeof(Real))));
        }
        return diagonal ? scratch : plus(scratch, product(product(d, d), with_basis));
    }
    job.labels = job.width && r.limits.sector_blocks;
    Size column = 0, trace_bytes = 0;
    bool transition_basis = false;
    bool density = r.time_pairs.empty() && !r.batch_columns && r.betas.size() <= 8 && job.width > 1;
    Size adjoint_bytes = 0, signatures = 0;
    if (job.width) {
        std::set<Signature> tested;
        for (auto &m : job.measurements) {
            if (!tested.insert(signature(m)).second)
                continue;
            ++signatures;
            auto plan = probes(job.h, m, r);
            Size images = 0;
            bool transform = false;
            for (const auto &op : plan) {
                if (density) {
                    Size storage = 0;
                    for (auto v : op.terms) {
                        if (v->op->source || v->op->dimension > 64) {
                            density = false;
                            break;
                        }
                        const Size dim = v->op->dimension;
                        storage = plus(storage, 512 + dim * dim * 2 * sizeof(Complex));
                    }
                    adjoint_bytes = std::max(adjoint_bytes, storage);
                }
                job.has_labels |= op.label;
                job.labels &= op.label;
                images += !op.label;
                transform |= op.transform;
            }
            transition_basis |= transform;
            if (!r.ground_state) {
                // Streaming keeps one set of compensated sums per distinct
                // signature. The images themselves are shared scratch.
                Size pairs = pair_count(r, plan.size() - r.uniform_count());
                Size probes_bytes = product(plan.size(), sizeof(Measured) + sizeof(FiniteProbe));
                Size keys =
                    product(m.ops.size(), 2 * sizeof(const Insertion *) + sizeof(InsertionKey));
                Size totals =
                    product(plus(plan.size(), pairs), product(r.points(), 2 * sizeof(Complex)));
                Size state = plus(plus(probes_bytes, product(pairs, sizeof(ProductTrace))), totals);
                state = plus(state, time_trace_bytes(r));
                trace_bytes =
                    plus(trace_bytes, plus(plus(state, keys), sizeof(ThermalTrace) + 128));
            }
            // One diagonal entry per operator and one extra column of
            // scratch for a basis change. Signatures are evaluated serially.
            if (transform && !diagonal)
                ++images;
            column = std::max(column, plus(plan.size(), product(images, d)));
        }
    }
    if (r.charge_sweep)
        check(job.labels, "charge sweep requires every observable to be a real diagonal "
                          "charge conserved on every cluster");
    const bool full_basis = job.width && !job.labels && !ground_vector_only(r) && !diagonal;
    const Size budget = r.limits.max_dense_workspace_bytes;
    // The sweep reduces each charge sector once per beta. It never stores
    // a weight vector of dimension d for every grid point.
    Size bytes = r.charge_sweep ? plus(product(d, 512), charge_workspace(d, job.width))
                                : product(d, plus(512, product(r.points(), sizeof(Real))));
    if (!diagonal && r.dense_solver == NLCEDenseSolver::mkl)
        bytes = plus(bytes, mkl_small_scratch);
    if (r.ground_state)
        bytes = plus(bytes, product(product(job.width, d), sizeof(Complex)));
    // Schmidt decomposition needs one reshaped ket and SVD scratch. The
    // smaller side squared is bounded by the product-space dimension.
    if (job.state)
        bytes = plus(bytes, product(d, 12 * sizeof(Complex)));

    // The dense solver is gone when measuring a component. Only the
    // component basis overlaps with the images for one batch.
    auto measurement = [&](Size fixed, Size retained) {
        if (full_basis)
            fixed = plus(fixed, product(product(retained, retained), sizeof(Complex)));
        const Size per = product(column, sizeof(Complex));
        constexpr Size target = 4 * 1024 * 1024;
        const Size desired = r.batch_columns ? r.batch_columns : target / per;
        const Size available = fixed < budget ? (budget - fixed) / per : 0;
        job.batch_columns = std::max<Size>(1, std::min({retained, desired, available}));
        return plus(fixed, product(job.batch_columns, per));
    };
    auto serial_measurement = [&]() {
        if (r.charge_sweep)
            return bytes;
        const Size pairs = pair_count(r, job.width - r.uniform_count());
        Size fixed = plus(bytes, plus(product(job.width, sizeof(Measured)),
                                      product(pairs, sizeof(ProductTrace))));
        fixed =
            plus(fixed, product(plus(job.width, pairs), product(r.points(), 2 * sizeof(Complex))));
        return measurement(plus(fixed, time_trace_bytes(r)), d);
    };
    // Inspecting sectors traverses the product basis but never constructs
    // a dense Hamiltonian. Plain geometry planning stays independent of D.
    // Keep the original routes for transition-resolved traces and for
    // small systems where the extra projections rarely help.
    const bool force = r.sector_streaming.value_or(false);
    // The small-system shortcut is a cost heuristic, never an admission
    // rule. Try the projected sizes even below the threshold when the
    // unprojected dense solve would exceed the available workspace.
    const Size unprojected = full_basis ? with_basis : dense_cost;
    const bool tight = bytes <= budget && d > (budget - bytes) / unprojected / d;
    // A short grid with many spatial insertions amortizes the Gibbs
    // product even without a reduction in block dimension. Avoid adding
    // one cubic matrix product per beta to large unsplit problems.
    const bool many = density && d >= 16 && d <= 1024 && d * r.betas.size() <= 4096 &&
                      job.width >= 3 * r.betas.size() && job.width >= 6 &&
                      job.width > r.uniform_count();
    const bool requested = r.sector_streaming.value_or(d >= 512 || r.plan_sectors || tight || many);
    if (requested && (!r.inspect || r.plan_sectors) && !r.ground_state && !diagonal &&
        !transition_basis && r.limits.sector_blocks && r.automorphisms &&
        d <= Size(std::numeric_limits<int>::max()) &&
        (!r.limits.max_states || d <= *r.limits.max_states) && bytes <= budget) {
        auto sizes = thermal_sectors(Space(job.h), r);
        const Size m = sizes.largest;
        const Size c = sizes.component;
        // Even an unsplit spectrum can serve many different physical
        // insertions. Form one Gibbs matrix per beta instead of applying
        // every set of probes to every eigenvector. Retain the original
        // component path for long grids or if the density route cannot fit.
        const bool projected = force || m < c || sizes.permutation_sites >= 3;
        const bool shared =
            density && full_basis && (many || (signatures > 1 && signatures >= r.betas.size()));
        if ((projected || shared) && sizes.entries <= Size(std::numeric_limits<int>::max())) {
            bool real = r.limits.thermal_real_arithmetic;
            for (auto &term : job.h.terms)
                real &= term.op->real;
            Size fixed = plus(plus(plus(bytes, trace_bytes), sizes.workspace),
                              product(sizes.entries, sizeof(ThermalProjection::Entry)));
            // Real/complex input, tridiagonalization, eigenvectors and
            // work arrays. The retained eigenvectors overlap the lifted
            // batch, but the Hamiltonian is gone during measurement.
            const Size scalar = r.double_precision
                                    ? (real ? sizeof(double) : sizeof(std::complex<double>))
                                    : (real ? sizeof(Real) : sizeof(Complex));
            const Size matrix = product(product(m, m), scalar);
            Size peak = plus(fixed, product(matrix, 5));
            Size width = 0;
            density &= full_basis && adjoint_bytes <= matrix;
            if (full_basis && !density) {
                Size per = product(plus(column, c), sizeof(Complex));
                per = plus(per, product(r.points() + 1, sizeof(Real)));
                Size base = plus(fixed, matrix);
                Size available = base < budget ? (budget - base) / per : 0;
                Size target = r.batch_columns ? r.batch_columns : (4u << 20) / per;
                width = std::max<Size>(1, std::min({m, target, available}));
                peak = std::max(peak, plus(base, product(width, per)));
            }
            // Compare complete peaks. On short grids with many probes the
            // images can dominate the original solve even on a single block.
            bool fits = force || peak <= plus(bytes, product(product(c, c), with_basis));
            if (!fits && density && many && peak <= budget) {
                const Size base = plus(bytes, trace_bytes);
                const Size saved = job.batch_columns;
                const Size component =
                    c == d ? std::numeric_limits<Size>::max()
                           : std::max(plus(base, product(product(c, c), with_basis)),
                                      measurement(base, c));
                const Size serial =
                    std::max(plus(bytes, product(product(d, d), with_basis)), serial_measurement());
                job.batch_columns = saved;
                fits = peak <= std::min(component, serial);
            }
            if ((projected || (density && peak <= budget)) && fits) {
                if (job.labels)
                    peak = std::max(peak, serial_measurement());
                job.sector_stream = true;
                job.sector_density = density;
                job.planned_blocks = std::move(sizes.blocks);
                job.permutation_sites = sizes.permutation_sites;
                job.projection_entries = sizes.entries;
                if (full_basis) {
                    job.stream_block = c;
                    job.batch_columns = width;
                }
                return peak;
            }
        }
    }
    // When every requested trace is diagonal in its initial eigenstate
    // (including a Kubo pair with one scalar), diagonalize and consume a
    // component before starting the next. Inspection stays allocation-free.
    if (!r.inspect && !r.ground_state && full_basis && !transition_basis && r.limits.sector_blocks &&
        bytes < budget) {
        Size block = 0;
        for (const auto &group : Space(job.h).components(true))
            block = std::max(block, group.size());
        if (block < d) {
            const Size fixed = plus(bytes, trace_bytes);
            const Size solve = plus(fixed, product(product(block, block), with_basis));
            const Size bound = std::max(solve, measurement(fixed, block));
            // With many distinct embeddings or a very long grid the
            // simultaneous traces may cost more than the saved basis.
            // Compare both peaks if the unreduced solve can fit.
            if (d <= (budget - bytes) / with_basis / d) {
                Size columns = job.batch_columns;
                Size serial = std::max(bytes + with_basis * d * d, serial_measurement());
                if (serial < bound)
                    return serial;
                job.batch_columns = columns;
            }
            job.stream_block = block;
            return bound;
        }
    }
    const Size measure_bytes = column && !r.ground_state ? serial_measurement() : 0;
    if (diagonal)
        return std::max(bytes, measure_bytes);
    if constexpr (iterative) {
        check(ground_vector_only(r) && !full_basis, "iteration requires a ground vector only");
        constexpr Size minimum = 20; // five times the starting block width
        const bool automatic = r.solver == NLCESolver::automatic;
        const Size preferred = automatic ? 128 : minimum;
        const Size available = bytes < budget ? budget - bytes : 0;
        auto dense = [dense_cost](Size m) { return product(product(m, m), dense_cost); };
        if (d >= minimum && (d >= preferred || d > available / dense_cost / d)) {
            // The two starts are serial. Allow for up to six columns in
            // each of the work blocks, the projected solves and histories.
            Size work =
                plus(product(d, 2048), plus(65536, product(Size(r.max_iterations) + 2, 1280)));
            Size threshold = dense(preferred - 1) <= available ? preferred : minimum;
            work = std::max(work, dense(threshold - 1));
            if (work <= available || !automatic || r.inspect) {
                job.iterative_min = threshold;
                if (automatic) {
                    // Only retry with dense ED if it fits the reserved sector
                    // workspace. Budget the larger phase, not their sum.
                    Size retry = std::min<Size>(d, 256);
                    while (retry >= threshold && dense(retry) > available)
                        retry /= 2;
                    if (retry >= threshold) {
                        job.retry_limit = retry;
                        work = std::max(work, dense(retry));
                    }
                }
                return plus(bytes, work);
            }
            // A tight budget may still admit dense ED after splitting by
            // connected components. Use the normal refinement below.
        }
    }
    // Refine label-only and ground-vector estimates on demand.
    Size block = d;
    const Size coefficient = full_basis ? with_basis : dense_cost;
    if (!r.inspect && r.limits.sector_blocks && !full_basis && bytes < budget &&
        d > (budget - bytes) / coefficient / d) {
        block = 0;
        for (auto &group : Space(job.h).components(true))
            block = std::max(block, group.size());
    }
    return std::max(measure_bytes, plus(bytes, product(product(coefficient, block), block)));
}

template <class Scalar>
void solve_negativity(const Space &space, Job &job, const NLCERequest &r) {
    Negativity<Scalar> cuts;
    Consumer capture;
    if (job.stream_block)
        capture = [&](const Spectrum &part, int first, const std::vector<int> &indices) {
            cuts.capture(part.basis, first, indices);
        };
    auto ed = diagonalize<Scalar>(space, job, r, bool(capture), capture);
    Values therm;
    auto thermal = thermodynamics(ed, r, therm);
    for (auto &placement : job.measurements)
        placement.raw = therm;
    using Dense = typename Negativity<Scalar>::Dense;
    const bool pair = r.automorphisms && r.pair_sectors && r.limits.sector_blocks &&
                      std::all_of(job.h.terms.begin(), job.h.terms.end(),
                                  [](const auto &v) { return v.op->flip; });
    cuts.measure(space, job, thermal, pair, [&](Dense &block) {
        DenseSolver<Dense> solver;
        ++job.dense_blocks[block.rows()];
        return dense_levels(block, solver, false, job, r);
    });
}

void solve(Job &job, const NLCERequest &r) {
    if (job.state && job.state->krylov) {
        evolve(job, {}, {});
        return;
    }
    Space space(job.h);
    bool real = r.limits.thermal_real_arithmetic;
    for (auto &v : job.h.terms)
        real &= v.op->real;
    if (job.state && job.state->thermal_cut()) {
        if (r.double_precision)
            return real ? solve_negativity<double>(space, job, r)
                        : solve_negativity<std::complex<double>>(space, job, r);
        return real ? solve_negativity<Real>(space, job, r)
                    : solve_negativity<Complex>(space, job, r);
    }
    bool vectors = job.state || (job.width && !job.labels);
    ThermalStream stream(job.stream_block ? space.d : 0);
    Consumer consume;
    if (job.stream_block) {
        for (auto &m : job.measurements)
            stream.traces.try_emplace(signature(m), job, r, m);
        consume = [&](const Spectrum &part, int first, const std::vector<int> &input) {
            stream.add(space, job, r, part, first, input);
        };
    }
    auto diagonal = [&]<class Scalar>() {
        if (job.sector_stream)
            return sector_ed<Scalar>(space, job, r, vectors, stream);
        return diagonalize<Scalar>(space,job,r,vectors,consume);
    };
    auto ed = r.double_precision
                  ? (real ? diagonal.template operator()<double>()
                          : diagonal.template operator()<std::complex<double>>())
                  : (real ? diagonal.template operator()<Real>()
                          : diagonal.template operator()<Complex>());
    if (job.state && job.state->evolving()) {
        check(ed.energy.allFinite(), "nonfinite quench spectrum");
        evolve(job, ed.energy, ed.basis);
        return;
    }
    Values therm;
    std::vector<Ensemble> thermal;
    int lowest = -1;
    if (r.ground_state) {
        lowest = ground_index(ed, job);
        if (job.state)
            entanglement(job, ed.ground);
        therm[{Quantity::energy}] = {ed.energy[lowest]};
    } else if (!r.charge_sweep) {
        thermal = thermodynamics(ed, r, therm);
    }
    // Kubo and time-dependent probes can connect different sectors.
    // Only transform after all columns of the common basis are present.
    CudaBlock transitions;
    bool prepared = false;
    std::map<Signature, Values> cache;
    for (auto &placement : job.measurements) {
        placement.raw.insert(therm.begin(), therm.end());
        if (r.uniform_count() || !r.correlations.empty()) {
            auto [it, fresh] = cache.try_emplace(signature(placement));
            if (fresh) {
                if (r.charge_sweep) {
                    it->second = charge_trace(space, ed.energy.data(), ed.origin, placement, r);
                    job.label_responses += response_count(r);
                } else if (r.ground_state)
                    it->second = measure_ground(space, ed, lowest, r, placement);
                else if (consume)
                    it->second = stream.traces.at(it->first).finish(thermal, true);
                else {
                    ThermalTrace trace(job, r, placement);
                    if (!prepared && ed.basis.size() &&
                        std::any_of(trace.plan.begin(), trace.plan.end(),
                                    [](const auto &p) { return p.transform; })) {
                        transitions.prepare(r, job, ed.basis);
                        prepared = true;
                    }
                    trace.add(space, ed, thermal, job, nullptr, &transitions);
                    it->second = trace.finish(thermal, false);
                }
            }
            scatter(placement, it->second);
        }
        for (auto &[key, row] : placement.raw)
            for (auto z : row)
                check(std::isfinite(z.real()) && std::isfinite(z.imag()),
                      "nonfinite finite-cluster value");
    }
}
} // namespace
const FiniteSolver dense_ed{estimate<false>, solve};
const FiniteSolver iterative_ed{estimate<true>, solve};
} // namespace glc::experimental::nlce_detail
