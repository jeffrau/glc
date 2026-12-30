#include "nlce_detail.hpp"
#include <set>

namespace glc::experimental::nlce_detail {
using Mix = std::vector<std::pair<int, Complex>>;
struct Recipe {
    std::vector<Mix> mean, time, corr;
};
struct MeasurementBasis {
    NLCERequest request;
    std::vector<Measurement> physical;
    std::vector<Recipe> recipes;
    std::vector<Size> images;
};

namespace {
using Pair = std::pair<Size, Size>;
using Key = std::array<int, 4>;
using Coordinates = std::map<Key, Complex>;
using Source = std::vector<const Insertion *>;
struct Direct {};

// Incremental interpolation on pivot entries. Always measure actual input
// operators, never a normalized linear combination. A candidate relation is
// checked against every entry, including entries absent from the new source.
struct Span {
    struct Pivot {
        Key key;
        Coordinates original, residual;
        Mix expansion;
    };
    std::vector<Pivot> pivots;
    Mix insert(const Coordinates &original, bool real, int index, bool &added) {
        Coordinates x = original;
        std::map<int, Complex> weights;
        for (auto &p : pivots) {
            auto it = x.find(p.key);
            if (it == x.end() || it->second == Complex{})
                continue;
            Complex a = it->second / p.residual.at(p.key);
            if (real)
                a = a.real();
            for (auto &[k, z] : p.residual)
                x[k] -= a * z;
            for (auto &[i, z] : p.expansion)
                weights[i] += a * z;
        }
        Key key{};
        Real residual = 0;
        for (auto &[k, z] : x) {
            if (!std::isfinite(std::abs(z)))
                throw Direct{};
            if (std::abs(z) > residual) {
                residual = std::abs(z);
                key = k;
            }
        }
        Mix mix;
        Real scale = 0, amplified = 0;
        for (auto &[k, z] : original)
            scale = std::max(scale, std::abs(z));
        for (auto &[i, z] : weights)
            if (z != Complex{}) {
                mix.emplace_back(i, z);
                Real norm = 0;
                for (auto &[k, u] : pivots[i].original)
                    norm = std::max(norm, std::abs(u));
                amplified += std::abs(z) * norm;
            }
        constexpr Real eps = 128 * std::numeric_limits<Real>::epsilon();
        if (residual <= eps * scale) {
            if (!(amplified <= 8 * scale))
                throw Direct{};
            Coordinates error = original, magnitude;
            for (auto [i, a] : mix)
                for (auto &[k, z] : pivots[i].original) {
                    error[k] -= a * z;
                    magnitude[k] += std::abs(a * z);
                }
            for (auto &[k, z] : error)
                if (!(std::abs(z) <= eps * std::abs(magnitude[k])))
                    throw Direct{};
            return mix;
        }
        // Nearly dependent pivots can amplify errors in subsequent images.
        if (!(residual > 1e-9L * scale))
            throw Direct{};
        for (auto &[i, z] : mix)
            z = -z;
        mix.emplace_back(index, 1);
        pivots.push_back({key, original, std::move(x), std::move(mix)});
        added = true;
        return {{index, 1}};
    }
};

// Represent the sum on each ordered support separately. This is sufficient
// for equality, even when the decomposition into supports is not unique.
// Large factored bonds use coordinates in the two factor spans. Never form
// the product matrix to discover a relation.
struct CoordinatesFor {
    struct Factors {
        Span left, right;
        static Mix project(Span &span, const LocalMatrix &m) {
            Coordinates v;
            for (int j = 0; j < m.cols(); ++j)
                m.column(j, [&](int i, Complex z) { v[{0, 0, i, j}] = z; });
            bool fresh = false;
            return span.insert(v, false, int(span.pivots.size()), fresh);
        }
    };
    explicit CoordinatesFor(const Problem &h) : dims(h.dims) {}
    const std::vector<int> &dims;
    std::map<std::pair<int, int>, Factors> factors;
    std::map<Key, Coordinates> cache;
    const Coordinates &entries(const Insertion &v) {
        auto [it, fresh] = cache.try_emplace(Key{v.i, v.j, v.color, 0});
        auto &x = it->second;
        if (!fresh || v.op->zero)
            return x;
        // Use the same tensor coordinates for either order of a bond,
        // including unequal local dimensions. The insertion and its
        // origin remain oriented in the physical recipe.
        bool reverse = v.j >= 0 && v.i > v.j;
        const int l = reverse ? v.j : v.i, r = reverse ? v.i : v.j;
        if (auto op = v.op->source) {
            auto &spans = factors[{l, r}];
            for (auto &f : op->factors) {
                auto a = Factors::project(spans.left, reverse ? f.right : f.left);
                auto b = Factors::project(spans.right, reverse ? f.left : f.right);
                for (auto [i, u] : a)
                    for (auto [j, w] : b)
                        x[{l, r, i, j}] += f.c * u * w;
            }
        } else {
            auto index = [&](int i) {
                return reverse ? i / dims[v.i] + dims[v.j] * (i % dims[v.i]) : i;
            };
            for (int j = 0; j < v.op->dimension; ++j)
                v.op->column(j, [&](int i, Complex z) { x[{l, r, index(i), index(j)}] = z; });
        }
        return x;
    }
};

struct Family {
    std::vector<Source> independent;
    Span span;
    Mix add(CoordinatesFor &coordinates, const Source &source, bool real = false) {
        Coordinates x;
        for (auto v : source)
            for (auto &[key, z] : coordinates.entries(*v)) {
                if (real) {
                    auto k = key;
                    k[3] *= 2;
                    x[k] += z.real();
                    ++k[3];
                    x[k] += z.imag();
                } else
                    x[key] += z;
            }
        bool fresh = false;
        auto mix = span.insert(x, real, int(independent.size()), fresh);
        if (fresh)
            independent.push_back(source);
        return mix;
    }
    void append(Measurement &m, int start) const {
        for (auto &source : independent) {
            for (auto v : source) {
                auto &op = m.ops.emplace_back(*v);
                op.channel = start;
                op.origin = {};
            }
            ++start;
        }
    }
};

template <class F> void responses(const NLCERequest &r, F visit) {
    if (r.susceptibilities) {
        for (auto [a, b] : *r.susceptibilities)
            visit(a, b);
    } else
        for (Size i = 0; i < r.means.size(); ++i)
            for (Size j = i; j < r.means.size(); ++j)
                visit(i, j);
}

Size cost(const NLCERequest &r, Size corr) {
    return plus(plus(r.uniform_count() + corr, product(corr, corr + 1) / 2),
                plus(response_count(r), product(r.time_pairs.size(), r.times.size())));
}

Size prepare(Job &job, const NLCERequest &r, const FiniteSolver &solver, NLCEOrder &row,
             Size available) {
    const bool forced = r.measurement_basis.value_or(false);
    std::map<Signature, Size> signatures;
    auto basis = std::make_shared<MeasurementBasis>();
    Size scratch = 4096, storage = plus(2048, product(job.measurements.size(), 2 * sizeof(Size)));
    storage = plus(storage, product(plus(r.betas.size(), r.times.size()), sizeof(Real)));
    if (plus(storage, scratch) > available)
        throw Direct{};
    Size inputs = 0, work = 0;
    for (auto &m : job.measurements) {
        auto [it, fresh] = signatures.try_emplace(signature(m), signatures.size());
        basis->images.push_back(it->second);
        if (!fresh)
            continue;
        Size corr = 0;
        for (auto &op : m.ops) {
            corr += op.correlation;
            Size entries = op.op->source ? 0 : op.op->local.nonzeros();
            if (auto src = op.op->source) {
                entries = product(src->factors.size(), src->factors.size());
                for (auto &f : src->factors)
                    entries = plus(entries, plus(f.left.nonzeros(), f.right.nonzeros()));
            }
            scratch = plus(scratch, product(1024, plus(1, entries)));
        }
        inputs = plus(inputs, plus(r.uniform_count(), corr));
        work = plus(work, cost(r, corr));
        storage = plus(storage, plus(256, product(m.ops.size(), sizeof(Insertion) * 2)));
        if (plus(storage, scratch) > available)
            throw Direct{};
    }
    if (!forced && signatures.size() == 1 && r.correlations.size() < 3 && r.uniform_count() < 3)
        throw Direct{};
    if (plus(plus(storage, scratch), product(256, product(inputs, inputs))) > available)
        throw Direct{};
    Family mean, time, corr;
    CoordinatesFor coordinates(job.h);
    std::set<Pair> kubo, timed;
    for (Size k = 0; k < job.measurements.size(); ++k) {
        if (basis->images[k] != basis->recipes.size())
            continue;
        auto &m = job.measurements[k];
        auto &q = basis->recipes.emplace_back();
        std::vector<Source> uniform(r.uniform_count());
        for (auto &v : m.ops)
            if (v.correlation)
                q.corr.push_back(corr.add(coordinates, {&v}));
            else
                uniform.at(v.channel).push_back(&v);
        for (Size i = 0; i < r.means.size(); ++i)
            q.mean.push_back(mean.add(coordinates, uniform[i], true));
        for (Size i = r.means.size(); i < uniform.size(); ++i)
            q.time.push_back(time.add(coordinates, uniform[i]));
        responses(r, [&](Size a, Size b) {
            for (auto [i, x] : q.mean[a])
                for (auto [j, y] : q.mean[b])
                    kubo.emplace(std::min(i, j), std::max(i, j));
        });
        for (auto [a, b] : r.time_pairs)
            for (auto [i, x] : q.time[a])
                for (auto [j, y] : q.time[b])
                    timed.emplace(m.anti ? j : i, m.anti ? i : j);
        for (auto family : {&q.mean, &q.time, &q.corr})
            for (auto &mix : *family)
                storage = plus(storage, plus(96, product(2 * sizeof(Mix::value_type), mix.size())));
    }

    auto &u = basis->request;
    u.limits = r.limits;
    u.betas = r.betas;
    u.times = r.times;
    u.time_sum = r.time_sum;
    u.kubo_sum = r.kubo_sum;
    u.ground_state = r.ground_state;
    u.automorphisms = r.automorphisms;
    u.pair_sectors = r.pair_sectors;
    u.inspect = r.inspect;
    u.solver = r.solver;
    u.max_iterations = r.max_iterations;
    u.batch_columns = r.batch_columns;
    u.sector_streaming = r.sector_streaming;
    u.permutation_symmetry = r.permutation_symmetry;
    u.plan_sectors = r.plan_sectors;
    u.double_precision = r.double_precision;
    u.dense_solver = r.dense_solver;
    u.cuda_min_dimension = r.cuda_min_dimension;
    u.max_device_workspace_bytes = r.max_device_workspace_bytes;
    u.means.resize(mean.independent.size());
    u.time_probes.resize(time.independent.size());
    const Size nc = corr.independent.size();
    u.correlations.resize(nc);
    u.susceptibilities.emplace(kubo.begin(), kubo.end());
    u.time_pairs.assign(timed.begin(), timed.end());
    if (!forced && cost(u, nc) >= work)
        throw Direct{};
    Job trial;
    trial.grade = job.grade;
    trial.width = u.uniform_count() + nc;
    trial.basis = basis;
    auto &m = trial.measurements.emplace_back();
    mean.append(m, 0);
    time.append(m, int(u.means.size()));
    corr.append(m, 0);
    storage = plus(storage, product(trial.width, 128));
    auto rows = [&](Size n, Size points) {
        storage = plus(storage, product(n, plus(384, product(3 * sizeof(Complex), points))));
    };
    rows(plus(plus(u.means.size(), kubo.size()), product(nc, nc)), r.points());
    rows(timed.size(), u.times.size());
    if (plus(storage, scratch) > available)
        throw Direct{};
    trial.h = std::move(job.h);
    trial.bytes = solver.estimate(trial, u);
    if (!forced && trial.bytes > r.limits.max_dense_workspace_bytes) {
        job.h = std::move(trial.h);
        throw Direct{};
    }
    basis->physical = std::move(job.measurements);
    job = std::move(trial);
    ++row.basis_solves;
    row.basis_inputs += inputs;
    row.basis_rank += job.width;
    return storage;
}
} // namespace

Size plan_measurements(Job &job, const NLCERequest &r, const FiniteSolver &solver, NLCEOrder &row,
                       Size available) {
    const bool candidate =
        job.h.size >= 8 &&
        (job.measurements.size() > 1 || r.correlations.size() >= 3 || r.uniform_count() >= 3);
    // A shifted Gibbs distribution is nonlinear in the charge. Retain
    // its physical signature even when several embeddings share one ED.
    if (!r.charge_sweep && !job.state && job.width && r.measurement_basis.value_or(candidate)) {
        try {
            return prepare(job, r, solver, row, available);
        } catch (const Direct &) {
            // Use the original images when the reconstruction is unsafe,
            // more expensive, or exceeds the remaining support budget.
        }
    }
    job.bytes = solver.estimate(job, r);
    return 0;
}

// Connected means/products are linear/sesquilinear on a single finite
// graph. Restore every physical row before any inclusion-exclusion.
void solve_measurements(Job &job, const NLCERequest &r, const FiniteSolver &solver) {
    if (!job.basis)
        return solver.solve(job, r);
    auto &basis = *job.basis;
    solver.solve(job, basis.request);
    auto values = std::move(job.measurements.front().raw);
    job.measurements = std::move(basis.physical);
    const Size nc = basis.request.correlations.size();
    using Row = std::vector<Complex>;
    std::vector<const Row *> covariance(nc * nc);
    Values therm;
    for (auto &[key, v] : values) {
        if (key.quantity == Quantity::covariance)
            covariance[key.a * nc + key.b] = &v;
        else if (key.quantity != Quantity::mean && key.quantity != Quantity::susceptibility &&
                 key.quantity != Quantity::time_correlation)
            therm.emplace(key, v);
    }
    for (Size k = 0; k < job.measurements.size(); ++k) {
        auto &m = job.measurements[k];
        auto &q = basis.recipes[basis.images[k]];
        m.raw = therm;
        auto add = [](Row &row, const Row &v, Complex a, bool conjugate = false) {
            for (Size t = 0; t < v.size(); ++t)
                row[t] += a * (conjugate ? std::conj(v[t]) : v[t]);
        };
        for (int a = 0; a < int(q.mean.size()); ++a) {
            auto &row = m.raw[{Quantity::mean, a}];
            row.resize(r.points());
            for (auto [i, x] : q.mean[a])
                add(row, values.at({Quantity::mean, i}), x);
        }
        responses(r, [&](int a, int b) {
            auto &row = m.raw[{Quantity::susceptibility, a, b}];
            row.resize(r.points());
            for (auto [i, x] : q.mean[a])
                for (auto [j, y] : q.mean[b])
                    add(row, values.at({Quantity::susceptibility, std::min(i, j), std::max(i, j)}),
                        x * y);
        });
        for (auto [a, b] : r.time_pairs) {
            auto &row = m.raw[{Quantity::time_correlation, int(a), int(b)}];
            row.resize(r.times.size());
            // C_ij(-t) = conj(C_ji(t)). The embedding step still has
            // its own antiunitary conjugation, including the weights.
            for (auto [i, x] : q.time[a])
                for (auto [j, y] : q.time[b])
                    add(row,
                        values.at({Quantity::time_correlation, m.anti ? j : i, m.anti ? i : j}),
                        std::conj(x) * y, m.anti);
        }
        for (Size a = 0; a < q.corr.size(); ++a)
            for (Size b = 0; b < q.corr.size(); ++b) {
                auto &u = m.ops[a], &v = m.ops[b];
                auto &row =
                    m.raw[{Quantity::covariance, u.channel, v.channel, v.origin - u.origin}];
                row.resize(r.points());
                for (auto [i, x] : q.corr[a])
                    for (auto [j, y] : q.corr[b])
                        add(row, *covariance[i * nc + j], std::conj(x) * y);
            }
    }
}
} // namespace glc::experimental::nlce_detail
