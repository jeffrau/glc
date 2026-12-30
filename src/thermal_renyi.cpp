#include "inventory_budget.hpp"
#include "json_values.hpp"
#include "thermal_renyi.hpp"
#include "compensated_sum.hpp"
#include "local_subsets.hpp"
#include "renyi_json.hpp"
#include "thermal_replica.hpp"
#include <exception>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif
#ifdef GLC_WITH_EXACT
#include "exact.hpp"
namespace glc::exact {
Plan thermal_plan(Json, int);
void thermal_offset(Json &);
} // namespace glc::exact
#endif

namespace glc::experimental {
namespace {
using namespace replica;
using Count = boost::multiprecision::int256_t;
using Masks = std::map<Mask, Count>;

struct Options {
    RenyiRequest request;
    Limits limits;
    int order = 0;
    bool plan = false, boxes = false;
    std::size_t budget = 0;
};

void keys(const json &j, std::initializer_list<std::string_view> names, const char *where) {
    if (!j.is_object())
        throw std::invalid_argument(std::string(where) + " must be an object");
    for (const auto &[name, _] : j.items())
        if (std::find(names.begin(), names.end(), name) == names.end())
            throw std::invalid_argument(std::string("unknown ") + where + " key: " + name);
}

void require(bool ok, const std::string &error) {
    if (!ok)
        throw std::invalid_argument(error);
}

std::size_t positive(const json &v, const char *name, std::size_t max = SIZE_MAX) {
    require(v.is_number_integer() && v > 0 && v.get<std::size_t>() <= max,
            std::string("invalid positive integer for ") + name);
    return v.get<std::size_t>();
}

struct Support {
    Cluster terms;
    int width = 0, height = 0;
    int grade() const {
        return width ? 2 * (width + height - 2) : int(terms.size());
    }
};

// A single exchange across an internal seam changes sign under a common
// pi rotation on one side (choose the axis for each spin component).
// Internal diagonal XYZ bonds and cyclic replica permutations are unchanged.
// Every connected word spanning the box therefore uses each seam twice.
bool cartesian(const Prepared &p) {
    const auto &m = *p.model;
    if (m.atoms.size() != 1 || m.dimension > 2 || p.terms.size() != std::size_t(m.dimension))
        return false;
    std::set<int> seen;
    for (const auto &t : p.terms) {
        if (t.model_bond < 0)
            return false;
        const auto &b = m.bonds[t.model_bond];
        int axis = -1;
        for (int k = 0; k < m.dimension; ++k)
            if (b.displacement[k]) {
                if (axis >= 0 || (b.displacement[k] != 1 && b.displacement[k] != -1))
                    return false;
                axis = k;
            }
        if (axis < 0 || !seen.insert(axis).second)
            return false;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (i != j && b.exchange(i, j) != 0)
                    return false;
    }
    return true;
}

std::vector<Support> supports(const Prepared &p, const Options &o, Progress progress) {
    std::vector<Support> jobs;
    glc::detail::inventory_budget inventory{o.limits.max_support_workspace_bytes};
    if (!o.boxes) {
        // No transfer of ordinary trace shortcuts to a replicated trace.
        auto limits = o.limits;
        limits.selection_rules = false;
        auto clusters = enumerate_clusters(p, o.order, limits, progress);
        inventory.clusters(clusters);
        inventory.take(clusters.size(), sizeof(Support));
        jobs.reserve(clusters.size());
        for (auto &c : clusters)
            jobs.push_back({std::move(c)});
        return jobs;
    }
    for (int span = 1; 2 * span <= o.order; ++span) {
        for (int x = 0; x <= span; ++x) {
            int y = span - x;
            if (p.model->dimension == 1 && y)
                continue;
            if (jobs.size() >= o.limits.cluster_limit())
                throw std::length_error("thermal rectangles exceed max_clusters");
            inventory.take(1, 3 * sizeof(Support) + 16);
            Support job{{}, x + 1, y + 1};
            for (int i = 0; i <= x; ++i)
                for (int j = 0; j <= y; ++j)
                    for (int t = 0; t < int(p.terms.size()); ++t) {
                        const auto delta = p.terms[t].sites[1].cell;
                        if (i + delta[0] >= 0 && i + delta[0] <= x && j + delta[1] >= 0 &&
                            j + delta[1] <= y) {
                            inventory.take(1, 3 * sizeof(Instance));
                            job.terms.push_back({t, {i, j, 0}});
                        }
                    }
            jobs.push_back(std::move(job));
        }
    }
    return jobs;
}

struct Counters {
    std::size_t masks = 0, states = 0, block = 0, bytes = 0;
    bool narrow = false;
};

template <class R> struct Weight {
    Table<R> data;
    Counters counts;
};

template <class R> R factor(const Count &count, int denominator) {
    if constexpr (std::is_same_v<R, Real>)
        return count.convert_to<Real>() / denominator;
#ifdef GLC_WITH_EXACT
    else
        return exact::ratio(exact::Z(count.str()), exact::Z(denominator));
#endif
}

// Count one history per connected component and one active cut, including
// the larger of its two sides. Purity only needs a single reduced entry.
template <class T, class S, class R>
void contract(Weight<R> &weight, const Basis &basis, const Rows<T> &rows, const Masks &masks,
              const Options &o, const R &scale, std::size_t power_bytes, std::size_t scalar_bytes,
              std::size_t assembly) {
    const Layout layout(rows, o.limits.sector_blocks);
    auto &stats = weight.counts;
    stats.block = layout.largest;
    const auto &indices = o.request.indices;
    const int n = o.order;
    const int degree = std::min(n, *std::max_element(indices.begin(), indices.end()));
    long double bytes = assembly + 128.L * basis.size +
                        static_cast<long double>(layout.entries) * (n - 1) * power_bytes +
                        (n + 1.L) * (4 * n + 12 + 4 * indices.size()) * scalar_bytes;
    if (degree > 2) {
        int largest = 0;
        for (const auto &[mask, _] : masks) {
            int d = 1;
            for (int j = 0; j < int(basis.dims.size()); ++j)
                if (mask & (Mask(1) << j))
                    d *= basis.dims[j];
            largest = std::max({largest, d, basis.size / d});
        }
        bytes += 4.L * n * largest * largest * scalar_bytes;
    }
    if (bytes > o.budget && !o.plan)
        throw std::length_error("thermal Renyi replica exceeds per-worker workspace at " +
                                std::to_string(basis.size) + " states");
    stats.bytes = bytes >= SIZE_MAX ? SIZE_MAX : std::size_t(bytes);
    if (o.plan)
        return;
    Powers<T, S, R> powers(layout, rows, n, scale);
    for (const auto &[mask, multiplicity] : masks) {
        auto value = powers.information(basis, mask, indices);
        const R times = factor<R>(multiplicity, 1 << o.request.planes.size());
        for (std::size_t j = 0; j < indices.size(); ++j)
            for (int k = 0; k <= n; ++k)
                weight.data[j][k] += times * value[j][k];
    }
}

void solve(Weight<Real> &weight, const Prepared &p, const Support &job, const Basis &basis,
           const Masks &masks, const Options &o, std::nullptr_t) {
    auto h = sparse_cluster_operator(p, job.terms, basis);
    Rows<Complex> rows(basis.size);
    for (int j = 0; j < h.outerSize(); ++j)
        for (Sparse::InnerIterator it(h, j); it; ++it)
            if (it.value() != Complex{})
                rows[it.row()].emplace_back(it.col(), -it.value());
    contract<Complex, Complex, Real>(weight, basis, rows, masks, o, 1, sizeof(Complex),
                                     sizeof(Complex), 4 * h.nonZeros() * sizeof(Complex));
}

#ifdef GLC_WITH_EXACT
Prepared inventory(const exact::Plan &plan) {
    Prepared p;
    p.model = &plan.model;
    p.diagonal_links.resize(plan.model.bonds.size(), false);
    for (int i = 0; i < int(plan.vertices.size()); ++i)
        if (plan.vertices[i].h != std::array<exact::Q, 4>{})
            p.terms.push_back({-1, {{{}, i}}, {}, {}});
    for (int i = 0; i < int(plan.edges.size()); ++i) {
        const auto &b = plan.model.bonds[i];
        if (plan.edges[i].h != exact::XYZ{})
            p.terms.push_back({i, {{{}, b.a}, {b.displacement, b.b}}, {}, {}});
    }
    return p;
}

void solve(Weight<exact::Q> &weight, const Prepared &p, const Support &job, const Basis &basis,
           const Masks &masks, const Options &o, const exact::Plan *plan) {
    using exact::Q;
    using exact::Z;
    exact::Stats stats;
    Z scale = 1, norm = 1;
    auto h = exact::thermal_rows(*plan, p, job.terms, basis, scale, stats);
    for (const auto &row : h) {
        Z r = 0;
        for (const auto &step : row)
            r += abs(step.a);
        if (r > norm)
            norm = r;
    }
    if (stats.workspace > o.budget / 2)
        throw std::length_error("thermal Renyi integer rows exceed workspace");
    // Bound every signed partial row sum before selecting machine words.
    // Partial traces and all contractions always accumulate in GMP.
    Z bound;
    mpz_pow_ui(bound.get_mpz_t(), norm.get_mpz_t(), o.order - 1);
    const std::size_t matrix_bytes = 48 + exact::bits(bound) / 8;
    const std::size_t qbytes = 128 + o.order * (exact::bits(norm) + exact::bits(scale) + 96) / 4;
    auto run = [&]<class T>() {
        Rows<T> rows(h.size());
        for (std::size_t i = 0; i < h.size(); ++i)
            for (const auto &step : h[i]) {
                if constexpr (std::is_same_v<T, long>)
                    rows[i].emplace_back(step.col, step.a.get_si());
                else
                    rows[i].emplace_back(step.col, step.a);
            }
        contract<T, Z, Q>(weight, basis, rows, masks, o, Q(scale),
                          weight.counts.narrow ? sizeof(long) : matrix_bytes, qbytes,
                          2 * stats.workspace);
    };
    weight.counts.narrow = !plan->force_gmp && mpz_fits_slong_p(bound.get_mpz_t());
    if (weight.counts.narrow)
        run.template operator()<long>();
    else
        run.template operator()<Z>();
}
#endif

template <class Backend>
json calculate(const Prepared &p, const Options &o, Progress progress, Backend backend) {
#ifdef GLC_WITH_EXACT
    using R = std::conditional_t<std::is_same_v<Backend, std::nullptr_t>, Real, exact::Q>;
#else
    using R = Real;
#endif
    CutGeometry geometry(*p.model, o.request.planes);
    auto jobs = supports(p, o, progress);
    const auto &indices = o.request.indices;
    const int n = o.order;
    // The same catalogue and linked tables are needed by a planned solve.
    // Exact coefficients may also allocate variable-length GMP limbs.
    glc::detail::inventory_budget storage{o.limits.max_support_workspace_bytes};
    storage.take(jobs.capacity(), sizeof(Support));
    for (const auto &job : jobs) {
        storage.take(1, 2 * sizeof(void *));
        storage.take(job.terms.capacity(), sizeof(Instance));
        if (job.grade() < jobs.back().grade()) {
            storage.take(1, sizeof(Table<R>) + 8 * sizeof(void *));
            if (o.boxes)
                storage.take(1, sizeof(std::pair<int, int>));
            else {
                storage.take(1, sizeof(Cluster));
                storage.take(job.terms.size(), sizeof(Instance));
            }
            storage.take(indices.size(), sizeof(Polynomial<R>) + 2 * sizeof(void *) +
                                             (n + 1) * sizeof(R));
        }
    }
    auto zero = Table<R>(indices.size(), Polynomial<R>(n + 1));
    auto total = zero, error = zero;
    std::map<Cluster, Table<R>> previous;
    std::map<std::pair<int, int>, Table<R>> boxes;
    Counters peak;
    std::size_t solves = 0, narrow = 0;
    Real residual = 0;
    auto finite = [&](const Support &job) {
        Weight<R> w{zero, {}};
        auto sites = cluster_sites(p, job.terms);
        auto masks = geometry.weights<Count>(sites);
        if (!masks.empty()) {
            Basis b(*p.model, sites, o.limits);
            if (std::size_t(b.size) > b.support_bytes / 128)
                throw std::length_error("thermal Renyi basis exceeds max_support_workspace_bytes");
            if (std::size_t(b.size) > o.budget / 128)
                throw std::length_error("thermal Renyi basis exceeds workspace");
            w.counts.masks = masks.size();
            w.counts.states = b.size;
            solve(w, p, job, b, masks, o, backend);
        }
        return w;
    };
    auto reduce = [&](const Support &job, Weight<R> &w) {
        auto &s = w.counts;
        peak.masks += s.masks;
        peak.block = std::max(peak.block, s.block);
        peak.states = std::max(peak.states, s.states);
        peak.bytes = std::max(peak.bytes, s.bytes);
        narrow += s.narrow;
        solves += s.masks != 0;
        if (o.plan)
            return;
        // A complete sum over cut translations is unchanged by translating
        // the child. Keep repeated occurrences of its canonical support.
        auto subtract = [&](const Table<R> &child, int count) {
            for (std::size_t i = 0; i < indices.size(); ++i)
                for (int k = 2; k <= n; ++k)
                    w.data[i][k] -= count * child[i][k];
        };
        if (o.boxes) {
            for (const auto &[shape, child] : boxes)
                if (shape.first <= job.width && shape.second <= job.height)
                    subtract(child,
                             (job.width - shape.first + 1) * (job.height - shape.second + 1));
        } else {
            const auto cap = o.limits.max_support_workspace_bytes /
                             (sizeof(Cluster) + job.terms.size() * sizeof(Instance) + 16);
            for (auto &child :
                 local_detail::local_children(p, job.terms, cap, "max_support_workspace_bytes")) {
                const auto key = canonicalize(p, std::move(child)).terms;
                subtract(previous.at(key), 1);
            }
        }
        for (std::size_t i = 0; i < indices.size(); ++i)
            for (int k = 0; k <= n; ++k) {
                auto &v = w.data[i][k];
                if constexpr (std::is_same_v<R, Real>) {
                    if (!std::isfinite(v))
                        throw std::overflow_error("nonfinite thermal Renyi series");
                }
                if (k < 2 || k < job.grade()) {
                    if constexpr (std::is_same_v<R, Real>)
                        residual = std::max(residual, std::abs(v));
                    else if (v != 0)
                        throw std::logic_error("nonzero forbidden thermal Renyi coefficient");
                    v = 0;
                } else if constexpr (std::is_same_v<R, Real>)
                    detail::add_compensated(total[i][k], error[i][k], v);
                else
                    total[i][k] += v;
            }
        if (job.grade() < jobs.back().grade()) {
            if (o.boxes)
                boxes.emplace(std::pair{job.width, job.height}, std::move(w.data));
            else
                previous.emplace(job.terms, std::move(w.data));
        }
    };
    // A bounded batch of independent traces, followed by deterministic
    // subtraction in increasing support order, also for repeated embeddings.
    const int workers = std::max(1, int(std::min<std::size_t>(o.limits.threads, jobs.size())));
    for (std::size_t first = 0; first < jobs.size(); first += workers) {
        const int batch = std::min<std::size_t>(workers, jobs.size() - first);
        std::vector<Weight<R>> results(batch);
        std::vector<std::exception_ptr> errors(batch);
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(workers) if (batch > 1)
#endif
        for (int i = 0; i < batch; ++i) {
            try {
                results[i] = finite(jobs[first + i]);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
        for (int i = 0; i < batch; ++i) {
            if (errors[i])
                std::rethrow_exception(errors[i]);
            reduce(jobs[first + i], results[i]);
        }
    }
    if constexpr (std::is_same_v<R, Real>)
        for (std::size_t i = 0; i < indices.size(); ++i)
            for (int k = 2; k <= n; ++k)
                total[i][k] += error[i][k];
    json out = {{"algorithm", o.boxes ? "rectangles" : "clusters"},
                {"cluster_count", jobs.size()},
                {"cut_clusters", solves},
                {"cut_masks", peak.masks},
                {"worker_threads", workers},
                {"largest_cluster_states", peak.states},
                {"largest_thermal_block", peak.block},
                {"peak_worker_workspace_estimate", peak.bytes},
                {"worker_workspace_limit", o.budget},
                {"fits_workspace", peak.bytes <= o.budget},
                {"forbidden_weight_residual", residual},
                {"plan_only", o.plan}};
    if constexpr (!std::is_same_v<R, Real>)
        out["fixed_width_power_clusters"] = narrow;
    auto &section = out["renyi_mutual_information"];
    section["normalization"] = "per primitive cell parallel to the intersection";
    section["codimension"] = o.request.planes.size();
    section["convention"] = "natural logarithms, mean over orthants, positive side N.r >= offset";
    if (!o.plan)
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto &row = section["coefficients"][std::to_string(indices[i])];
            for (const auto &x : total[i]) {
#ifdef GLC_WITH_EXACT
                if constexpr (!std::is_same_v<R, Real>)
                    row.push_back(x.get_str());
                else
#endif
                {
                    if (!std::isfinite(double(x)))
                        throw std::overflow_error("thermal Renyi coefficient outside JSON range");
                    row.push_back(x);
                }
            }
        }
    return out;
}
} // namespace

Json thermal_renyi_json(const Json &input, int override_order, Progress progress,
                        const Model &model) {
    keys(input,
         {"experimental", "renyi_mutual_information", "model", "expansion", "limits", "symmetry",
          "conventions"},
         "thermal Renyi request");
    const auto &e = input.at("expansion");
    keys(e, {"kind", "order", "arithmetic", "algorithm"}, "expansion");
    require(input.value("experimental", "") == "thermal_renyi_v1" &&
                e.at("kind") == "high_temperature" &&
                e.value("algorithm", "clusters") == "clusters",
            "thermal Renyi mutual information requires high_temperature spin clusters");
    auto section = input.at("renyi_mutual_information");
    keys(section, {"planes", "indices", "plan_only", "method"}, "renyi_mutual_information");
    const auto method = section.value("method", "auto");
    require(method == "auto" || method == "clusters" || method == "rectangles",
            "thermal Renyi method must be auto, clusters or rectangles");
    const auto mode = e.value("arithmetic", "floating");
    const bool rational = mode == "rational";
    require(rational || mode == "floating", "unsupported thermal Renyi arithmetic");
    if (input.contains("symmetry")) {
        const auto &sym = input.at("symmetry");
        keys(sym, {"enabled"}, "symmetry");
        require(!sym.value("enabled", false), "thermal Renyi cuts support translations only");
    }
    const auto l = input.value("limits", json::object());
    keys(l,
         {"max_states", "max_clusters", "threads", "max_local_workspace_bytes",
          "max_support_workspace_bytes", "exact_workspace_bytes", "exact_kernel", "sector_blocks",
          "parallel_enumeration"},
         "limits");
    Options o;
    auto &limits = o.limits;
    o.order =
        int(positive(override_order >= 0 ? json(override_order) : e.at("order"), "order", 32));
    require(o.order >= 2, "thermal Renyi order must be at least two");
    o.plan = section.value("plan_only", false);
    limits.threads = int(positive(l.value("threads", json(1)), "threads", 256));
#ifndef GLC_HAVE_OPENMP
    require(limits.threads == 1, "this build has no OpenMP support");
#endif
    if (l.contains("max_states"))
        limits.max_states = positive(l.at("max_states"), "max_states", INT_MAX);
    limits.max_clusters = cluster_limit_from_json(l);
    if (l.contains("max_support_workspace_bytes"))
        limits.max_support_workspace_bytes =
            positive(l.at("max_support_workspace_bytes"), "max_support_workspace_bytes");
    limits.sector_blocks = l.value("sector_blocks", true);
    limits.parallel_enumeration = l.value("parallel_enumeration", true);
    if (l.contains("max_local_workspace_bytes"))
        limits.max_dense_workspace_bytes =
            positive(l.at("max_local_workspace_bytes"), "max_local_workspace_bytes");
    o.budget = limits.dense_bytes_per_worker();
    auto run = [&](const Prepared &p, auto backend) {
        o.request = parse_cut_request(input, section);
        o.boxes = method != "clusters" && cartesian(p);
        require(method != "rectangles" || o.boxes,
                "rectangles require one spin per cell, zero onsite terms and nearest-neighbour "
                "Cartesian diagonal XYZ exchange in one or two dimensions");
        return calculate(p, o, progress, backend);
    };
    Json result;
    if (rational) {
#ifdef GLC_WITH_EXACT
        auto raw = input;
        raw.erase("experimental");
        raw.erase("renyi_mutual_information");
        raw.erase("conventions");
        raw.at("expansion").erase("algorithm");
        if (raw.contains("limits")) {
            raw["limits"].erase("max_local_workspace_bytes");
            raw["limits"].erase("max_support_workspace_bytes");
        }
        if (section.contains("planes"))
            for (auto &v : section.at("planes"))
                if (v.contains("offset") && v.at("offset").is_string())
                    exact::thermal_offset(v.at("offset"));
        auto plan = exact::thermal_plan(std::move(raw), o.order);
        plan.workspace_bytes = std::min({plan.workspace_bytes, limits.max_dense_workspace_bytes,
                                         limits.max_support_workspace_bytes});
        o.budget = plan.workspace_bytes / limits.threads;
        result = run(inventory(plan), &plan);
#else
        throw std::invalid_argument("rational thermal Renyi requires GLC_WITH_EXACT");
#endif
    } else {
        require(!l.contains("exact_kernel") && !l.contains("exact_workspace_bytes"),
                "exact limits require rational arithmetic");
        auto centered = model;
        // A scalar shift of a local term cancels on each finite support.
        // Remove it before adding small interactions to a large energy origin.
        for (auto &atom : centered.atoms)
            if (atom.onsite.size()) {
                const Complex shift = atom.onsite(0, 0);
                atom.onsite.diagonal().array() -= shift;
            }
        result = run(prepare_high_temperature(centered, {}), nullptr);
    }
    result["input"] = input;
    result["input"]["expansion"]["order"] = o.order;
    result["schema_version"] = 1;
    result["software_version"] = GLC_VERSION;
    result["experimental"] = "thermal_renyi_v1";
    result["backend"] = "high_temperature";
    result["arithmetic"] = mode;
    result["computed_order"] = o.order;
    result["variable"] = "beta";
    return result;
}
} // namespace glc::experimental
