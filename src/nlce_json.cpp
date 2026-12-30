#include "json_values.hpp"
#include "nlce_json.hpp"
#include "glc/symmetry.hpp"
#include "local_json.hpp"
#include "nlce_cuda.hpp"
#include "thermal_json.hpp"
namespace glc {
using experimental::nlce_detail::check;
namespace {
using namespace experimental;
void allowed(const json &j, std::initializer_list<std::string_view> names) {
    check(j.is_object(), "expected object");
    for (auto &[k, _] : j.items())
        check(std::find(names.begin(), names.end(), k) != names.end(), "unsupported option " + k);
}
int integer(const json &x) {
    check(x.is_number_integer() && x >= std::numeric_limits<int>::min() &&
              x <= std::numeric_limits<int>::max(),
          "expected an integer index");
    return x.get<int>();
}
Cell offset(const json &x, int dim) {
    check(x.is_array() && !x.empty() && x.size() <= 3, "invalid displacement");
    Cell d{};
    for (int i = 0; i < int(x.size()); ++i) {
        d[i] = integer(x[i]);
        check(i < dim || d[i] == 0, "shift outside periodic axes");
    }
    return d;
}
Site site(const json &j, int dim) {
    check(j.is_array() && j.size() == 2, "expected site and shift");
    return {offset(j[1], dim), integer(j[0])};
}
Scheme scheme(const json &s, int dim) {
    Scheme result;
    using K = Scheme::Kind;
    auto kind = s.at("kind").get<std::string>();
    if (kind == "units") {
        allowed(s, {"kind", "units", "remaining"});
        result.kind = K::units;
        auto rest = s.value("remaining", "error");
        check(rest == "bonds" || rest == "error", "unknown policy for uncovered bonds");
        result.remaining_bonds = rest == "bonds";
        check(s.at("units").is_array(), "expected an array of units");
        for (auto &unit : s.at("units")) {
            check(unit.is_array(), "expected a list of placed links");
            Unit links;
            for (auto &l : unit) {
                check(l.is_array() && l.size() == 2, "expected a placed link");
                links.push_back({site(l[0], dim), site(l[1], dim)});
            }
            result.units.push_back(std::move(links));
        }
    } else if (kind == "rectangles") {
        allowed(s, {"kind", "ordering"});
        result.kind = K::rectangles;
        auto order = s.value("ordering", "area");
        if (order == "extent")
            result.ordering = Scheme::Ordering::extent;
        else if (order == "arithmetic")
            result.ordering = Scheme::Ordering::arithmetic;
        else
            check(order == "area", "unknown rectangle ordering");
    } else {
        allowed(s, {"kind"});
        if (kind == "cells")
            result.kind = K::cells;
        else if (kind == "bonds")
            result.kind = K::bonds;
        else
            check(kind == "sites", "unknown scheme");
    }
    return result;
}
void parse_cuts(const json &q, const NLCERequest &r, const OperatorModel &model,
                nlce_detail::State &state) {
    if (q.at("kind") == "log_negativity") {
        allowed(q, {"kind", "planes"});
        check(!r.ground_state && !r.betas.empty() && !r.uniform_count() && r.correlations.empty(),
              "log_negativity requires an unmeasured thermal NLCE");
        check(!r.sector_streaming.value_or(false) && !r.batch_columns &&
                  !r.measurement_basis.value_or(false),
              "log_negativity needs complete components and excludes probe batching, "
              "measurement basis reduction and sector streaming");
        state.kind = nlce_detail::State::Kind::negativity;
    } else {
        allowed(q, {"kind", "planes", "indices"});
        check(q.at("kind") == "entanglement" && r.ground_state && r.means.empty() &&
                  r.correlations.empty(),
              "entanglement requires an unmeasured ground-state NLCE");
    }
    check(q.at("planes").is_array() && !q.at("planes").empty() &&
              q.at("planes").size() <= std::size_t(model.dimension),
          "invalid cut planes");
    for (auto &p : q.at("planes")) {
        allowed(p, {"normal", "offset"});
        check(p.at("normal").size() == std::size_t(model.dimension) && p.at("offset").is_number(),
              "cut requires a normal of lattice dimension and a real offset");
        state.planes.push_back(
            {offset(p.at("normal"), model.dimension), p.at("offset").get<Real>()});
    }
    if (state.thermal_cut())
        return;
    check(q.at("indices").is_array() && !q.at("indices").empty(), "missing entropy indices");
    std::set<Real> seen;
    for (auto &a : q.at("indices")) {
        check(a.is_number() && a > 0 && std::isfinite(a.get<double>()) &&
                  seen.insert(a.get<Real>()).second,
              "expected distinct positive indices");
        state.indices.push_back(a.get<Real>());
    }
}

void parse_initial(const json &q, const NLCERequest &r, const OperatorModel &model,
                   nlce_detail::State &state) {
    using K = nlce_detail::State::Kind;
    check(!r.ground_state && !r.batch_columns && !nlce_detail::response_count(r) &&
              r.correlations.empty() && r.solver != NLCESolver::xdiag,
          "quench and diagonal ensemble support expectations only, without thermal options");
    if (q.at("kind") == "quench") {
        if (state.krylov) {
            allowed(q, {"kind", "initial", "times", "krylov_dimension", "max_steps", "tolerance"});
            state.vectors = integer(q.value("krylov_dimension", json(32)));
            state.max_steps = integer(q.value("max_steps", json(10000)));
            auto tol = q.value("tolerance", json(1e-12));
            check(state.vectors >= 2 && state.max_steps > 0 && tol.is_number() && tol > 0 &&
                      tol < 1,
                  "invalid Krylov dimension, step limit or tolerance");
            state.tolerance = tol.get<Real>();
        } else
            allowed(q, {"kind", "initial", "times"});
        state.kind = K::quench;
        check(q.at("times").is_array() && !q.at("times").empty(), "missing quench times");
        for (auto &t : q.at("times")) {
            check(t.is_number() && std::isfinite(t.get<double>()), "invalid quench time");
            state.times.push_back(t.get<Real>());
        }
    } else {
        allowed(q, {"kind", "initial", "energy_tolerance"});
        check(q.at("kind") == "diagonal_ensemble", "unknown state calculation");
        state.kind = K::ensemble;
        if (q.contains("energy_tolerance")) {
            auto &x = q.at("energy_tolerance");
            check(x.is_number() && x >= 0 && std::isfinite(x.get<double>()),
                  "expected nonnegative energy_tolerance");
            state.energy_tolerance = x.get<Real>();
        }
    }
    const auto &initial = q.at("initial");
    check(initial.is_array() && initial.size() == model.sites.size(),
          "expected one initial ket per model site");
    for (auto &v : initial) {
        const auto &site = model.sites.at(state.kets.size());
        check(v.is_array() && v.size() == std::size_t(site.dimension()),
              "wrong dimension for initial ket");
        auto &ket = state.kets.emplace_back();
        Real norm = 0;
        for (auto &z : v) {
            check(z.is_array() && z.size() == 2 && z[0].is_number() && z[1].is_number(),
                  "expected complex amplitude as [real, imaginary]");
            norm += std::norm(ket.emplace_back(z[0].get<Real>(), z[1].get<Real>()));
        }
        check(std::abs(norm - 1) < 1e-12L, "initial ket must be normalized");
        for (auto &z : ket)
            z /= std::sqrt(norm);
    }
}

json encode(const NLCERequest &r, const NLCEResult &result) {
    json plan = {{"spatial_operations", result.spatial_operations},
                 {"spatial_note", result.spatial_note},
                 {"residual_bonds", result.residual},
                 {"unit_incidence", result.unit_incidence},
                 {"units", json::array()},
                 {"orders", json::array()},
                 {"graphs", r.graphs},
                 {"weight_reuse", r.weight_reuse},
                 {"sector_blocks", r.limits.sector_blocks},
                 {"automorphisms", r.automorphisms},
                 {"pair_sectors", r.pair_sectors},
                 {"factored_operators", result.factored_operators},
                 {"operator_cache_bytes", result.operator_cache_bytes},
                 {"peak_batch_estimate_bytes", result.peak_workspace}};
    if (r.spatial && r.limits.symmetry) {
        if (r.limits.symmetry->mode == SymmetryRequest::Mode::Axial)
            plan["spin_action"] = "axial";
        if (r.limits.symmetry->mode == SymmetryRequest::Mode::SpinSpace)
            plan["spin_action"] = "spin_space";
        if (r.limits.symmetry->antiunitary)
            plan["antiunitary_operations"] = result.antiunitary_operations;
    }
    for (auto &u : result.units) {
        auto links = json::array();
        for (auto &l : u)
            links.push_back({{l[0].basis, l[0].cell}, {l[1].basis, l[1].cell}});
        plan["units"].push_back(links);
    }
    for (auto &row : result.orders) {
        json j = {{"order", row.order},
                  {"translated", row.translated},
                  {"representatives", row.representatives},
                  {"solves", row.solves},
                  {"children", row.children},
                  {"weights", row.weights},
                  {"subtractions", row.subtractions},
                  {"largest_sites", row.largest_sites},
                  {"largest_dimension", row.dimension},
                  {"workspace_bound_bytes", row.workspace}};
        if (!row.cuda_fallbacks.empty())
            j["cuda_fallbacks"] = row.cuda_fallbacks;
        if (row.cuda_workspace)
            j["cuda_workspace_bytes"] = row.cuda_workspace;
        if (row.basis_solves) {
            j["measurement_basis_solves"] = row.basis_solves;
            j["measurement_inputs"] = row.basis_inputs;
            j["measurement_rank"] = row.basis_rank;
        }
        if (row.sector_streams) {
            j["sector_streams"] = row.sector_streams;
            j["density_solves"] = row.density_solves;
            j["permutation_solves"] = row.permutation_solves;
            j["max_permutation_sites"] = row.max_permutation_sites;
            j["sector_dimensions"] = json::array();
            for (auto [d, count] : row.planned_blocks)
                j["sector_dimensions"].push_back({{"dimension", d}, {"count", count}});
        }
        j["site_counts"] = json::array();
        for (auto [sites, count] : row.sizes)
            j["site_counts"].push_back({{"sites", sites}, {"translated", count}});
        if (r.ground_state)
            j["xdiag_candidates"] = row.iterative_candidates;
        if (result.physical_spins)
            j["largest_spins"] = row.largest_spins;
        if (!r.inspect) {
            if (row.min_cluster_gap) {
                check(std::isfinite(double(*row.min_cluster_gap)) &&
                          double(*row.min_cluster_gap) > 0,
                      "finite gap outside JSON range");
                j["min_cluster_gap"] = *row.min_cluster_gap;
            }
            j["largest_sector"] = row.largest_sector;
            j["sectors"] = row.sectors;
            j["max_generators"] = row.max_generators;
            j["reused_components"] = row.reused_components;
            j["reused_states"] = row.reused_states;
            j["dense_blocks"] = json::array();
            for (auto [d, count] : row.dense_blocks)
                j["dense_blocks"].push_back({{"dimension", d}, {"count", count}});
            j["mkl_blocks"] = json::array();
            for (auto [d, count] : row.mkl_blocks)
                j["mkl_blocks"].push_back({{"dimension", d}, {"count", count}});
            if (!row.mkl_routines.empty())
                j["mkl_routines"] = row.mkl_routines;
            j["cuda_blocks"] = json::array();
            for (auto [d, count] : row.cuda_blocks)
                j["cuda_blocks"].push_back({{"dimension", d}, {"count", count}});
            if (!row.cuda_routines.empty())
                j["cuda_routines"] = row.cuda_routines;
            j["projected_solves"] = row.projected;
            j["label_solves"] = row.label_solves;
            if (r.ground_state) {
                j["xdiag_blocks"] = json::array();
                for (auto [d, count] : row.iterative_blocks)
                    j["xdiag_blocks"].push_back({{"dimension", d}, {"count", count}});
                j["xdiag_solves"] = row.iterative_solves;
                j["dense_retries"] = row.dense_retries;
                j["xdiag_restarts"] = row.restarts;
                if (row.iterative_solves) {
                    j["max_iterations"] = row.max_iterations;
                    j["max_relative_residual"] = row.max_relative_residual;
                }
            } else {
                j["label_responses"] = row.label_responses;
                if (!r.time_pairs.empty()) {
                    j["time_direct_sums"] = row.time_direct_sums;
                    j["time_recurrence_sums"] = row.time_recurrence_sums;
                    j["time_moment_sums"] = row.time_moment_sums;
                }
                if (nlce_detail::response_count(r) && !r.charge_sweep) {
                    j["kubo_direct_sums"] = row.kubo_direct_sums;
                    j["kubo_regrouped_sums"] = row.kubo_regrouped_sums;
                    j["kubo_direct_terms"] = row.kubo_direct_terms;
                    j["kubo_regrouped_terms"] = row.kubo_regrouped_terms;
                }
                j["batched_solves"] = row.batched_solves;
                j["batch_columns"] = row.batch_columns;
                j["streamed_solves"] = row.streamed_solves;
                j["largest_streamed_component"] = row.largest_streamed_component;
            }
        }
        plan["orders"].push_back(j);
    }
    return plan;
}
} // namespace
json nlce_json(const json &input, int override_order, Progress progress, const char *version) {
    using namespace experimental;
    allowed(input, {"model", "expansion", "limits", "symmetry", "observables", "observable",
                    "susceptibilities", "static_structure", "time_correlations"});
    const auto &e = input.at("expansion");
    allowed(e, {"kind", "order", "temperatures", "betas", "arithmetic", "scheme", "plan_only",
                "solver", "dense_solver", "ground_state", "state", "charge_sweep"});
    const auto arithmetic = e.value("arithmetic", "floating");
    check(arithmetic == "floating" || arithmetic == "double",
          "expected floating or double arithmetic");
    const auto solver = e.value("solver", "auto");
    const bool krylov = solver == "krylov";
    if (krylov)
        check(e.contains("state") && e.at("state").at("kind") == "quench",
              "Krylov propagation requires a quench");
    else
        check(solver == "ed" || solver == "xdiag" || solver == "auto",
              "expected solver auto, ed or xdiag");
    auto s = input.value("symmetry", json::object());
    const auto action = s.value("action", "fixed");
    check(action == "fixed" || action == "axial" || action == "spin_space",
          "expected fixed, axial or spin_space spatial action");
    if (action != "fixed")
        allowed(s, {"enabled", "geometry_tolerance", "action", "tensor_tolerance", "frames",
                    "max_operations", "max_bytes", "require_reduction", "antiunitary"});
    else
        allowed(s, {"enabled", "geometry_tolerance", "action"});
    NLCERequest r;
    r.double_precision = arithmetic == "double";
    const auto dense = e.value("dense_solver", "auto");
    check(dense == "auto" || dense == "cpu" || dense == "eigen" || dense == "mkl" ||
              dense == "cuda",
          "expected dense_solver auto, cpu, eigen, mkl or cuda");
    if (dense == "cuda")
        r.dense_solver = NLCEDenseSolver::cuda;
    if (dense == "cpu")
        r.dense_solver = NLCEDenseSolver::cpu;
    if (dense == "eigen")
        r.dense_solver = NLCEDenseSolver::eigen;
    if (dense == "mkl")
        r.dense_solver = NLCEDenseSolver::mkl;
    check(!krylov || !r.double_precision, "double arithmetic requires dense ED, not Krylov");
    if (solver == "xdiag")
        r.solver = NLCESolver::xdiag;
    if (solver == "ed")
        r.solver = NLCESolver::ed;
    r.order = override_order >= 0 ? override_order : integer(e.at("order"));
    r.inspect = e.value("plan_only", false);
    r.spatial = s.value("enabled", true);
    auto &limits = r.limits;
    limits.symmetry_geometry_tolerance = s.value("geometry_tolerance", Real(1e-6L));
    check(limits.symmetry_geometry_tolerance > 0 && limits.symmetry_geometry_tolerance < 0.1L,
          "invalid geometry tolerance");
    auto l = input.value("limits", json::object());
    allowed(l, {"threads",
                "max_clusters",
                "max_states",
                "max_local_dimension",
                "max_local_workspace_bytes",
                "max_device_workspace_bytes",
                "nlce_cuda_min_dimension",
                "max_support_workspace_bytes",
                "kernel_cache_bytes",
                "parallel_enumeration",
                "sector_blocks",
                "nlce_graphs",
                "nlce_weight_reuse",
                "nlce_automorphisms",
                "nlce_pair_sectors",
                "nlce_batch_columns",
                "nlce_time_sum",
                "nlce_kubo_sum",
                "nlce_measurement_basis",
                "nlce_sector_streaming",
                "nlce_permutations",
                "nlce_plan_sectors",
                "nlce_max_iterations",
                "thermal_real_arithmetic"});
    auto bound = [&](const char *name, std::size_t fallback) {
        if (!l.contains(name))
            return fallback;
        const auto &x = l.at(name);
        check(x.is_number_integer() && x > 0 && x <= std::numeric_limits<std::size_t>::max(),
              std::string("invalid ") + name);
        return x.get<std::size_t>();
    };
    if (l.contains("kernel_cache_bytes"))
        limits.kernel_cache_bytes =
            l["kernel_cache_bytes"].is_number_integer() && l["kernel_cache_bytes"] == 0
                ? 0
                : bound("kernel_cache_bytes", 0);
    if (l.contains("nlce_measurement_basis")) {
        check(l.at("nlce_measurement_basis").is_boolean(),
              "expected boolean nlce_measurement_basis");
        r.measurement_basis = l.at("nlce_measurement_basis").get<bool>();
    }
    r.batch_columns = bound("nlce_batch_columns", 0);
    const auto time_sum = l.value("nlce_time_sum", json("auto"));
    const auto kubo_sum = l.value("nlce_kubo_sum", json("auto"));
    if (time_sum == "direct")
        r.time_sum = time_summation::direct;
    else if (time_sum == "recurrence")
        r.time_sum = time_summation::recurrence;
    else if (time_sum == "moments")
        r.time_sum = time_summation::moments;
    else
        check(time_sum == "auto", "expected nlce_time_sum auto, direct, recurrence or moments");
    if (kubo_sum == "direct")
        r.kubo_sum = kubo_summation::direct;
    else if (kubo_sum == "regrouped")
        r.kubo_sum = kubo_summation::regrouped;
    else
        check(kubo_sum == "auto", "expected nlce_kubo_sum auto, direct or regrouped");
    limits.max_clusters = cluster_limit_from_json(l);
    if (l.contains("max_states"))
        limits.max_states = bound("max_states", 0);
    limits.max_dense_workspace_bytes =
        bound("max_local_workspace_bytes", limits.max_dense_workspace_bytes);
    r.max_device_workspace_bytes =
        bound("max_device_workspace_bytes", r.max_device_workspace_bytes);
    r.cuda_min_dimension = bound("nlce_cuda_min_dimension", r.cuda_min_dimension);
    limits.max_support_workspace_bytes =
        bound("max_support_workspace_bytes", limits.max_support_workspace_bytes);
    limits.threads = integer(l.value("threads", json(1)));
    limits.parallel_enumeration = l.value("parallel_enumeration", true);
    limits.sector_blocks = l.value("sector_blocks", true);
    limits.thermal_real_arithmetic = l.value("thermal_real_arithmetic", true);
    r.graphs = l.value("nlce_graphs", true);
    r.weight_reuse = l.value("nlce_weight_reuse", true);
    r.automorphisms = l.value("nlce_automorphisms", true);
    r.pair_sectors = l.value("nlce_pair_sectors", true);
    if (l.contains("nlce_sector_streaming"))
        r.sector_streaming = l.at("nlce_sector_streaming").get<bool>();
    r.permutation_symmetry = l.value("nlce_permutations", true);
    r.plan_sectors = l.value("nlce_plan_sectors", false);
    r.ground_state = e.value("ground_state", false);
    if (l.contains("nlce_max_iterations")) {
        check(r.ground_state && r.solver != NLCESolver::ed,
              "nlce_max_iterations requires iterative ground-state selection");
        r.max_iterations = integer(l.at("nlce_max_iterations"));
    }
    const bool negativity = e.contains("state") && e.at("state").at("kind") == "log_negativity";
    if (r.ground_state || (e.contains("state") && !negativity)) {
        check(!e.contains("temperatures") && !e.contains("betas"),
              "ground state or initial state excludes thermal grids");
    } else {
        bool temperatures = e.contains("temperatures");
        check(temperatures != e.contains("betas"), "supply temperatures or betas");
        auto &grid = e.at(temperatures ? "temperatures" : "betas");
        check(grid.is_array(), "expected temperature grid");
        for (auto &v : grid) {
            check(v.is_number() && (temperatures ? v > 0 : v >= 0), "invalid temperature or beta");
            Real x = v.get<Real>();
            auto b = temperatures ? 1 / x : x;
            check(std::isfinite(double(b)), "inverse temperature outside JSON range");
            r.betas.push_back(b);
        }
    }
    auto &j = input.at("model");
    check(!j.contains("classical_schema"), "NLCE requires quantum sites");
    auto model = nlce_model(j, integer(l.value("max_local_dimension", json(4096))));
    r.scheme = scheme(e.value("scheme", json{{"kind", "sites"}}), model.dimension);
    if (action != "fixed" && r.spatial) {
        check(!e.contains("state"),
              action + " symmetry is unavailable for initial states and cuts");
        auto request = std::make_shared<SymmetryRequest>();
        request->mode =
            action == "axial" ? SymmetryRequest::Mode::Axial : SymmetryRequest::Mode::SpinSpace;
        request->antiunitary = s.value("antiunitary", false);
        request->require_reduction = s.value("require_reduction", false);
        auto size = [&](const char *key, std::size_t fallback) {
            if (!s.contains(key))
                return fallback;
            const auto &x = s.at(key);
            check(x.is_number_integer() && x > 0 && x <= std::numeric_limits<std::size_t>::max(),
                  std::string("invalid symmetry ") + key);
            return x.get<std::size_t>();
        };
        request->max_operations = size("max_operations", request->max_operations);
        request->max_bytes = size("max_bytes", request->max_bytes);
        limits.symmetry_tensor_tolerance =
            s.value("tensor_tolerance", limits.symmetry_tensor_tolerance);
        if (s.contains("frames")) {
            const auto &frames = s.at("frames");
            std::size_t i = 0;
            for (const auto &site : model.sites) {
                auto &axes = request->axial_frames.emplace_back();
                for (std::size_t k = 0; k < site.spins.size(); ++k) {
                    check(frames.is_array() && i < frames.size(), "expected one frame per spin");
                    const auto &f = frames.at(i++);
                    check(f.is_array() && f.size() == 3, "expected 3x3 spin frame");
                    auto &t = axes.emplace_back();
                    for (int x = 0; x < 3; ++x) {
                        check(f[x].is_array() && f[x].size() == 3, "expected 3x3 spin frame");
                        for (int y = 0; y < 3; ++y) {
                            check(f[x][y].is_number(), "expected numeric spin frame");
                            t(x, y) = f[x][y].get<Real>();
                        }
                    }
                }
            }
            check(i == frames.size(), "expected one frame per spin");
        }
        limits.symmetry = std::move(request);
    }
    for (auto &b : j.value("bonds", json::array()))
        r.declared.push_back({Site{{}, integer(b.at("a"))},
                              Site{offset(b.at("delta"), model.dimension), integer(b.at("b"))}});
    auto parse = [&](const json &q) {
        if (q.value("kind", "") == "bond")
            return nlce_bond_probe(q, j);
        return nlce_probe(q, model, j.value("mu_b", Real(1)));
    };
    check(!input.contains("observable") || !input.contains("observables"),
          "choose observable or observables");
    if (input.contains("observable"))
        r.means.push_back(parse(input.at("observable")));
    if (input.contains("observables")) {
        auto &qs = input.at("observables");
        check(qs.is_array() && !qs.empty(), "expected nonempty observables");
        for (auto &q : qs)
            r.means.push_back(parse(q));
    }
    if (e.contains("charge_sweep")) {
        const auto &sweep = e.at("charge_sweep");
        allowed(sweep, {"source", "shifts"});
        check(sweep.contains("source") && sweep.at("source").is_string() &&
              sweep.contains("shifts") && sweep.at("shifts").is_array(),
              "expected charge sweep source and array of shifts");
        const auto name = sweep.at("source").get<std::string>();
        std::size_t i = 0;
        while (i < r.means.size() && r.means[i].name != name)
            ++i;
        check(i < r.means.size(), "unknown charge sweep source: " + name);
        r.charge_sweep = ChargeSweep{i, {}};
        for (const auto &x : sweep.at("shifts")) {
            check(x.is_number() && std::isfinite(x.get<double>()), "invalid charge shift");
            r.charge_sweep->shifts.push_back(x.get<Real>());
        }
    }
    r.susceptibilities = thermal_pairs(input);
    if (input.contains("time_correlations")) {
        const auto &q = input.at("time_correlations");
        allowed(q, {"probes", "times", "pairs"});
        check(q.at("probes").is_array() && q.at("times").is_array() && q.at("pairs").is_array() &&
                  !q.at("pairs").empty(),
              "expected arrays of time probes, times and ordered pairs");
        std::map<std::string, std::size_t> index;
        for (const auto &probe : q.at("probes")) {
            check(probe.contains("name") && probe.at("name").is_string() &&
                      probe.at("name").get<std::string>().find_first_not_of(" \t\r\n") !=
                          std::string::npos,
                  "expected a named time probe");
            auto p = parse(probe);
            check(index.emplace(p.name, r.time_probes.size()).second, "duplicate time probe");
            r.time_probes.push_back(std::move(p));
        }
        for (const auto &t : q.at("times")) {
            check(t.is_number(), "invalid correlation time");
            r.times.push_back(t.get<Real>());
        }
        for (const auto &pair : q.at("pairs")) {
            check(pair.is_array() && pair.size() == 2 && pair[0].is_string() && pair[1].is_string(),
                  "expected ordered pairs of time probe names");
            auto a = index.find(pair[0].get<std::string>()),
                 b = index.find(pair[1].get<std::string>());
            check(a != index.end() && b != index.end(), "unknown time correlation probe");
            r.time_pairs.emplace_back(a->second, b->second);
        }
    }
    json components = json::array();
    if (input.contains("static_structure")) {
        auto &section = input.at("static_structure");
        allowed(section, {"probes", "momenta", "pairs"});
        check(section.at("probes").is_array() && !section.at("probes").empty(),
              "missing structure probes");
        for (auto &q : section.at("probes")) {
            auto p = parse(q);
            for (auto &c : p.components)
                components.push_back({{"name", p.name},
                                      {"id", c.id},
                                      {"position", {c.position[0], c.position[1], c.position[2]}}});
            r.correlations.push_back(std::move(p));
        }
        for (auto *name : {"momenta", "pairs"})
            if (section.contains(name))
                check(section.at(name).is_array(), std::string("invalid ") + name);
        for (auto &v : section.value("momenta", json::array()))
            check(vec(v).allFinite(), "invalid wavevector");
        for (auto &v : section.value("pairs", json::array())) {
            allowed(v, {"a", "b", "delta"});
            for (auto *k : {"a", "b"}) {
                int index = integer(v.at(k));
                check(index >= 0 && index < int(components.size()), "invalid component index");
            }
            offset(v.at("delta"), model.dimension);
        }
    }
    if (l.contains("nlce_max_iterations"))
        check(has_xdiag() && !nlce_detail::response_count(r),
              "nlce_max_iterations requires XDiag support and no static susceptibility");
    std::optional<nlce_detail::State> state;
    if (e.contains("state")) {
        const auto &q = e.at("state");
        state.emplace();
        state->krylov = krylov;
        if (q.at("kind") == "entanglement" || negativity)
            parse_cuts(q, r, model, *state);
        else
            parse_initial(q, r, model, *state);
        // A Hamiltonian isomorphism need not preserve cuts or initial kets.
        r.spatial = r.weight_reuse = false;
    }
    auto result = nlce_detail::run(model, r, state ? &*state : nullptr, std::move(progress));
    json out = {{"version", version},
                {"input", input},
                {"backend", r.inspect ? "nlce_plan" : "nlce"},
                {"arithmetic", arithmetic},
                {"solver", r.ground_state ? "ground_ed" : "full_ed"},
                {"ground_state", r.ground_state},
                {"precision_bits", r.double_precision ? std::numeric_limits<double>::digits
                                                      : std::numeric_limits<Real>::digits},
                {"plan", encode(r, result)},
                {"betas", r.betas},
                {"components", components},
                {"timings",
                 {{"planning", result.planning_seconds},
                  {"ed", result.solve_seconds},
                  {"subtraction", result.subtraction_seconds}}}};
    if (r.charge_sweep)
        out["plan"]["charge_sweep"] = {{"source", r.means[r.charge_sweep->source].name},
                                         {"shifts", r.charge_sweep->shifts.size()},
                                         {"betas_per_shift", r.betas.size()},
                                         {"method", "conserved_labels"}};
    out["plan"]["dense_solver_request"] = dense;
    if (!r.time_pairs.empty())
        out["plan"]["time_sum_request"] = time_sum;
    if (!state && !r.ground_state && nlce_detail::response_count(r) && !r.charge_sweep)
        out["plan"]["kubo_sum_request"] = kubo_sum;
    out["plan"]["cuda_built"] = has_nlce_cuda();
    out["plan"]["cuda_min_dimension"] = nlce_detail::cuda_threshold(r, false);
    out["plan"]["cuda_vector_min_dimension"] = nlce_detail::cuda_threshold(r, true);
    out["plan"]["max_device_workspace_bytes"] = r.max_device_workspace_bytes;
    out["plan"]["mkl_available"] = has_nlce_mkl();
    out["plan"]["mkl_auto_dimension"] = nlce_detail::mkl_auto_dimension;
    if (r.double_precision)
        out["accumulation_precision_bits"] = std::numeric_limits<Real>::digits;
    if (r.ground_state) {
        out["plan"]["solver_request"] = solver;
        out["plan"]["xdiag_available"] = has_xdiag();
        if (r.inspect && std::any_of(result.orders.begin(), result.orders.end(),
                                     [](auto &row) { return row.iterative_candidates != 0; }))
            out["solver"] = solver == "auto" ? "ground_auto" : "ground_xdiag";
        if (std::any_of(result.orders.begin(), result.orders.end(),
                        [](auto &row) { return row.iterative_solves != 0; })) {
            out["solver"] = "ground_xdiag";
            out["iteration_precision_bits"] = std::numeric_limits<double>::digits;
        }
    }
    out["input"]["expansion"]["order"] = r.order;
    if (result.physical_spins)
        out["sites_per_cell"] = *result.physical_spins;
    if (state) {
        out["nlce_state_schema"] = 1;
        if (state->thermal_cut())
            for (auto &entry : out["plan"]["orders"]) {
                const auto &stats = state->cut_orders[entry.at("order").get<int>()];
                entry["largest_transpose_block"] = stats.transpose_block;
                entry["max_density_entries"] = stats.density_entries;
                entry["distinct_cuts"] = stats.distinct_cuts;
            }
        if (state->thermal_cut() && !r.inspect)
            out["negativity_diagnostics"] = {
                {"max_trace_error", state->stats.max_trace_error},
                {"max_small_negative_mass", state->stats.max_small_negative_mass}};
        if (state->krylov) {
            out["solver"] = "krylov";
            out["plan"]["krylov_dimension"] = state->vectors;
            out["plan"]["tolerance"] = state->tolerance;
            out["plan"]["max_steps"] = state->max_steps;
            if (!r.inspect)
                out["krylov"] = {{"max_steps_used", state->stats.max_steps},
                                 {"max_vectors_used", state->stats.max_vectors}};
        }
        if (state->kind == nlce_detail::State::Kind::ensemble && !r.inspect)
            out["dephasing"] = {{"max_energy_tolerance", state->stats.max_tolerance},
                                {"max_multiplet_width", state->stats.max_spread}};
        if (!r.inspect)
            out["backend"] = "nlce_" + e.at("state").at("kind").get<std::string>();
    }
    if (r.inspect)
        return out;
    out["computed_order"] = r.order;
    out["increments"] = json::array();
    for (auto &row : result.orders) {
        json entries = json::array();
        for (auto &[channel, values] : row.increments) {
            const char *names[] = {"log_partition", "energy",       "entropy",
                                   "heat_capacity", "mean",         "susceptibility",
                                   "covariance",    "entanglement", "time_correlation",
                                   "log_negativity"};
            json item = {{"quantity", names[static_cast<int>(channel.quantity)]},
                         {"a", channel.a},
                         {"b", channel.b},
                         {"delta", channel.delta},
                         {"values", json::array()}};
            for (auto z : values) {
                check(std::isfinite(double(z.real())) && std::isfinite(double(z.imag())),
                      "nonrepresentable output");
                item["values"].push_back({z.real(), z.imag()});
            }
            entries.push_back(std::move(item));
        }
        out["increments"].push_back(std::move(entries));
    }
    return out;
}
} // namespace glc
