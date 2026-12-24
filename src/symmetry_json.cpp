#include "symmetry_json.hpp"
#include "symmetry_internal.hpp"
namespace glc {
namespace {
void keys(const json &x, std::initializer_list<std::string> names) {
    if (!x.is_object())
        throw std::invalid_argument("symmetry settings must be an object");
    for (auto &[k, _] : x.items())
        if (std::find(names.begin(), names.end(), k) == names.end())
            throw std::invalid_argument("unknown symmetry option: " + k);
}
int integer(const json &x) {
    if (!x.is_number_integer() || x > 10000000 || x < -10000000)
        throw std::invalid_argument("symmetry expects an integer index");
    return x.get<int>();
}
Cell cell(const json &x) {
    if (!x.is_array() || x.size() != 3)
        throw std::invalid_argument("symmetry cell needs three integers");
    return {integer(x[0]), integer(x[1]), integer(x[2])};
}
SymmetryGenerator generator(const json &x, std::size_t budget) {
    keys(x, {"name", "rotation", "translation", "spin", "local", "basis_map", "basis_shift",
             "constituent_map", "antiunitary"});
    SymmetryGenerator g;
    g.name = x.value("name", "unnamed");
    g.antiunitary = x.value("antiunitary", false);
    if (!x.at("rotation").is_array() || x.at("rotation").size() != 3)
        throw std::invalid_argument("rotation requires 3 rows");
    for (int i = 0; i < 3; ++i)
        g.rotation[i] = cell(x.at("rotation")[i]);
    if (x.contains("translation"))
        g.translation = vec(x.at("translation"));
    for (auto name : {"basis_map", "basis_shift", "constituent_map"})
        if (x.contains(name) && (!x[name].is_array() || x[name].empty()))
            throw std::invalid_argument(std::string(name) + " requires one entry per vertex");
    if (x.contains("basis_shift"))
        for (auto &d : x.at("basis_shift"))
            g.basis_shift.push_back(cell(d));
    if (x.contains("basis_map"))
        for (auto &i : x.at("basis_map"))
            g.basis_map.push_back(integer(i));
    if (x.contains("constituent_map"))
        for (auto &row : x.at("constituent_map")) {
            if (!row.is_array())
                throw std::invalid_argument("constituent_map requires arrays");
            auto &p = g.constituent_map.emplace_back();
            for (auto &i : row)
                p.push_back(integer(i));
        }
    if (x.contains("spin") && x.contains("local"))
        throw std::invalid_argument("choose global spin or local actions");
    if (x.contains("spin"))
        g.spin = tensor(x.at("spin"));
    if (x.contains("local")) {
        if (!x["local"].is_array() || x["local"].empty())
            throw std::invalid_argument("local needs one entry per site");
        for (auto &a : x["local"]) {
            keys(a, {"spin", "spins", "U"});
            auto &s = g.local.emplace_back();
            if (a.size() != 1)
                throw std::invalid_argument("one local representation per site");
            if (a.contains("spin"))
                s.spins.push_back(tensor(a["spin"]));
            else if (a.contains("spins")) {
                if (!a["spins"].is_array() || a["spins"].empty())
                    throw std::invalid_argument("missing local spin maps");
                for (auto &r : a["spins"])
                    s.spins.push_back(tensor(r));
            } else {
                auto &v = a.at("U");
                if (v.empty() || !v.is_array() || v.size() > budget / sizeof(Complex) / v.size())
                    throw std::invalid_argument("invalid symmetry matrix or max_bytes");
                s.U = matrix(v, int(v.size()));
            }
        }
    }
    return g;
}
} // namespace
bool extended_symmetry(const json &input) {
    auto s = input.value("symmetry", json::object());
    return input.contains("dynamics") || input.contains("static_structure") ||
           s.contains("action") || s.contains("probes") || s.contains("antiunitary") ||
           s.contains("generators") || s.contains("require_reduction") ||
           s.contains("max_operations") || s.contains("max_bytes");
}
void check_symmetry_keys(const json &s) {
    keys(s, {"action", "enabled", "antiunitary", "probes", "generators", "require_reduction",
             "geometry_tolerance", "tensor_tolerance", "max_operations", "max_bytes"});
}
void parse_symmetry(const json &input, Limits &l, json &reports, bool inspect) {
    const auto s = input.value("symmetry", json::object());
    check_symmetry_keys(s);
    l.use_symmetry = inspect || s.value("enabled", false);
    l.symmetry_geometry_tolerance = s.value("geometry_tolerance", 1e-6L);
    l.symmetry_tensor_tolerance = s.value("tensor_tolerance", 1e-12L);
    if (!l.use_symmetry)
        return;
    auto r = std::make_shared<SymmetryRequest>();
    r->inspect_only = inspect;
    std::string name = s.value("action", "fixed");
    using Mode = SymmetryRequest::Mode;
    if (name == "axial")
        r->mode = Mode::Axial;
    else if (name == "spin_space")
        r->mode = Mode::SpinSpace;
    else if (name == "explicit")
        r->mode = Mode::Explicit;
    else if (name == "signed_permutations")
        r->mode = Mode::SignedPermutations;
    else if (name != "fixed")
        throw std::invalid_argument("unknown symmetry action");
    auto probes = s.value("probes", "covariant");
    if (probes != "invariant" && probes != "covariant")
        throw std::invalid_argument("unknown probe symmetry");
    r->covariant = probes == "covariant";
    r->require_reduction = s.value("require_reduction", false);
    r->antiunitary = s.value("antiunitary", false);
    if (r->antiunitary && r->mode == Mode::Fixed)
        throw std::invalid_argument("antiunitary requires a spin action");
    auto limit = [&](const char *k, std::size_t &n) {
        if (s.contains(k)) {
            if (!s[k].is_number_integer() || s[k] <= 0)
                throw std::invalid_argument("expected a positive symmetry limit");
            n = s[k].get<std::size_t>();
        }
    };
    limit("max_operations", r->max_operations);
    limit("max_bytes", r->max_bytes);
    if (s.contains("generators")) {
        if (r->mode != Mode::Explicit || !s["generators"].is_array())
            throw std::invalid_argument("generators require explicit action");
        for (auto &g : s["generators"])
            r->generators.push_back(generator(g, r->max_bytes));
    }
    r->report = [&reports, inspect, name](const std::string &pass, const SymmetryInfo &info) {
        auto &out = reports[pass];
        out = {{"spin_action", name},
               {"backend", name == "explicit" ? "explicit" : "spglib"},
               {"candidate_operations", info.candidates},
               {"verified_operations", info.operations.size()},
               {"distinct_lattice_maps", info.lattice_maps},
               {"hamiltonian_actions", info.hamiltonian_actions},
               {"internal_actions", info.internal_actions},
               {"rejected", info.rejected},
               {"details", info.details},
               {"verification_seconds", info.seconds},
               {"matrix_bytes", info.bytes},
               {"added_probe_components", info.added_components},
               {"clusters_reused", 0}};
        if (info.reference_rank >= 0) {
            int rank = info.vector_rank + info.axis_count;
            out["spin_space"] = {
                {"spatial_candidates", info.spatial_candidates},
                {"reference_rank", info.reference_rank},
                {"vector_rank", info.vector_rank},
                {"additional_axes", info.axis_count},
                {"free_circles", info.free_circles},
                {"onsite_circles", info.onsite_circles},
                {"onsite_axis", info.onsite_axis},
                {"fixed_circles", info.fixed_circles},
                {"residual_freedom", rank == 0   ? "O(3)"
                                     : rank == 1 ? (info.free_circles ? "O(2)" : "discrete")
                                     : rank == 2 ? "O(1)"
                                                 : "trivial"}};
        }
        if (inspect)
            for (auto &op : info.operations) {
                auto &u = *op.action;
                json d = {
                    {"rotation", op.rotation},
                    {"translation", {op.translation[0], op.translation[1], op.translation[2]}},
                    {"basis_map", op.basis_map},
                    {"basis_shift", op.basis_shift},
                    {"antiunitary", u.anti},
                    {"constituent_map", u.constituents},
                    {"term_map", op.term_map},
                    {"term_shift", op.term_shift}};
                if (u.inferred_spin) {
                    const auto &r = *u.inferred_spin;
                    for (int i = 0; i < 3; ++i)
                        d["spin"].push_back({r(i, 0), r(i, 1), r(i, 2)});
                }
                if (!u.sector.empty())
                    d["sector"] = encode_matrices(u.sector);
                out["operations"].push_back(std::move(d));
            }
    };
    r->reuse = [&reports](const std::string &pass, std::size_t n) {
        reports[pass]["clusters_reused"] = n;
    };
    l.symmetry = r;
}
json inspection(const json &reports) {
    if (reports.empty())
        throw std::logic_error("missing symmetry plan");
    json out = reports.begin().value();
    for (auto *key : {"rooted", "pair", "local", "ground", "sites", "thermal"})
        if (reports.contains(key)) {
            out = reports[key];
            break;
        }
    out["passes"] = reports;
    return out;
}
void symmetry_output(json &out, const json &reports, const Limits &l) {
    if (!symmetry_detail::enabled(l) || reports.empty())
        return;
    auto &s = out["symmetry"];
    s["enabled"] = true;
    s["passes"] = reports;
    for (auto *key : {"rooted", "pair", "local", "ground", "sites", "thermal"})
        if (reports.contains(key)) {
            auto &r = reports[key];
            if (r.contains("spin_space"))
                s["spin_space"] = r.at("spin_space");
            for (auto k : {"spin_action", "candidate_operations", "verified_operations",
                           "clusters_reused", "added_probe_components"})
                s[k] = r.at(k);
            break;
        }
    s["scope"] = "verified per solver pass, full translated output";
    if (out.contains("dynamics")) {
        for (auto *key : {"rooted", "pair", "local", "ground"})
            if (reports.contains(key)) {
                out["dynamics"]["symmetry_reduction"] = reports.at(key).at("clusters_reused") != 0;
                break;
            }
    }
    for (auto key : {"two_particle", "isolated_pair"})
        if (out.contains(key))
            out[key]["symmetry"] = "verified, full translated output";
}
} // namespace glc
