#pragma once
#include "ground_moments_json.hpp"
#include "renyi.hpp"

namespace glc::experimental {
inline RenyiRequest parse_cut_request(const json &input, const json &section, bool local = false) {
    const auto &planes = section.at("planes"), &indices = section.at("indices");
    int dimension = input.at("model").value("dimension", 1);
    if (dimension < 1 || dimension > 3 || !planes.is_array() || planes.empty() ||
        planes.size() > std::size_t(dimension) || !indices.is_array() || indices.empty())
        throw std::invalid_argument("provide independent planes and integer Renyi indices");
    if (!local && input.value("limits", json::object()).value("compact_states", false))
        throw std::invalid_argument("Renyi entropy needs the full cluster basis");
    RenyiRequest req;
    for (const auto &v : planes) {
        if (!v.is_object() || v.size() != 2 || !v.contains("offset") ||
            !v.at("offset").is_number() || !v.contains("normal") || !v.at("normal").is_array() ||
            v.at("normal").size() != std::size_t(dimension))
            throw std::invalid_argument("expected a normal of lattice dimension and a real offset");
        auto &plane = req.planes.emplace_back();
        plane.offset = v.at("offset").get<Real>();
        for (int i = 0; i < dimension; ++i) {
            auto &x = v.at("normal")[i];
            if (!x.is_number_integer() || x < std::numeric_limits<int>::min() ||
                x > std::numeric_limits<int>::max())
                throw std::invalid_argument("expected an integer normal");
            plane.normal[i] = x.get<int>();
        }
    }
    std::set<int> seen;
    for (const auto &v : indices) {
        if (!v.is_number_integer() || v < 2 || v > std::numeric_limits<int>::max() ||
            !seen.insert(v.get<int>()).second)
            throw std::invalid_argument("expected distinct integer Renyi indices >= 2");
        req.indices.push_back(v.get<int>());
    }
    return req;
}

inline RenyiRequest parse_renyi(const json &input) {
    check_ground_options(input, true);
    return parse_cut_request(input, input.at("renyi_entropy"),
                             input.at("expansion").at("kind") == "local_product");
}

inline json renyi_output(json out, const RenyiRequest &req, const RenyiResult &r) {
    out["experimental"] = "renyi_v1";
    out["cluster_count"] = r.clusters;
    out["cut_clusters"] = r.solves;
    out["cut_masks"] = r.masks;
    out["finite_solves"] = r.finite_solves;
    out["cut_contractions"] = r.contractions;
    out["largest_density_block"] = r.largest_block;
    out["bridge_rule"] = r.bridge_rule;
    out["rejected_extensions"] = r.rejected_extensions;
    out["pruned_bridges"] = r.pruned_bridges;
    out["worker_threads"] = r.workers;
    out["largest_cluster_states"] = r.states;
    out["peak_batch_dense_workspace_estimate"] = r.workspace;
    out["forbidden_weight_residual"] = r.residual;
    auto &s = out["renyi_entropy"];
    s["codimension"] = req.planes.size();
    s["normalization"] = "per primitive cell parallel to the intersection";
    s["convention"] =
        "natural logarithm, whole sites, average over orthants, positive half-space N.r >= offset";
    for (std::size_t i = 0; i < req.indices.size(); ++i) {
        for (auto x : r.values[i].c)
            if (!std::isfinite(double(x)))
                throw std::overflow_error("Renyi entropy outside JSON range");
        s["coefficients"][std::to_string(req.indices[i])] = r.values[i].c;
    }
    return out;
}
} // namespace glc::experimental
