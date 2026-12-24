#pragma once
#include "glc/expansions.hpp"
#include "json_values.hpp"

namespace glc {
inline ThermalPairs thermal_pairs(const json &input, const char *field = "susceptibilities") {
    if (!input.contains(field))
        return {};
    const auto &pairs = input.at(field);
    const auto &e = input.at("expansion");
    const bool nlce = e.at("kind") == "nlce";
    const auto arithmetic = e.value("arithmetic", "floating");
    if (!pairs.is_array() || !input.contains("observables") ||
        (e.at("kind") != "high_temperature" && !nlce) || e.value("field_order", 2) != 2 ||
        (arithmetic != "floating" && !(nlce && arithmetic == "double")))
        throw std::invalid_argument("susceptibilities needs named floating thermal observables "
                                    "and field_order=2");
    std::map<std::string,std::size_t> index;
    for (auto &q : input.at("observables"))
        if (!index.emplace(q.at("name").get<std::string>(), index.size()).second)
            throw std::invalid_argument("duplicate thermal source");
    ThermalPairs result(std::in_place);
    std::set<std::pair<std::size_t,std::size_t>> seen;
    for (auto &pair : pairs) {
        if (!pair.is_array() || pair.size()!=2 || !pair[0].is_string() || !pair[1].is_string())
            throw std::invalid_argument("susceptibilities expects pairs of names");
        auto a = index.find(pair[0].get<std::string>()), b = index.find(pair[1].get<std::string>());
        if (a==index.end() || b==index.end())
            throw std::invalid_argument("unknown susceptibility source");
        auto key = std::minmax(a->second,b->second);
        if (!seen.insert(key).second)
            throw std::invalid_argument("duplicate susceptibility pair");
        result->push_back(key);
    }
    return result;
}

inline std::string susceptibility_key(std::size_t i, std::size_t j) {
    return "susceptibility_" + std::to_string(i) + "_" + std::to_string(j);
}

inline void check_thermal_request(const json &input) {
    const auto &e = input.at("expansion");
    const auto selected = thermal_pairs(input);
    if (input.contains("spatial_susceptibilities")) {
        const auto spatial = thermal_pairs(input, "spatial_susceptibilities");
        if (e.at("kind") != "high_temperature" || e.value("algorithm", "clusters") != "clusters" ||
            !selected || spatial->empty() || e.value("excitations", false))
            throw std::invalid_argument(
                "spatial_susceptibilities requires selected high_temperature cluster responses");
        for (auto &pair : *spatial)
            if (std::find(selected->begin(), selected->end(), pair) != selected->end())
                throw std::invalid_argument(
                    "a spatial susceptibility already includes its uniform response");
    }
    if (e.contains("spatial_susceptibilities") || e.contains("susceptibilities"))
        throw std::invalid_argument("place susceptibilities at the top level");
    if (input.contains("quantum_fisher_information") &&
        (e.at("kind") != "high_temperature" || e.value("arithmetic", "floating") != "floating" ||
         e.value("algorithm", "clusters") != "clusters" || e.value("excitations", false)))
        throw std::invalid_argument("quantum Fisher information requires thermal clusters");
    if (input.contains("thermal_frequency_moments") &&
        (e.at("kind") != "high_temperature" || e.value("arithmetic","floating") != "floating" ||
         e.value("algorithm","clusters") != "clusters" || e.value("excitations",false)))
        throw std::invalid_argument("thermal frequency moments require floating thermal clusters");
    if (input.contains("field_order") ||
        (input.contains("limits") && input.at("limits").contains("field_order")))
        throw std::invalid_argument("place field_order in expansion");
    if (e.contains("field_order")) {
        const auto &k = e.at("field_order");
        if (e.at("kind") != "high_temperature" || !k.is_number_integer() || k < 2 || k > 32)
            throw std::invalid_argument("field_order requires high_temperature and an integer in [2,32]");
        if (!input.contains("observable") &&
            (!input.contains("observables") || (k > 2 && input.at("observables").size() != 1)))
            throw std::invalid_argument("field_order requires a source, exactly one above degree two");
    }
    if (e.at("kind") == "high_temperature") {
        if (input.contains("static_response"))
            throw std::invalid_argument("static_response requires zero temperature, use thermal observables");
        if (input.contains("static_structure") &&
            (e.value("arithmetic", "floating") != "floating" ||
             e.value("algorithm", "clusters") != "clusters" || e.value("excitations", false) ||
             e.contains("excitation_levels") || input.contains("dynamics")))
            throw std::invalid_argument("thermal static_structure requires floating thermal clusters without excitations");
    }
    if (e.contains("observables"))
        throw std::invalid_argument("place observables at the top level");
    if (!input.contains("observables"))
        return;
    if (input.contains("observable"))
        throw std::invalid_argument("choose observable or observables, not both");
    if (e.at("kind") != "high_temperature" || e.value("arithmetic", "floating") != "floating" ||
        e.value("algorithm", "clusters") != "clusters")
        throw std::invalid_argument("observables requires floating high_temperature clusters");
    if (e.value("excitations", false) || e.contains("excitation_levels") ||
        input.contains("dynamics"))
        throw std::invalid_argument("thermal observables cannot request excitation sectors");
    const auto &a = input.at("observables");
    if (!a.is_array() || a.empty())
        throw std::invalid_argument("observables must be a nonempty array");
    for (const auto &q : a)
        if (!q.is_object() || !q.contains("name") || !q.at("name").is_string() ||
            q.at("name").get<std::string>().empty())
            throw std::invalid_argument("each thermal observable needs a nonempty name");
}

template <class Add> void field_output(json &out, const ThermalResult &r, Add add) {
    if (r.field_derivatives.empty())
        return;
    out["field_order"] = r.field_derivatives.size();
    out["field_derivative_convention"] = "d^k log Z(H-sQ)/ds^k at s=0, including k!";
    for (std::size_t j = 0; j < r.field_derivatives.size(); ++j)
        add("field_derivative_" + std::to_string(j + 1), r.field_derivatives[j]);
}

// Use stable index keys so names cannot collide with normalization suffixes.
template <class Add> void thermal_output(json &out, const ThermalResult &r, Add add) {
    field_output(out, r, add);
    auto &data = out["thermal_response"];
    data["names"] = r.names;
    data["finite_traces"] = r.finite_traces;
    data["largest_cluster_states"] = r.largest_cluster_states;
    data["known_order"] = r.expectations.front().order();
    out["source_convention"] = "H(s)=H-sum_i s_i Q_i; chi_ij=d<Q_i>/ds_j at s=0";
    const auto n = r.names.size();
    if (r.susceptibilities.empty()) {
        auto &keys = data["selected_susceptibilities"] = json::array();
        for (std::size_t i = 0; i < n; ++i) {
            auto name = "observable_" + std::to_string(i);
            add(name, r.expectations[i]);
            data["expectation_keys"].push_back(name);
        }
        for (const auto &[pair, series] : r.selected_susceptibilities) {
            auto [i,j] = pair;
            auto name = susceptibility_key(i,j);
            add(name,series);
            keys.push_back({i,j,name});
        }
        return;
    }
    std::vector<std::vector<std::string>> keys(n, std::vector<std::string>(n));
    for (std::size_t i = 0; i < n; ++i) {
        std::string name = "observable_" + std::to_string(i);
        add(name, r.expectations[i]);
        data["expectation_keys"].push_back(name);
        for (std::size_t j = i; j < n; ++j) {
            auto k = susceptibility_key(i,j);
            keys[i][j] = keys[j][i] = k;
            add(k, r.susceptibilities[i][j]);
        }
    }
    data["susceptibility_keys"] = keys;
}
} // namespace glc
