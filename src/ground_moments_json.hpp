#pragma once
#include "ground_moments.hpp"
#include "json_values.hpp"
#include <set>

namespace glc::experimental {
inline void check_ground_options(const json &input, bool entropy) {
    auto &e = input.at("expansion");
    const auto name = entropy ? "renyi_entropy" : "ground_frequency_moments";
    const auto &section = input.at(name);
    auto keys = [](const json &j, std::initializer_list<std::string_view> allowed) {
        if (!j.is_object())
            throw std::invalid_argument("expected a ground measurement request object");
        for (auto &[key, value] : j.items())
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                throw std::invalid_argument("unsupported experimental measurement option: " + key);
    };
    keys(input,
         {"experimental", name, "model", "expansion", "limits", "symmetry"});
    if (entropy)
        keys(section, {"planes", "indices"});
    else
        keys(section, {"probes", "powers"});
    keys(e, {"kind", "order", "arithmetic", "algorithm", "reference_axes", "reference_fields",
             "auxiliary_field", "internal_symmetry"});
    auto limits = input.value("limits", json::object());
    keys(limits, {"threads", "worker_batch_size", "max_states", "max_clusters",
                  "max_support_workspace_bytes", "max_local_workspace_bytes", "max_local_dimension",
                  "kernel_cache_bytes", "compact_states", "selection_rules",
                  "reference_certificate", "parallel_enumeration"});
    for (auto &[key, value] : limits.items()) {
        if (key == "compact_states" || key == "selection_rules" || key == "reference_certificate" ||
            key == "parallel_enumeration") {
            if (!value.is_boolean())
                throw std::invalid_argument("expected Boolean " + key);
        } else if (!value.is_number_integer() || value < 0 ||
                   (value == 0 && key != "kernel_cache_bytes" && key != "worker_batch_size") ||
                   ((key == "threads" || key == "worker_batch_size" || key == "max_states" ||
                     key == "max_local_dimension") &&
                    value > std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid ground measurement limit " + key);
    }
    auto kind = e.at("kind").get<std::string>();
    auto algorithm = e.value("algorithm", "clusters");
    auto &order = e.at("order");
    if (input.value("experimental", "") != (entropy ? "renyi_v1" : "ground_moments_v1") ||
        (kind != "high_field" && kind != "ising" && kind != "local_product") ||
        (kind != "ising" && e.contains("reference_axes")) ||
        e.value("arithmetic", "floating") != "floating" ||
        (algorithm != "sites" && algorithm != "clusters") ||
        input.value("symmetry", json::object()).value("enabled", false) ||
        !order.is_number_integer() || order < 0 || order > 22)
        throw std::invalid_argument("experimental ground measurements require floating zero "
                                    "temperature, translations and an allowed order");
}

inline void check_moment_request(const json &input) {
    check_ground_options(input, false);
    const auto &section = input.at("ground_frequency_moments");
    auto &probes = section.at("probes"), &powers = section.at("powers");
    if (!probes.is_array() || probes.empty() || !powers.is_array() || powers.empty())
        throw std::invalid_argument("provide named probes and frequency powers");
    std::set<std::string> names;
    for (auto &op : probes)
        if (!op.is_object() || !op.contains("name") || !op.at("name").is_string() ||
            op.at("name") == "" || !names.insert(op.at("name").get<std::string>()).second)
            throw std::invalid_argument("ground moments need unique named probes");
    std::set<int> wanted;
    for (auto &p : powers)
        if (!p.is_number_integer() || p < 0 || p >= std::numeric_limits<int>::max() ||
            !wanted.insert(p.get<int>()).second)
            throw std::invalid_argument("expected distinct nonnegative integer frequency powers");
}

inline json moment_output(json out, GroundMoments result) {
    out["experimental"] = "ground_moments_v1";
    out["cluster_count"] = result.solves;
    out["compact_solves"] = result.compact;
    out["largest_cluster_states"] = result.states;
    out["peak_batch_dense_workspace_estimate"] = result.workspace;
    out["worker_threads"] = result.workers;
    out["forbidden_weight_residual"] = result.residual;
    auto &s = out["ground_frequency_moments"];
    s = {{"channels", result.channels},
         {"components", json::array()},
         {"means", json::array()},
         {"moments", json::object()},
         {"convention", "T=0 connected <A(0)^dagger ad_H^p B(R)>, H=H0+lambda V, raw powers"}};
    for (auto &v : result.components)
        s["components"].push_back({{"channel", v.channel},
                                   {"id", v.id},
                                   {"position", {v.position[0], v.position[1], v.position[2]}}});
    auto encode = [](const MomentRow &row) {
        json values = json::array(), tails = json::array();
        bool extra = false;
        for (auto z : row) {
            if (!std::isfinite(double(z.real())) || !std::isfinite(double(z.imag())))
                throw std::overflow_error("ground moment outside JSON number range");
            values.push_back(complex_number(z));
            // Keep low parts separate until spatial sums are complete.
            Complex tail = z - Complex(double(z.real()), double(z.imag()));
            extra |= tail != Complex{};
            tails.push_back(complex_number(tail));
        }
        json data = {{"coefficients", std::move(values)}};
        if (extra)
            data["residuals"] = std::move(tails);
        return data;
    };
    for (auto &mean : result.means)
        s["means"].push_back(encode(mean));
    for (auto &[power, table] : result.moments) {
        auto &rows = s["moments"][std::to_string(power)];
        rows = json::array();
        for (auto &[key, row] : table) {
            if (std::all_of(row.begin(), row.end(), [](Complex z) { return z == Complex{}; }))
                continue;
            auto item = encode(row);
            item["a"] = key.a;
            item["b"] = key.b;
            item["delta"] = key.displacement;
            rows.push_back(std::move(item));
        }
    }
    return out;
}
} // namespace glc::experimental
