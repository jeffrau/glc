#pragma once
#include "glc/pade.hpp"
#include <nlohmann/json.hpp>

namespace glc::pade_cli {
using json = nlohmann::json;

inline json encode_pade(const Pade &p) {
    json poles = json::array(), zeros = json::array();
    for (auto z : p.poles)
        poles.push_back({z.real(), z.imag()});
    for (auto z : p.zeros)
        zeros.push_back({z.real(), z.imag()});
    return {{"numerator", p.numerator},
            {"denominator", p.denominator},
            {"poles", poles},
            {"zeros", zeros},
            {"reciprocal_condition", p.reciprocal_condition},
            {"near_pole_zero_cancellations", p.near_cancellations},
            {"dlog", p.is_dlog},
            {"origin_power", p.origin_power}};
}

inline json encode(std::optional<PoleValue> z) {
    if (!z)
        return nullptr;
    return {z->real(), z->imag()};
}
inline json encode(std::optional<double> x) {
    return x ? json(*x) : json(nullptr);
}

inline json poles(const std::vector<PadePole> &values) {
    json result = json::array();
    for (const auto &p : values)
        result.push_back({{"m", p.m},
                          {"n", p.n},
                          {"order", p.order},
                          {"position", encode(p.position)},
                          {"residue", encode(p.residue)},
                          {"nearest_zero", encode(p.nearest_zero)},
                          {"zero_distance", encode(p.zero_distance)},
                          {"relative_separation", encode(p.relative_separation)},
                          {"nearest_pole_distance", encode(p.nearest_pole_distance)},
                          {"condition", encode(p.condition)},
                          {"scaled_residue", encode(p.scaled_residue)},
                          {"defective", p.defective},
                          {"flags", p.flags},
                          {"reasons", p.reasons}});
    return result;
}

template <class T> json statistics(const T &b) {
    json orders = json::array();
    for (const auto &o : b.by_order)
        orders.push_back({{"order", o.order},
                          {"fits", o.fits},
                          {"position", encode(o.position)},
                          {"residue", encode(o.residue)}});
    return {{"position", encode(b.position)},
            {"residue", encode(b.residue)},
            {"spread", encode(std::optional<double>(b.spread))},
            {"residue_spread", encode(std::optional<double>(b.residue_spread))},
            {"by_order", orders}};
}

inline json analysis(const PadeAnalysis &a) {
    json rows = json::array(), branches = json::array();
    for (const auto &r : a.approximants)
        rows.push_back({{"m", r.m},
                        {"n", r.n},
                        {"order", r.order},
                        {"status", r.fit ? "fit" : "rejected"},
                        {"fit", r.fit ? encode_pade(*r.fit) : json(nullptr)},
                        {"reason", r.reason}});
    for (const auto &b : a.branches) {
        auto branch = statistics(b);
        branch["stable"] = b.stable;
        branch["members"] = poles(b.members);
        branches.push_back(std::move(branch));
    }
    auto c = statistics(a.consensus);
    c["status"] = a.consensus.status;
    c["fits"] = a.consensus.fits;
    return {{"approximants", rows},
            {"poles", poles(a.poles)},
            {"rejected", poles(a.rejected)},
            {"branches", branches},
            {"consensus", c}};
}

inline json command(const json &input, int argc, char **argv, bool table) {
    if (!table && argc < 5)
        throw std::invalid_argument("pade requires numerator and denominator degrees");
    PadeAnalysisOptions o;
    bool diagnostics = false;
    std::optional<Real> at;
    std::string name;
    for (int i = table ? 3 : 5; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument("missing value for " + a);
            return argv[i];
        };
        auto number = [&]() {
            auto arg = next();
            std::size_t used;
            double value = std::stod(arg, &used);
            if (used != arg.size())
                throw std::invalid_argument("invalid number for " + a);
            return value;
        };
        auto integer = [&]() {
            auto arg = next();
            std::size_t used;
            int value = std::stoi(arg, &used);
            if (used != arg.size())
                throw std::invalid_argument("invalid integer for " + a);
            return value;
        };
        if (a == "--series")
            name = next();
        else if (a == "--dlog")
            o.dlog = true;
        else if (!table && a == "--at")
            at = std::stold(next());
        else if (table && a == "--max-degree")
            o.max_degree = integer();
        else if (table && a == "--min-order")
            o.min_order = integer();
        else if (table && a == "--min-orders")
            o.min_orders = integer();
        else if (table && a == "--min-fits")
            o.min_fits = integer();
        else if (table && a == "--match-tolerance")
            o.match_tolerance = number();
        else {
            diagnostics = true;
            if (!table && a == "--diagnostics")
                continue;
            if (a == "--positive")
                o.positive = true;
            else if (a == "--interval") {
                double lo = number();
                o.interval = std::pair{lo, number()};
            } else if (a == "--residue-sign")
                o.residue_sign = integer();
            else if (a == "--include-defective")
                o.exclude_defective = false;
            else if (a == "--x-scale")
                o.x_scale = number();
            else if (a == "--f-scale")
                o.f_scale = number();
            else if (a == "--real-tolerance")
                o.real_tolerance = number();
            else if (a == "--cancellation-tolerance")
                o.cancellation_tolerance = number();
            else if (a == "--residue-tolerance")
                o.residue_tolerance = number();
            else
                throw std::invalid_argument("unknown argument: " + a);
        }
    }
    const auto &coeff = name.empty() ? (input.is_array() ? input : input.at("coefficients"))
                                     : input.at("series").at(name).at("coefficients");
    Series s;
    s.c = coeff.get<std::vector<Real>>();
    if (s.c.empty())
        throw std::invalid_argument("empty coefficient array");
    for (auto x : s.c)
        if (!std::isfinite(x))
            throw std::invalid_argument("nonfinite series coefficient");
    if (table)
        return analysis(pade_analysis(s, o));
    int m = std::stoi(argv[3]), n = std::stoi(argv[4]);
    if (m < 0 || n < 0)
        throw std::invalid_argument("Pade degrees must be nonnegative");
    Pade p = o.dlog ? dlog_pade(s, m, n) : pade(s, m, n);
    auto output = encode_pade(p);
    if (diagnostics) {
        const auto selected = p.select_pole(o);
        output["pole_diagnostics"] = poles(p.pole_diagnostics(o));
        output["selection"] = {{"status", selected.status},
                               {"position", encode(selected.position)},
                               {"residue", encode(selected.residue)},
                               {"candidates", poles(selected.candidates)},
                               {"rejected", poles(selected.rejected)}};
    }
    if (at) {
        output["evaluation_point"] = *at;
        output["value"] = p.evaluate(*at);
    }
    return output;
}
} // namespace glc::pade_cli
