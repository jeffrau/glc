#include "abstract_json.hpp"
#include "exact.hpp"
#include "ising_reference.hpp"
#include "json_values.hpp"
#include "moment_json.hpp"
#include "thermal_fisher.hpp"
#include <climits>
#include <cmath>
#include <nlohmann/json.hpp>

#include <string_view>
namespace glc::exact {
namespace {
using json = nlohmann::json;
[[noreturn]] void invalid(const std::string &path, const std::string &reason) {
    throw std::invalid_argument(path + ": " + reason);
}
void require(bool ok, const std::string &path,
             const std::string &reason = "unsupported in rational mode") {
    if (!ok)
        invalid(path, reason);
}
void shape(const json &v, size_t n, const std::string &path) {
    require(v.is_array() && v.size() == n, path, "expected array of length " + std::to_string(n));
}
void allowed(const json &obj, std::initializer_list<std::string_view> keys,
             const std::string &path) {
    require(obj.is_object(), path, "expected JSON object");
    for (auto &[key, val] : obj.items())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            invalid(path + "." + key, "unsupported in rational mode");
}
size_t count(const json &v, const std::string &path, size_t max = SIZE_MAX) {
    require(v.is_number_unsigned() || (v.is_number_integer() && v.get<long long>() >= 0), path,
            "expected nonnegative integer");
    auto n = v.get<unsigned long long>();
    require(n <= max, path, "above supported limit");
    return n;
}
Q number(json &v, const std::string &path) {
    require(v.is_string() || v.is_number_integer(), path,
            "provide an integer, a rational string or an exact file literal (no binary float)");
    auto t = v.is_string() ? v.get<std::string>() : v.dump();
    require(!t.empty() && t.size() <= 8192, path, "empty or oversized rational token");
    size_t i = 0;
    auto digit = [&] { return i < t.size() && t[i] >= '0' && t[i] <= '9'; };
    auto eat = [&](char c) {
        if (i == t.size() || t[i] != c)
            return false;
        ++i;
        return true;
    };
    auto digits = [&](bool integer) {
        auto j = i;
        while (digit())
            ++i;
        require(i > j && (!integer || i - j == 1 || t[j] != '0'), path, "malformed number");
        return t.substr(j, i - j);
    };
    bool neg = eat('-');
    std::string mant = digits(true);
    Z den = 1;
    if (eat('/')) {
        neg ^= eat('-');
        den = Z(digits(true), 10);
        require(den != 0, path, "zero denominator");
    } else {
        int exponent = 0;
        if (eat('.')) {
            auto tail = digits(false);
            exponent -= int(tail.size());
            mant += tail;
        }
        if (eat('e') || eat('E')) {
            bool minus = eat('-');
            if (!minus)
                eat('+');
            auto exp = digits(false);
            require(exp.size() <= 5, path, "exponent too large");
            exponent += (minus ? -1 : 1) * std::stoi(exp);
        }
        require(std::abs(exponent) <= 4096 && mant.size() + std::abs(exponent) <= 8192, path,
                "decimal expansion too large");
        if (exponent < 0)
            mpz_ui_pow_ui(den.get_mpz_t(), 10, -exponent);
        else
            mant.append(exponent, '0');
    }
    require(i == t.size(), path, "malformed number");
    Z num(mant, 10);
    if (neg)
        num = -num;
    Q q = ratio(num, den);
    v = q.get_str();
    return q;
}
Real geometry(json &v, const std::string &path) {
    if (v.is_string()) {
        auto t = v.get<std::string>();
        require(t.size() <= 128, path, "invalid coordinate");
        size_t used = 0;
        auto x = std::stod(t, &used);
        require(used == t.size() && std::isfinite(x), path, "invalid coordinate");
        v = x;
    }
    require(v.is_number() && std::isfinite(v.get<double>()), path, "expected finite coordinate");
    return v.get<Real>();
}
XYZ vector3(json &v, const std::string &path) {
    shape(v, 3, path);
    XYZ x;
    for (int i = 0; i < 3; ++i)
        x[i] = number(v[i], path + "[" + std::to_string(i) + "]");
    return x;
}
XYZ diagonal(json &t, const std::string &path) {
    shape(t, 3, path);
    XYZ x;
    for (int i = 0; i < 3; ++i) {
        auto row = path + "[" + std::to_string(i) + "]";
        XYZ vals = vector3(t[i], row);
        for (int j = 0; j < 3; ++j)
            if (i != j)
                require(vals[j] == 0, row + "[" + std::to_string(j) + "]",
                        "requires diagonal XYZ tensor");
        x[i] = vals[i];
    }
    return x;
}
void onsite(json &t, std::array<Q, 4> &out, const std::string &path, bool thermal) {
    shape(t, 2, path);
    for (int i = 0; i < 2; ++i) {
        shape(t[i], 2, path);
        for (int j = 0; j < 2; ++j) {
            auto &v = t[i][j];
            if (v.is_array()) {
                shape(v, 2, path);
                require(number(v[1], path) == 0, path, "complex onsite operator");
            }
            out[2 * i + j] = number(v.is_array() ? v[0] : v, path + "[" + std::to_string(i) + "][" +
                                                                 std::to_string(j) + "]");
        }
    }
    require(out[1] == out[2] && (thermal || out[1] == 0), path,
            "requires real symmetric onsite operator, diagonal for Ising");
}
void parse(json &input, int override_order, Plan &p, bool graphs = false) {
    allowed(input, {"model", "expansion", "limits", "symmetry", "observable"}, "input");
    auto &e = input.at("expansion");
    allowed(e,
            {"arithmetic", "algorithm", "kind", "order", "field_order", "reference_axes", "auxiliary_field", "excitations",
             "evaluate_at", "momenta"},
            "expansion");
    p.excitations = e.value("excitations", false);
    require(!p.excitations || e.at("kind") == "ising", "expansion.excitations");
    require(p.excitations || !e.contains("momenta"), "expansion.momenta");
    require(p.excitations || !e.contains("evaluate_at"), "expansion.evaluate_at");
    if (p.excitations) {
        if (e.contains("evaluate_at"))
            p.evaluate_at = number(e["evaluate_at"], "expansion.evaluate_at");
        if (e.contains("momenta")) {
            require(e["momenta"].is_array(), "expansion.momenta");
            for (auto &v : e["momenta"]) {
                require(v.is_array() && !v.empty() && v.size() <= 3, "expansion.momenta",
                        "expected one to three reciprocal coordinates");
                XYZ point{};
                for (size_t j = 0; j < v.size(); ++j)
                    point[j] = number(v[j], "expansion.momenta");
                p.momenta.push_back(std::move(point));
            }
        } else
            p.momenta.push_back({});
    }
    p.thermal = e.at("kind") == "high_temperature";
    require(p.thermal || e.at("kind") == "ising", "expansion.kind");
    if (p.thermal)
        require(!e.contains("algorithm") && !e.contains("reference_axes"),
                "expansion.algorithm/reference_axes");
    else
        require(e.value("algorithm", "clusters") == "sites", "expansion.algorithm",
                "requires sites");
    if (override_order >= 0)
        e["order"] = override_order;
    p.order = count(e.value("order", json(4)), "expansion.order", p.thermal ? 32 : 21);
    require(!p.thermal || p.order >= 2, "expansion.order", "thermal order must be at least 2");
    e["order"] = p.order;
    if (e.contains("field_order")) {
        p.field_order = count(e.at("field_order"), "expansion.field_order", p.order);
        require(p.thermal && input.contains("observable") && p.field_order >= 2,
                "expansion.field_order", "requires a thermal source and 2 <= field_order <= order");
    }
    e["arithmetic"] = "rational";
    auto &l = p.limits;
    if (!input.contains("limits"))
        input["limits"] = json::object();
    auto &a = input["limits"];
    allowed(a,
            {"threads",
             "worker_batch_size",
             "max_states",
             "max_clusters",
             "max_support_workspace_bytes",
             "kernel_cache_bytes",
             "selection_rules",
             "parallel_enumeration",
             "thermal_defer_sources",
             "thermal_bridge_responses",
             "site_graphs",
             "compact_states",
             "site_charge_pruning",
             "site_independent_set_pruning",
             "site_orbits",
             "site_level_bound",
             "require_site_certificate",
             "exact_kernel",
             "exact_workspace_bytes",
             "exact_retained_bytes",
             "thermal_half_powers",
             "sector_blocks",
             "thermal_orbits",
             "thermal_graphs"},
            "limits");
    require(a.value("site_graphs", true), "limits.site_graphs");
    require(!a.value("site_level_bound", false), "limits.site_level_bound");
    require(!a.value("require_site_certificate", false), "limits.require_site_certificate");
    auto option = [&](auto &field, const std::string &key, size_t max = SIZE_MAX) {
        if (a.contains(key))
            field = count(a[key], "limits." + key, max);
        a[key] = field;
    };
    option(l.threads, "threads", 256);
    require(l.threads > 0, "limits.threads", "requires 1 to 256 workers");
#ifndef GLC_HAVE_OPENMP
    require(l.threads == 1, "limits.threads", "OpenMP unavailable");
#endif
    if (a.contains("max_states")) {
        l.max_states = count(a.at("max_states"), "limits.max_states", INT_MAX);
        require(*l.max_states > 0, "limits.max_states", "requires a positive integer");
    }
    l.max_clusters = cluster_limit_from_json(a);
    if (a.contains("max_support_workspace_bytes")) {
        option(l.max_support_workspace_bytes, "max_support_workspace_bytes");
        require(l.max_support_workspace_bytes > 0, "limits.max_support_workspace_bytes",
                "requires a positive integer");
    }
    option(l.kernel_cache_bytes, "kernel_cache_bytes");
    option(l.worker_batch_size, "worker_batch_size", 65536);
    option(p.workspace_bytes, "exact_workspace_bytes");
    option(p.retained_bytes, "exact_retained_bytes");
    auto kernel = a.value("exact_kernel", "scaled");
    p.direct = kernel == "direct";
    p.force_gmp = kernel == "gmp";
    require(!p.excitations || !p.direct, "limits.exact_kernel",
            "one-particle series require scaled arithmetic");
    require(kernel == "scaled" || (!p.thermal && p.direct) || (p.thermal && p.force_gmp),
            "limits.exact_kernel");
    l.site_clusters = !p.thermal;
    l.selection_rules = a.value("selection_rules", true);
    l.parallel_enumeration = a.value("parallel_enumeration", true);
    l.thermal_defer_sources = a.value("thermal_defer_sources", true);
    l.thermal_bridge_responses = a.value("thermal_bridge_responses", true);
    l.site_charge_pruning = a.value("site_charge_pruning", true);
    l.site_independent_set_pruning = a.value("site_independent_set_pruning", true);
    l.compact_states = a.value("compact_states", true);
    l.site_orbits = a.value("site_orbits", true);
    l.thermal_orbits = a.value("thermal_orbits", true);
    l.thermal_graphs = a.value("thermal_graphs", true);
    l.thermal_half_powers = a.value("thermal_half_powers", true);
    l.sector_blocks = a.value("sector_blocks", true);
    if (input.contains("symmetry")) {
        auto &s = input["symmetry"];
        allowed(s, {"enabled", "geometry_tolerance", "tensor_tolerance"}, "symmetry");
        l.use_symmetry = s.value("enabled", false);
        if (s.contains("geometry_tolerance"))
            l.symmetry_geometry_tolerance =
                geometry(s["geometry_tolerance"], "symmetry.geometry_tolerance");
        if (s.contains("tensor_tolerance"))
            s["tensor_tolerance"] = 0;
    }
    auto &m = input.at("model");
    allowed(m, {"dimension", "name", "sites", "lattice", "field", "mu_b", "bonds"}, "model");
    auto &model = p.model;
    model.dimension = count(m.value("dimension", json(1)), "model.dimension", 3);
    model.name = m.value("name", "model");
    if (m.contains("lattice")) {
        shape(m["lattice"], 3, "model.lattice");
        for (int i = 0; i < 3; ++i) {
            shape(m["lattice"][i], 3, "model.lattice");
            for (int j = 0; j < 3; ++j)
                model.lattice(i, j) = geometry(m["lattice"][i][j], "model.lattice");
        }
    }
    XYZ field{};
    Q mu = 1;
    if (m.contains("mu_b"))
        mu = number(m["mu_b"], "model.mu_b");
    if (m.contains("field"))
        field = vector3(m["field"], "model.field");
    require(field[1] == 0 && (p.thermal || field[0] == 0), "model.field");
    require(!graphs || field == XYZ{}, "abstract_graphs", "requires zero field");
    auto &sites = m.at("sites");
    require(sites.is_array() && !sites.empty(), "model.sites");
    if (e.contains("auxiliary_field")) {
        auto &field = e["auxiliary_field"];
        const std::string path = "expansion.auxiliary_field";
        require(!p.thermal, path);
        if (field.is_array())
            shape(field, sites.size(), path);
        else
            require(!field.is_null() && !field.is_object(), path);
        for (auto &t : field)
            require(t.is_number_float() ? t.get<double>() == 0 : number(t, path) == 0,
                    path, "nonzero auxiliary_field requires floating arithmetic");
        e.erase("auxiliary_field");
    }
    if (!p.thermal)
        shape(e.at("reference_axes"), sites.size(), "expansion.reference_axes");
    for (size_t i = 0; i < sites.size(); ++i) {
        auto &s = sites[i];
        std::string path = "model.sites[" + std::to_string(i) + "]";
        allowed(s, {"position", "twice_spin", "g", "onsite"}, path);
        Atom atom;
        atom.twice_spin = count(s.value("twice_spin", json(1)), path + ".twice_spin");
        require(atom.twice_spin == 1 || (graphs && atom.twice_spin >= 2 && atom.twice_spin <= 100), path + ".twice_spin",
                graphs ? "requires spin between 1/2 and 50" : "requires spin 1/2");
        if (graphs)
            require(!s.contains("onsite"), path + ".onsite",
                    "abstract_graphs requires exchange only");
        if (s.contains("position")) {
            shape(s["position"], 3, path + ".position");
            for (int j = 0; j < 3; ++j)
                atom.position[j] = geometry(s["position"][j], path + ".position");
        }
        model.atoms.push_back(atom);
        Vertex v;
        if (!p.thermal) {
            XYZ axis = vector3(e["reference_axes"][i],
                               "expansion.reference_axes[" + std::to_string(i) + "]");
            require(axis[0] == 0 && axis[1] == 0 && abs(axis[2]) == 1, "expansion.reference_axes",
                    "expected +z or -z");
            v.sign = axis[2] == 1 ? 1 : -1;
        }
        v.g = !graphs && s.contains("g") ? diagonal(s["g"], path + ".g") : XYZ{1, 1, 1};
        if (s.contains("onsite"))
            onsite(s["onsite"], v.h, path + ".onsite", p.thermal);
        Q z = mu * v.g[2] * field[2] / 2, x = mu * v.g[0] * field[0] / 2;
        v.h[0] -= z;
        v.h[3] += z;
        v.h[1] -= x;
        v.h[2] -= x;
        p.vertices.push_back(v);
    }
    if (!m.contains("bonds"))
        m["bonds"] = json::array();
    require(m["bonds"].is_array(), "model.bonds");
    for (auto &b : m["bonds"]) {
        std::string path = "model.bonds[" + std::to_string(p.edges.size()) + "]";
        allowed(b, {"a", "b", "delta", "J"}, path);
        Bond bond;
        bond.a = count(b.at("a"), path + ".a", sites.size() - 1);
        bond.b = count(b.at("b"), path + ".b", sites.size() - 1);
        auto &delta = b.at("delta");
        require(delta.is_array() && !delta.empty() && delta.size() <= 3, path + ".delta");
        for (size_t j = 0; j < delta.size(); ++j) {
            require(delta[j].is_number_integer() && std::abs(delta[j].get<double>()) <= 1000000,
                    path + ".delta", "expected bounded integer translation");
            bond.displacement[j] = delta[j].get<int>();
        }
        model.bonds.push_back(bond);
        Edge link;
        link.h = diagonal(b.at("J"), path + ".J");
        p.edges.push_back(link);
    }
    model.validate();
    if (!p.thermal) {
        std::vector<int> up;
        for (auto &v : p.vertices)
            up.push_back(v.sign < 0);
        check_ising_reference<Q>(
            std::vector<int>(up.size(), 2), up,
            [&](const std::vector<int> &s) {
                Q e = 0;
                for (size_t a = 0; a < s.size(); ++a)
                    e += p.vertices[a].h[s[a] ? 3 : 0];
                for (size_t i = 0; i < p.edges.size(); ++i) {
                    const auto &b = model.bonds[i];
                    const Q z = p.edges[i].h[2] / 4;
                    e += s[b.a] == s[b.b] ? z : Q(-z);
                }
                return e;
            },
            Q(0));
    }
    if ((p.source = input.contains("observable"))) {
        auto &obs = input.at("observable");
        auto kind = obs.value("kind", "spin");
        if (kind == "spin" || kind == "moment") {
            allowed(obs, {"kind", "direction", "weights", "name"}, "observable");
            auto dir = obs.contains("direction") ? vector3(obs["direction"], "observable.direction")
                                                 : XYZ{0, 0, 1};
            require(dir[1] == 0 && (p.thermal || dir[0] == 0), "observable.direction");
            if (obs.contains("weights"))
                shape(obs["weights"], sites.size(), "observable.weights");
            for (size_t i = 0; i < sites.size(); ++i) {
                auto &v = p.vertices[i];
                Q w = 1;
                if (obs.contains("weights"))
                    w = number(obs["weights"][i], "observable.weights");
                Q z = w * dir[2] / 2, x = w * dir[0] / 2;
                if (kind == "moment") {
                    z *= mu * v.g[2];
                    x *= mu * v.g[0];
                }
                v.q = {z, x, x, -z};
            }
        } else if (kind == "bond") {
            allowed(obs, {"kind", "bond_indices", "tensor", "name"}, "observable");
            auto t = diagonal(obs.at("tensor"), "observable.tensor");
            require(obs.at("bond_indices").is_array(), "observable.bond_indices");
            for (auto &id : obs["bond_indices"]) {
                auto i = count(id, "observable.bond_indices");
                require(i < p.edges.size(), "observable.bond_indices");
                for (int k = 0; k < 3; ++k)
                    p.edges[i].q[k] += t[k];
            }
        } else if (kind == "onsite") {
            allowed(obs, {"kind", "matrices", "name"}, "observable");
            shape(obs.at("matrices"), sites.size(), "observable.matrices");
            for (size_t i = 0; i < sites.size(); ++i)
                onsite(obs["matrices"][i], p.vertices[i].q, "observable.matrices", p.thermal);
        } else
            invalid("observable.kind", "unsupported observable");
    }
    if (p.thermal)
        return;
    for (auto &v : p.vertices) {
        int i = v.sign == 1 ? 0 : 3;
        p.energy += v.h[i];
        p.probe += v.q[i];
        v.cost = v.h[3 - i] - v.h[i];
        v.probe = v.q[3 - i] - v.q[i];
    }
    for (size_t i = 0; i < p.edges.size(); ++i) {
        const auto &bond = model.bonds[i];
        auto &edge = p.edges[i];
        auto &a = p.vertices[bond.a], &b = p.vertices[bond.b];
        int sign = a.sign * b.sign;
        edge.correction = sign * edge.h[2];
        edge.probe = sign * edge.q[2];
        p.energy += edge.correction / 4;
        p.probe += edge.probe / 4;
        // Both endpoints contribute, also for translated same-basis links.
        a.cost -= edge.correction / 2;
        b.cost -= edge.correction / 2;
        a.probe -= edge.probe / 2;
        b.probe -= edge.probe / 2;
        for (int k = 0; k < 2; ++k) {
            int product = k ? -sign : sign;
            edge.flip[k] = (edge.h[0] - product * edge.h[1]) / 4;
            edge.insert[k] = (edge.q[0] - product * edge.q[1]) / 4;
            p.transverse |= edge.insert[k] != 0;
        }
    }
}
// In a scalar band each reversed hopping has the same coefficient.
// Only the cosine survives. For these reduced phase denominators it is rational.
bool scalar_band(const Plan &p, const Result &r, const XYZ &q, Poly &band) {
    std::vector<Poly> diag(p.vertices.size(), Poly(p.order + 1));
    for (auto &[key, values] : r.hopping) {
        if (key.a != key.b)
            return false;
        Q phase = 0;
        for (int i = 0; i < 3; ++i)
            phase += q[i] * key.displacement[i];
        auto d = phase.get_den();
        Q c;
        if (d == 1)
            c = 1;
        else if (d == 2)
            c = -1;
        else if (d == 3)
            c = Q(-1, 2);
        else if (d == 4)
            c = 0;
        else if (d == 6)
            c = Q(1, 2);
        else
            return false;
        for (size_t j = 0; j < values.size(); ++j)
            diag[key.a][j] += c * values[j];
    }
    band = diag.front();
    return std::all_of(diag.begin(), diag.end(), [&](auto &v) { return v == band; });
}

void excitations(json &out, const Plan &p, const Result &r, size_t &num_bits, size_t &den_bits) {
    out["excitation_convention"] = "one spin flip, real laboratory spin basis, relative to the "
                                   "dressed vacuum; q in reciprocal cell coordinates";
    out["band_evaluation"] =
        "numerical energies from truncated hopping; series, when present, is exact";
    out["hopping"] = json::array();
    out["bands"] = json::array();
    for (size_t i = 0; i < p.vertices.size(); ++i)
        out["excitation_flavors"].push_back({{"index", i}, {"site_index", i}, {"local_level", 1}});
    auto encode = [&](const Poly &v) {
        json values = json::array();
        for (auto &x : v) {
            values.push_back(x.get_str());
            num_bits = std::max(num_bits, bits(x.get_num()));
            den_bits = std::max(den_bits, bits(x.get_den()));
        }
        return values;
    };
    GroundResult numeric;
    bool can_evaluate = std::isfinite(p.evaluate_at.get_d());
    for (auto &[key, values] : r.hopping) {
        out["hopping"].push_back({{"a", key.a},
                                  {"b", key.b},
                                  {"delta", key.displacement},
                                  {"known_order", p.order},
                                  {"coefficients", encode(values)}});
        if (!p.momenta.empty()) {
            auto &v = numeric.hopping[key];
            for (auto &x : values) {
                double y = x.get_d();
                can_evaluate &= std::isfinite(y);
                v.emplace_back(y, 0);
            }
        }
    }
    for (auto &point : p.momenta) {
        Vec3 q;
        json entry;
        for (int j = 0; j < 3; ++j) {
            q[j] = point[j].get_d();
            entry["q_exact"].push_back(point[j].get_str());
        }
        entry["lambda_exact"] = p.evaluate_at.get_str();
        if (can_evaluate && q.allFinite()) {
            entry["q"] = {q[0], q[1], q[2]};
            entry["lambda"] = p.evaluate_at.get_d();
            auto values = excitation_bands(p.model, numeric, q, p.evaluate_at.get_d());
            require(std::all_of(values.begin(), values.end(),
                                [](auto x) { return std::isfinite(double(x)); }),
                    "expansion.evaluate_at",
                    "nonfinite band evaluation, use empty momenta for series only");
            entry["energies"] = values;
        } else
            entry["evaluation_error"] = "numeric range exceeded";
        Poly band;
        if (scalar_band(p, r, point, band)) {
            Q truncated = 0;
            for (auto it = band.rbegin(); it != band.rend(); ++it)
                truncated = truncated * p.evaluate_at + *it;
            entry["truncated_energy_exact"] = truncated.get_str();
            entry["series"] = {{"variable", "lambda"},
                               {"known_order", p.order},
                               {"normalization", "excitation energy"},
                               {"coefficients", encode(band)}};
        }
        out["bands"].push_back(std::move(entry));
    }
}
} // namespace

Q rational_token(json v, const std::string &path) { return number(v, path); }

// Cut offsets follow exactly the same coordinate conversion as site positions.
void thermal_offset(json &v) { geometry(v, "plane.offset"); }

Plan thermal_plan(json input, int order) {
    Plan p;
    parse(input, order, p);
    if (!p.thermal || p.source)
        throw std::invalid_argument("expected an unmeasured high_temperature request");
    return p;
}

// Keep the common-unit trace integer until after subtraction and embedding.
// Channel amplitudes, source weights and the final physical scale are rational.
struct GraphProbe {
    std::string name;
    std::vector<XYZ> axes;
};
using Probes = std::vector<GraphProbe>;
using SourcePair = std::pair<size_t, size_t>;

static Weight graph_weight(const Plan &p, json &input, abstract_ht::Summary &stats, json &axes,
                           json &marked, std::map<std::string, Poly> &extra, Progress progress) {
    const auto sites = p.vertices.size();
    const int n = int(p.order);
    const int spin = p.model.atoms.front().twice_spin;
    const abstract_ht::Units units(spin);
    const int z = units.single;
    auto &model = input.at("model");
    std::vector<std::array<XYZ, 3>> tensors(sites);
    for (size_t i = 0; i < sites; ++i) {
        auto &site = model.at("sites").at(i);
        if (site.contains("g")) {
            auto &g = site["g"];
            shape(g, 3, "site.g");
            for (int a = 0; a < 3; ++a)
                tensors[i][a] = vector3(g[a], "site.g");
        } else
            for (int a = 0; a < 3; ++a)
                tensors[i][a][a] = 1;
    }
    Q mu = model.contains("mu_b") ? number(model["mu_b"], "model.mu_b") : Q(1);
    auto probe = [&](const json &source) {
        auto q = source;
        allowed(q, {"name", "kind", "direction", "weights"}, "abstract_graphs probe");
        auto kind = q.value("kind", "spin");
        require(kind == "spin" || kind == "moment", "abstract_graphs",
                "requires a spin or moment probe");
        auto dir =
            q.contains("direction") ? vector3(q["direction"], "probe.direction") : XYZ{0, 0, 1};
        GraphProbe op{q.value("name", ""), std::vector<XYZ>(sites)};
        if (q.contains("weights"))
            shape(q["weights"], sites, "probe.weights");
        for (size_t i = 0; i < sites; ++i) {
            Q w = q.contains("weights") ? number(q["weights"][i], "probe.weights") : Q(1);
            for (int a = 0; a < 3; ++a) {
                if (kind == "moment") {
                    for (int b = 0; b < 3; ++b)
                        op.axes[i][a] += w * mu * dir[b] * tensors[i][b][a];
                } else
                    op.axes[i][a] = w * dir[a];
            }
        }
        return op;
    };
    Probes sources, equal, dynamic, qfi;
    fisher_request(input, [&](const json &q) { qfi.push_back(probe(q)); });
    if (p.source)
        sources.push_back(probe(input.at("observable")));
    if (input.contains("observables"))
        for (auto &q : input.at("observables"))
            sources.push_back(probe(q));
    if (input.contains("static_structure")) {
        auto &spec = input.at("static_structure");
        allowed(spec, {"probes", "momenta", "pairs"}, "static_structure");
        for (auto key : {"momenta", "pairs"})
            require(
                !spec.contains(key) || (spec[key].is_array() && spec[key].empty()),
                "static_structure",
                "rational graphs save all displacements. Select pairs or momenta on the result");
        require(spec.contains("probes") && spec["probes"].is_array() && !spec["probes"].empty(),
                "static_structure.probes");
        std::set<std::string> names;
        for (auto &q : spec["probes"]) {
            equal.push_back(probe(q));
            auto &name = equal.back().name;
            require(!name.empty() && names.insert(name).second, "static_structure.probes",
                    "requires unique names");
        }
    }
    auto powers = frequency_request(input, n, [&](const json &q) { dynamic.push_back(probe(q)); });
    auto common = input;
    common["expansion"]["arithmetic"] = "floating";
    auto selected = thermal_pairs(common),
         spatial = thermal_pairs(common, "spatial_susceptibilities");
    std::set<SourcePair> pairs;
    if (selected)
        pairs.insert(selected->begin(), selected->end());
    else
        for (size_t i = 0; i < sources.size(); ++i)
            for (size_t j = i; j < sources.size(); ++j)
                pairs.emplace(i, j);
    if (spatial)
        pairs.insert(spatial->begin(), spatial->end());
    auto conserved = [&](int a) {
        for (auto &e : p.edges)
            if (e.h[(a + 1) % 3] != e.h[(a + 2) % 3])
                return false;
        return true;
    };
    bool uniform = p.source;
    int active = 0, field_axis = -1;
    Q norm = 0;
    for (auto group : {&sources, &equal, &dynamic, &qfi})
        for (auto &op : *group)
            for (auto &v : op.axes)
                for (int a = 0; a < 3; ++a)
                    if (v[a] != 0)
                        active |= 1 << a;
    if (p.source) {
        auto &v = sources.front().axes;
        for (auto &x : v)
            uniform &= x == v.front();
        for (int a = 0; a < 3; ++a)
            if (v.front()[a] != 0) {
                uniform &= conserved(a);
                field_axis = a;
                norm += v.front()[a] * v.front()[a];
            }
    }
    require(uniform || p.field_order <= 2, "abstract_graphs",
            "higher derivatives require a conserved uniform source");
    if (!active)
        active = 4;
    abstract_ht::Request req;
    req.order = n;
    req.kubo = !pairs.empty() && !uniform;
    req.qfi = !qfi.empty();
    req.equal = !equal.empty() || powers.contains(0);
    for (int k : powers)
        if (k)
            req.powers.push_back(k);
    req.limits = p.limits;
    req.limits.max_dense_workspace_bytes = p.workspace_bytes;
    req.limits.max_support_workspace_bytes =
        std::min(p.limits.max_support_workspace_bytes, p.retained_bytes);
    Z den = 1, divisor = 0;
    for (auto &e : p.edges)
        for (auto &v : e.h)
            include_denominator(den, v);
    for (auto &e : p.edges)
        for (auto &v : e.h) {
            Z j = scaled(v, den);
            mpz_gcd(divisor.get_mpz_t(), divisor.get_mpz_t(), j.get_mpz_t());
        }
    if (!divisor)
        divisor = 1;
    bool twice = false;
    for (auto &e : p.edges) {
        auto &c = req.exchange.emplace_back();
        for (int a = 0; a < 3; ++a) {
            Z j = scaled(e.h[a], den) / divisor;
            require(abs(j) <= 1000000, "abstract_graphs",
                    "requires small integral exchange ratios");
            c[a] = int(j.get_si());
        }
        twice |= spin == 2 && ((c[0] - c[1]) % 2 || (c[1] - c[2]) % 2);
    }
    if (twice)
        for (auto &c : req.exchange)
            for (int &x : c)
                x *= 2;
    const Q scale = ratio(divisor, units.exchange * (twice ? 2 : 1) * den);
    std::vector<Q> factor(req.total() + 1, 1);
    for (int j = 1; j <= req.total(); ++j)
        factor[j] = factor[j - 1] * scale;
    struct Part {
        int mask;
        abstract_ht::Summary data;
    };
    std::vector<Part> parts;
    Weight sum(n, p.field_order);
    for (int axis : {2, 0, 1}) {
        if (!(active >> axis & 1))
            continue;
        int mask = 0;
        std::string label;
        for (int a = 0; a < 3; ++a)
            if ((active >> a & 1) && std::all_of(req.exchange.begin(), req.exchange.end(),
                                                 [&](auto &c) { return c[a] == c[axis]; })) {
                mask |= 1 << a;
                label += "xyz"[a];
            }
        active &= ~mask;
        auto task = req;
        if (uniform && field_axis >= 0 && (mask >> field_axis & 1))
            task.field = int(p.field_order);
        for (auto &c : task.exchange)
            c = {c[(axis + 1) % 3], c[(axis + 2) % 3], c[axis]};
        auto s = abstract_ht::solve(p.model, task, progress);
        axes.push_back({{"axes", label},
                        {"phases", s.seconds},
                        {"traces", s.traces + s.words},
                        {"hits", s.hits}});
        Q field = 1;
        for (int k = 0; k <= task.field; k += 2) {
            for (int j = 0; j <= n - k; ++j)
                sum.c[k][j + k] = field * factor[j] * Z(s.uniform[k][j].str()) /
                                  abstract_ht::factorial(k) / abstract_ht::factorial(j);
            field *= norm / (z * z);
        }
        parts.push_back({mask, std::move(s)});
    }
    auto metadata = [&](json &data, const Probes &probes, int last) {
        std::vector<std::vector<int>> ids(probes.size(), std::vector<int>(sites, -1));
        auto &components = data["components"] = json::array();
        data["means"] = json::array();
        for (size_t i = 0; i < probes.size(); ++i) {
            data["channels"].push_back(probes[i].name);
            for (size_t t = 0; t < sites; ++t)
                if (probes[i].axes[t] != XYZ{}) {
                    ids[i][t] = int(components.size());
                    auto &r = p.model.atoms[t].position;
                    components.push_back({{"channel", i},
                                          {"id", "spin_" + std::to_string(t)},
                                          {"position", {r[0], r[1], r[2]}}});
                    data["means"].push_back(
                        {{"known_order", last},
                         {"coefficients", std::vector<std::string>(last + 1, "0")}});
                }
        }
        return ids;
    };
    auto rows = [&](const Probes &probes, const auto &ids, int k, json *output,
                    bool fisher_row = false) {
        bool kubo = k < 0;
        int last = n - int(kubo);
        std::map<HoppingKey, Poly> table;
        std::map<SourcePair, Poly> totals;
        if (kubo)
            for (auto pair : pairs)
                totals.emplace(pair, Poly(n));
        for (auto &[mask, s] : parts) {
            auto &values = fisher_row ? s.qfi : kubo ? s.kubo : k ? s.moments.at(k) : s.equal;
            for (auto &[key, row] : values) {
                Poly coeff(last + 1);
                for (size_t j = 0; j < row.size(); ++j)
                    coeff[j + int(kubo)] = factor[j + std::max(k, 0)] * Z(row[j].str()) /
                                           (fisher_row ? fisher::scale : 1) /
                                           abstract_ht::factorial(j + (kubo ? 2 : 1)) /
                                           (kubo ? z * z : units.pair);
                for (size_t i = 0; i < probes.size(); ++i)
                    for (size_t j = 0; j < probes.size(); ++j) {
                        SourcePair ij = std::minmax(i, j);
                        if (kubo && !pairs.contains(ij))
                            continue;
                        Q dot = 0;
                        for (int a = 0; a < 3; ++a)
                            if (mask >> a & 1)
                                dot += probes[i].axes[key.a][a] * probes[j].axes[key.b][a];
                        if (!dot)
                            continue;
                        auto add = [&](Poly &poly) {
                            for (int l = 0; l <= last; ++l)
                                poly[l] += dot * coeff[l];
                        };
                        if (kubo && i <= j)
                            add(totals.at(ij));
                        if (output && (!kubo || std::find(spatial->begin(), spatial->end(), ij) !=
                                                    spatial->end())) {
                            HoppingKey h{ids[i][key.a], ids[j][key.b], key.displacement};
                            add(table.try_emplace(h, last + 1).first->second);
                        }
                    }
            }
        }
        if (output) {
            *output = json::array();
            for (auto &[key, row] : table)
                if (std::any_of(row.begin(), row.end(), [](auto &x) { return x != 0; })) {
                    json c = json::array();
                    for (auto &x : row)
                        c.push_back(x.get_str());
                    output->push_back({{"a", key.a},
                                       {"b", key.b},
                                       {"delta", key.displacement},
                                       {"known_order", last},
                                       {"coefficients", std::move(c)}});
                }
        }
        return totals;
    };
    if (!equal.empty()) {
        auto &data = marked["static_structure"];
        data["momenta"] = json::array();
        data["convention"] = "ordered connected <Q_a(0)^dagger Q_b(R)>";
        auto ids = metadata(data, equal, n);
        rows(equal, ids, 0, &data["covariance"]);
    }
    if (!qfi.empty()) {
        auto &data = marked[qfi_key];
        data["convention"] = qfi_convention;
        data["shared_trace_order"] = req.total();
        auto ids = metadata(data, qfi, n);
        rows(qfi, ids, 0, &data["covariance"], true);
    }
    if (!dynamic.empty()) {
        auto &data = marked["thermal_frequency_moments"];
        data["convention"] = "connected <A(0)^dagger ad_H^k B(R)> in beta, raw frequency powers";
        auto ids = metadata(data, dynamic, n);
        for (int k : powers)
            rows(dynamic, ids, k, &data["moments"][std::to_string(k)]);
    }
    if (req.kubo) {
        json *output = nullptr;
        std::vector<std::vector<int>> ids;
        if (spatial) {
            auto &data = marked["spatial_susceptibilities"];
            ids = metadata(data, sources, n - 1);
            data["pairs"] = *spatial;
            data["known_order"] = n - 1;
            data["convention"] =
                "connected Kubo susceptibility per cell, phase +2 pi i q.(R+r_b-r_a)";
            output = &data["covariance"];
        }
        for (auto &[pair, poly] : rows(sources, ids, -1, output)) {
            auto [i, j] = pair;
            if (p.source) {
                for (int l = 1; l < n; ++l)
                    sum.c[2][l + 1] = poly[l] / 2;
            } else {
                auto name = susceptibility_key(i, j);
                marked["thermal_response"]["selected_susceptibilities"].push_back({i, j, name});
                extra.emplace(name, std::move(poly));
            }
        }
    }
    if (input.contains("observables")) {
        auto &data = marked["thermal_response"];
        data["known_order"] = n - 1;
        if (pairs.empty())
            data["selected_susceptibilities"] = json::array();
        for (size_t i = 0; i < sources.size(); ++i) {
            auto name = "observable_" + std::to_string(i);
            data["names"].push_back(sources[i].name);
            data["expectation_keys"].push_back(name);
            extra.emplace(name, Poly(n));
        }
    }
    stats = std::move(parts.front().data);
    for (size_t j = 1; j < parts.size(); ++j)
        combine_graph_work(stats, parts[j].data);
    for (int k : powers)
        marked["thermal_frequency_moments"]["calculations"][std::to_string(k)] = {
            {"finite_solves", stats.fits},
            {"graph_hits", stats.hits},
            {"max_states", stats.states},
            {"largest_dense_workspace_estimate", stats.workspace},
            {"worker_threads", stats.threads},
            {"shared_trace_order", req.total()}};
    return sum;
}

json run(json input, int order, Progress progress, const char *version) {
    Plan p;
    bool graphs = input.at("expansion").value("algorithm", "") == "abstract_graphs";
    auto original = graphs ? input : json{};
    if (graphs) {
        input["expansion"].erase("algorithm");
        input["expansion"].erase("field_order");
        for (auto key :
             {"observable", "observables", "susceptibilities", "spatial_susceptibilities",
              "static_structure", "thermal_frequency_moments", "quantum_fisher_information"})
            input.erase(key);
    }
    parse(input, order, p, graphs);
    json marked = json::object();
    std::map<std::string, Poly> extra;
    abstract_ht::Summary stats;
    json axes = json::array();
    Result r;
    if (graphs) {
        input = std::move(original);
        input["expansion"]["order"] = p.order;
        p.source = input.contains("observable");
        p.field_order = count(input.at("expansion").value("field_order", json(2)),
                              "expansion.field_order", p.order);
        require(p.field_order == 2 || p.source, "expansion.field_order",
                "higher derivatives require a single observable");
        r.sum = graph_weight(p, input, stats, axes, marked, extra, std::move(progress));
    } else
        r = calculate(p, std::move(progress));
    auto sites = p.vertices.size();
    json out = {{"schema_version", 2},
                {"software_version", version},
                {"arithmetic", "rational"},
                {"coefficient_encoding", "reduced_fraction"},
                {"input", std::move(input)},
                {"computed_order", p.order},
                {"sites_per_cell", sites},
                {"model", p.model.name},
                {"coefficient_convention",
                 "coefficient[n] multiplies variable^n; ordinary Taylor coefficients"},
                {"backend", p.thermal ? "high_temperature" : "ising"},
                {"algorithm", p.thermal ? "terms" : "sites"},
                {"kernel", p.thermal  ? "integer_trace"
                           : p.direct ? "direct"
                                      : "scaled"},
                {"cluster_count", r.embeddings},
                {"cluster_orbits", r.orbits},
                {"worker_threads", p.limits.threads},
                {"symmetry",
                 {{"candidate_operations", r.candidates}, {"verified_operations", r.operations}}},
                {"kernel_cache", {{"hits", r.hits}, {"estimated_bytes", r.cache_bytes}}},
                {"evaluated_kernels", r.solves},
                {"phase_seconds", r.seconds},
                {"enumeration", encode_enumeration(r.enumeration)},
                {"selection_bound", r.pruned},
                {"retained_weight_bytes", r.retained_bytes},
                {"largest_cluster_states", r.stats.states},
                {"largest_block", r.stats.block},
                {"max_kernel_integer_bits", r.stats.integer_bits},
                {"largest_estimated_workspace", r.stats.workspace}};
    out["workspace_serial_retries"] = r.retries;
    out["phase_timing"] =
        "finite kernel and subtraction durations are summed worker times, total is wall time";
    if (p.thermal) {
        if (p.field_order > 2) {
            out["field_order"] = p.field_order;
            out["field_derivative_convention"] = "d^k log Z(H-sQ)/ds^k at s=0, including k!";
        }
        out["max_trace_bound_bits"] = r.stats.trace_bound_bits;
        out["thermal_half_powers"] = p.limits.thermal_half_powers;
        out["xx_path_kernels"] = r.path_kernels;
        out["bridge_zero_proofs"] = r.zero_proofs;
        out["bridge_response_kernels"] = r.bridge_response_kernels;
        out["finite_traces"] = r.solves - r.bridge_response_kernels - r.path_kernels;
        out["fixed_width_kernels"] = r.fixed_width;
        out["wide_accumulator_kernels"] = r.wide_sums;
        if (p.source)
            out["source_convention"] = "H(source)=H-source*Q, susceptibility=d<Q>/d(source)";
    } else {
        out["compact_states"] = p.limits.compact_states && !p.transverse;
        out["decomposition"] = "H0 is the full diagonal Hamiltonian, V the pair-flip remainder";
    }
    if (graphs) {
        for (auto key : {"enumeration", "selection_bound", "workspace_serial_retries", "phase_timing",
                         "cluster_orbits", "symmetry", "retained_weight_bytes", "largest_block",
                         "max_kernel_integer_bits", "max_trace_bound_bits", "thermal_half_powers",
                         "xx_path_kernels", "bridge_zero_proofs", "bridge_response_kernels",
                         "fixed_width_kernels", "wide_accumulator_kernels"})
            out.erase(key);
        graph_stats(out, stats);
        out["abstract_graphs"]["axis_passes"] = std::move(axes);
        out["evaluated_kernels"] = stats.traces + stats.words;
        out["largest_cluster_states"] = stats.states;
        out["largest_estimated_workspace"] = stats.workspace;
    }
    size_t num_bits = 0, den_bits = 0;
    out.update(marked);
    auto series = observables(p, r.sum);
    series.insert(extra.begin(), extra.end());
    for (auto &[name, poly] : series) {
        size_t expected =
            p.order - (p.thermal && (name == "energy" || name.starts_with("observable") ||
                                     name.starts_with("susceptibility")));
        if (poly.size() != expected + 1)
            throw std::logic_error("wrong order for " + name);
        for (bool per_site : {false, true}) {
            Q factor = 1;
            if (per_site)
                factor /= sites;
            auto &s = out["series"][name + (per_site ? "_per_site" : "_per_cell")];
            s = {{"variable", p.thermal ? "beta" : "lambda"},
                 {"known_order", expected},
                 {"normalization",
                  per_site ? "per spin site, averaged over the basis" : "per translation cell"}};
            for (auto &v : poly) {
                Q q = v * factor;
                s["coefficients"].push_back(q.get_str());
                num_bits = std::max(num_bits, bits(q.get_num()));
                den_bits = std::max(den_bits, bits(q.get_den()));
            }
            if (name == "log_partition" || name == "entropy_over_kB") {
                Z dim = 1;
                for (auto &atom : p.model.atoms)
                    dim *= atom.twice_spin + 1;
                s["log_offset"] = {{"argument", dim.get_str()}, {"multiplier", factor.get_str()}};
            }
        }
    }
    if (p.excitations)
        excitations(out, p, r, num_bits, den_bits);
    out["coefficient_bits"] = {{"numerator", num_bits}, {"denominator", den_bits}};
    return out;
}
} // namespace glc::exact
