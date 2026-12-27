#include "local_json.hpp"
#ifndef GLC_QUAD
#include "inverse_response.hpp"
#include "strong_coupling.hpp"
#include "nlce_json.hpp"
#endif
#include "glc/local_clusters.hpp"
#include "json_values.hpp"
#include "ground_moments_json.hpp"
#include "renyi_json.hpp"
#include "representations.hpp"
#include "static_json.hpp"
#include "symmetry_internal.hpp"
#include "symmetry_json.hpp"
#include "thermal_json.hpp"
#include <limits>
#include <numeric>
#include <set>
namespace glc {
namespace {
void need(bool ok, const std::string &why) {
    if (!ok)
        throw std::invalid_argument(why);
}
void keys(const json &o, std::initializer_list<std::string_view> allowed) {
    need(o.is_object(), "expected a JSON object");
    for (auto &[k, v] : o.items())
        need(std::find(allowed.begin(), allowed.end(), k) != allowed.end(),
             "unsupported local-system option: " + k);
}
int integer(const json &v) {
    need(v.is_number_integer() && v >= std::numeric_limits<int>::min() &&
             v <= std::numeric_limits<int>::max(),
         "expected an integer index or limit");
    return v.get<int>();
}
int option(const json &o, const std::string &name, int fallback) {
    return o.contains(name) ? integer(o.at(name)) : fallback;
}
Cell cell(const json &v) {
    need(v.is_array() && !v.empty() && v.size() <= 3, "delta must have 1 to 3 integers");
    Cell out{};
    for (int i = 0; i < int(v.size()); ++i)
        out[i] = integer(v[i]);
    return out;
}
Complex complex_value(const json &x) {
    if (x.is_number())
        return x.get<Real>();
    need(x.is_array() && x.size() == 2, "expected a real number or [re,im]");
    return {x[0].get<Real>(), x[1].get<Real>()};
}
Tensor exchange(const json &j) {
    if (j.is_number())
        return Tensor::Identity() * j.get<Real>();
    return tensor(j);
}
Atom spin(const json &s) {
    keys(s, {"kind", "position", "twice_spin", "g", "onsite", "field"});
    need(s.value("kind", "spin") == "spin", "expected a spin");
    Atom a;
    a.twice_spin = option(s, "twice_spin", 1);
    need(a.twice_spin >= 1 && a.twice_spin <= 100, "invalid twice_spin");
    if (s.contains("position"))
        a.position = vec(s.at("position"));
    if (s.contains("g"))
        a.g = tensor(s.at("g"));
    if (s.contains("onsite"))
        a.onsite = matrix(s.at("onsite"), a.twice_spin + 1);
    return a;
}
OperatorModel parse_local_model(const json &j, int max_d, bool compact=false,
                                bool keep_site_fields=false) {
    keys(j, {"name", "dimension", "lattice", "field", "mu_b", "sites", "products", "bonds"});
    OperatorModel m;
    m.dimension = option(j, "dimension", 1);
    if (j.contains("lattice"))
        m.lattice = tensor(j.at("lattice"));
    auto field = vec(j.value("field", json::array({0, 0, 0})));
    Real mu = j.value("mu_b", Real(1));
    need(max_d > 0 && j.at("sites").is_array() && field.allFinite() && std::isfinite(mu),
         "invalid local geometry");
    for (const auto &s : j.at("sites")) {
        auto kind = s.value("kind", "spin");
        LocalSystem system;
        if (kind == "local") {
            keys(s, {"kind", "position", "h0", "v", "operators", "offsets", "physical_spins"});
            need(field.isZero(0), "raw local systems must include the magnetic field in h0 instead "
                                  "of using model.field");
            int d = int(s.at("h0").size());
            need(d >= 2 && d <= max_d, "invalid local dimension or max_local_dimension exceeded");
            system.h0 = matrix(s.at("h0"), d);
            if (s.contains("v"))
                system.v = matrix(s.at("v"), d);
            if (s.contains("physical_spins"))
                system.physical_spins = integer(s.at("physical_spins"));
            if (s.contains("operators")) {
                need(s.at("operators").is_object(), "operators must be named matrices");
                for (auto &[name, v] : s.at("operators").items())
                    if(compact) system.packed.emplace(name,matrix(v,d));
                    else system.operators[name] = matrix(v, d);
            }
            if (s.contains("offsets"))
                for (auto &[name, v] : s.at("offsets").items())
                    system.offsets[name] = vec(v);
        } else {
            Block b;
            auto add = [&](const json &x) {
                Atom a = spin(x);
                if (x.contains("field")) {
                    if (keep_site_fields)
                        a.field = vec(x.at("field"));
                    else
                        override_site_field(a, vec(x.at("field")), field, mu);
                }
                b.spins.push_back(a);
            };
            if (kind == "spin") {
                add(s);
                b.spins.back().position.setZero();
            } else {
                need(kind == "block", "unknown local site kind " + kind);
                keys(s, {"kind", "position", "spins", "internal_bonds", "weak_bonds"});
                need(s.at("spins").is_array(), "block spins need an array");
                for (const auto &x : s.at("spins"))
                    add(x);
                auto bonds = [&](const char *key, std::vector<Bond> &list) {
                    if (!s.contains(key))
                        return;
                    need(s.at(key).is_array(), "block bonds need an array");
                    for (const auto &x : s.at(key)) {
                        keys(x, {"a", "b", "J"});
                        list.push_back(
                            {integer(x.at("a")), integer(x.at("b")), {}, exchange(x.at("J"))});
                    }
                };
                bonds("internal_bonds", b.internal_bonds);
                bonds("weak_bonds", b.weak_bonds);
            }
            system = b.compile(field, mu, max_d, compact);
        }
        if (s.contains("position"))
            system.position = vec(s.at("position"));
        m.sites.push_back(std::move(system));
    }
    std::set<std::tuple<int, int, int, int, Cell>> seen;
    std::set<std::string> ids;
    int id = 0;
    for (const auto &x : j.value("bonds", json::array())) {
        keys(x, {"id", "a", "b", "left_spin", "right_spin", "delta", "J"});
        int a = integer(x.at("a")), b = integer(x.at("b")), l = option(x, "left_spin", 0),
            r = option(x, "right_spin", 0);
        auto d = cell(x.at("delta"));
        auto label = x.value("id", "bond_" + std::to_string(id++));
        need(!label.empty() && ids.insert(label).second, "duplicate bond id");
        m.exchange(a, l, b, r, d, exchange(x.at("J")), label);
        need(seen.insert(std::min(std::tuple{a, l, b, r, d}, std::tuple{b, r, a, l, Cell{} - d}))
                 .second,
             "duplicate physical constituent bond");
    }
    for (const auto &x : j.value("products", json::array())) {
        keys(x, {"id", "a", "b", "delta", "left", "right", "coefficient"});
        m.products.push_back({integer(x.at("a")), integer(x.at("b")), cell(x.at("delta")),
                              x.at("left").get<std::string>(), x.at("right").get<std::string>(),
                              complex_value(x.at("coefficient")),
                              x.value("id", "product_" + std::to_string(id++))});
    }
    return m;
}
Vec3 location(const LocalSystem &s, const std::string &name) {
    return s.offsets.contains(name) ? s.position + s.offsets.at(name) : s.position;
}
LocalProbe probe(const json &q, const OperatorModel &m, Real mu) {
    LocalProbe out;
    auto kind = q.value("kind", "components");
    out.name = q.value("name", kind);
    auto add = [&](int a, Matrix op, Vec3 p, std::string id) {
        out.components.push_back({{{{{}, a}}, {{1, std::move(op), {}}}, {}}, p, id});
    };
    if (kind == "spin" || kind == "moment") {
        std::size_t count = 0;
        for (const auto &site : m.sites)
            count += site.spins.size();
        const auto spin = parse_spin_probe(q, count);
        std::size_t i = 0;
        for (int a = 0; a < int(m.sites.size()); ++a) {
            const auto &s = m.sites[a];
            need(!s.spins.empty(), "a spin or moment probe requires physical constituents");
            for (int l = 0; l < int(s.spins.size()); ++l) {
                auto &atom = s.spins[l];
                Vec3 d = spin.direction;
                if (kind == "moment")
                    d = mu * atom.g.transpose() * spin.direction;
                Matrix op = Matrix::Zero(s.dimension(), s.dimension());
                for (int k = 0; k < 3; k++)
                    if(d[k]!=0) {
                    auto spinop=s.named(LocalSystem::spin_name(l,k));
                    for(int j=0;j<spinop.cols();++j)
                        spinop.column(j,[&](int x,Complex z){op(x,j)+=d[k]*z;});
                }
                if (!spin.weights.empty())
                    op *= spin.weights[i];
                add(a, op, s.position + atom.position, "spin_" + std::to_string(i++));
            }
        }
    } else if (kind == "onsite") {
        keys(q, {"name", "kind", "matrices"});
        need(q.at("matrices").size() == m.sites.size(), "one onsite matrix per block required");
        for (int i = 0; i < int(m.sites.size()); ++i)
            add(i, matrix(q.at("matrices").at(i), m.sites[i].dimension()), m.sites[i].position,
                "onsite_" + std::to_string(i));
    } else {
        need(kind == "components", "expected a spin, moment, onsite or components probe");
        keys(q, {"name", "kind", "components"});
        for (const auto &x : q.at("components")) {
            if (x.contains("matrix")) {
                keys(x, {"a", "constituent", "matrix", "id"});
                int a = integer(x.at("a"));
                const auto &site = m.sites.at(a);
                auto id = x.value("id", "component_" + std::to_string(out.components.size()));
                if (!x.contains("constituent")) {
                    add(a, matrix(x.at("matrix"), site.dimension()), site.position, id);
                    continue;
                }
                int i = integer(x.at("constituent"));
                const auto &spin = site.spins.at(i);
                Model block;
                block.atoms = site.spins;
                std::vector<Site> members;
                for (int k = 0; k < int(block.atoms.size()); ++k)
                    members.push_back({{}, k});
                Basis basis(block, members, site.dimension());
                auto op = matrix(x.at("matrix"), spin.twice_spin + 1);
                add(a, embed(basis, {members[i]}, op), site.position + spin.position, id);
                continue;
            }
            keys(x, {"a", "b", "delta", "left", "right", "coefficient", "position", "id"});
            int a = integer(x.at("a"));
            auto &sa = m.sites.at(a);
            auto l = x.at("left").get<std::string>();
            auto A = sa.named(l);
            auto pos = location(sa, l);
            auto id = x.value("id", "component_" + std::to_string(out.components.size()));
            Real factor = x.value("coefficient", Real(1));
            if (x.contains("b")) {
                int b = integer(x.at("b"));
                auto &sb = m.sites.at(b);
                auto r = x.at("right").get<std::string>();
                auto B = sb.named(r);
                auto d = cell(x.at("delta"));
                pos += location(sb, r);
                for (int k = 0; k < 3; k++)
                    pos[k] += d[k];
                pos /= 2;
                if (x.contains("position"))
                    pos = vec(x.at("position"));
                if (a == b && d == Cell{})
                    add(a, factor * A.dense() * B.dense(), pos, id);
                else
                    out.components.push_back({{{{{}, a}, {d, b}}, {{factor, A, B}}, {}}, pos, id});
            } else {
                need(!x.contains("delta") && !x.contains("right"),
                     "probe product needs a second endpoint");
                if (x.contains("position"))
                    pos = vec(x.at("position"));
                out.components.push_back({{{{{},a}}, {{factor,A,{}}}, {}},pos,id});
            }
        }
    }
    return out;
}
json position(const Vec3 &p) {
    return {p[0], p[1], p[2]};
}
InternalSymmetry parse_internal(const json &option, const OperatorModel &m) {
    using Mode = InternalSymmetry::Mode;
    using Kind = InternalAction::Kind;
    if (option == "off")
        return {};
    if (option == "auto")
        return {Mode::automatic, {}};
    if (option == "su2")
        return {Mode::su2, {}};
    keys(option, {"generators", "method"});
    bool joint = option.contains("method");
    bool chars = joint && option.at("method") == "characters";
    need(!joint || chars || option.at("method") == "intertwiner",
         "unknown internal_symmetry method");
    need(option.contains("generators") && option.at("generators").is_array() &&
             !option.at("generators").empty(),
         "internal_symmetry expects auto, off or nonempty generators");
    InternalSymmetry result{chars   ? Mode::characters
                            : joint ? Mode::intertwiner
                                    : Mode::supplied,
                            {}};
    for (const auto &spec : option.at("generators")) {
        keys(spec, {"name", "local", "modulus"});
        need(spec.contains("local") && spec.at("local").is_array() &&
                 spec.at("local").size() == m.sites.size() && spec.contains("name") &&
                 spec.at("name").is_string(),
             "internal_symmetry needs a name and one local entry per compiled block");
        auto &g = result.generators.emplace_back();
        g.name = spec.at("name").get<std::string>();
        if (spec.contains("modulus")) {
            g.modulus = integer(spec.at("modulus"));
            need(g.modulus >= 2, "internal_symmetry modulus must be at least two");
        }
        for (const auto &entry : spec.at("local")) {
            keys(entry, {"identity", "constituent_map", "permutation", "charges", "U"});
            need(entry.size() == 1, "expected one internal_symmetry action");
            int d = m.sites[g.local.size()].dimension();
            auto &a = g.local.emplace_back();
            if (entry.contains("identity")) {
                need(entry.at("identity") == true, "expected identity=true");
            } else if (entry.contains("U")) {
                auto u = matrix(entry.at("U"), d);
                if (joint) {
                    a.kind = Kind::unitary;
                    a.unitary = std::move(u);
                    continue;
                }
                if (u.isIdentity(0))
                    continue;
                bool diagonal = true;
                for (int j = 0; j < d; ++j)
                    for (int i = 0; i < d; ++i)
                        if (i != j && u(i, j) != Complex{})
                            diagonal = false;
                if (diagonal) {
                    a.kind = Kind::charges;
                    need(!g.modulus || g.modulus == 4, "diagonal U requires modulus four");
                    g.modulus = 4;
                    for (int i = 0; i < d; ++i) {
                        auto z = u(i, i);
                        need(z == Complex(1) || z == Complex(0, 1) || z == Complex(-1) ||
                                 z == Complex(0, -1),
                             "internal_symmetry supports exact fourth-root phases or permutations");
                        a.values.push_back(z == Complex(1)      ? 0
                                           : z == Complex(0, 1) ? 1
                                           : z == Complex(-1)   ? 2
                                                                : 3);
                    }
                } else {
                    a.kind = Kind::permutation;
                    for (int j = 0; j < d; ++j) {
                        int row = -1;
                        for (int i = 0; i < d; ++i)
                            if (u(i, j) != Complex{}) {
                                need(u(i, j) == Complex(1) && row < 0,
                                     "internal_symmetry requires an exact permutation U");
                                row = i;
                            }
                        a.values.push_back(row);
                    }
                }
            } else {
                a.kind = entry.contains("charges")       ? Kind::charges
                         : entry.contains("permutation") ? Kind::permutation
                                                         : Kind::constituents;
                const auto &v = entry.begin().value();
                need(v.is_array(), "expected integer array for internal_symmetry");
                for (auto &n : v)
                    a.values.push_back(integer(n));
            }
        }
    }
    return result;
}

json internal_report(const CompiledModel &m, const LocalRequest &request) {
    using Mode = InternalSymmetry::Mode;
    auto mode = request.internal_symmetry.mode;
    json accepted = json::array();
    for (const auto &g : m.internal_sectors) {
        json local = json::array();
        using K = InternalAction::Kind;
        for (const auto &a : g.local) {
            if (a.kind == K::identity)
                local.push_back({{"identity", true}});
            else
                local.push_back({{a.kind == K::charges       ? "charges"
                                  : a.kind == K::permutation ? "permutation"
                                                             : "constituent_map",
                                  a.values}});
        }
        accepted.push_back({{"name", g.name},
                            {"modulus", g.modulus},
                            {"charges", g.charges},
                            {"local", local},
                            {"verification", "exact_support"}});
    }
    if (m.representations) {
        const auto &p = *m.representations;
        const bool automatic = mode == Mode::automatic;
        auto report = json{{"mode", automatic       ? "auto"
                                    : p.su2         ? "su2"
                                    : p.group_order ? "characters"
                                                    : "intertwiner"},
                           {"verification", p.su2           ? "scalar_spin_products"
                                            : p.group_order ? "exact_character_inner_product"
                                                            : "modular_rank"},
                           {"status", "verified"},
                           {"generators", automatic ? std::move(accepted) : json(p.generators)},
                           {"packet_of_level", p.packet_of},
                           {"rejected", m.rejected_internal}};
        if (p.group_order)
            report["group_order"] = p.group_order;
        if (p.su2) {
            std::vector<std::vector<int>> spin;
            for (auto &blocks : p.packets) {
                auto &values = spin.emplace_back();
                for (auto &q : blocks)
                    values.push_back(q.twice_j);
            }
            report["packet_twice_spin"] = spin;
        }
        return report;
    }
    auto status = mode == Mode::off                 ? "off"
                  : !request.limits.selection_rules ? "disabled"
                  : !accepted.empty()               ? "verified"
                  : !m.rejected_internal.empty()    ? "no_generator"
                                                    : "unneeded";
    return {{"mode", mode == Mode::supplied    ? "explicit"
                     : mode == Mode::automatic ? "auto"
                                               : "off"},
            {"status", status},
            {"generators", accepted},
            {"rejected", m.rejected_internal}};
}
} // namespace

FrequencyResult local_frequency_moments(const json &input, int n, std::size_t bytes, Progress progress) {
    auto &j = input.at("model");
    auto limits = input.value("limits", json::object());
    auto m = compile_local(parse_local_model(j, option(limits, "max_local_dimension", 4096)), {}, true);
    std::vector<LocalProbe> probes;
    for (const auto &q : input.at("frequency_moments").at("probes"))
        probes.push_back(probe(q, m.model, j.value("mu_b", Real(1))));
    return frequency_moments(m, n, probes, bytes, std::move(progress));
}

#ifndef GLC_QUAD
Json strong_coupling_json(const Json &input, int override_order, Progress progress,
                          const char *version) {
    keys(input, {"model", "expansion", "limits", "observable"});
    const auto &e = input.at("expansion");
    keys(e, {"kind", "order", "arithmetic", "algorithm", "betas", "temperatures"});
    strong::Request r;
    r.order = override_order < 0 ? option(e, "order", -1) : override_order;
    need(r.order >= 0 && r.order <= 10, "strong_coupling requires order 0..10");
    need(e.value("arithmetic", "floating") == "floating",
         "strong_coupling requires floating arithmetic");
    auto method = e.value("algorithm", "auto");
    need(method == "auto" || method == "paths" || method == "dense" || method == "zeeman",
         "strong_coupling requires auto, paths, dense or zeeman");
    r.dense = method == "dense";
    auto l = input.value("limits", json::object());
    keys(l, {"max_states", "max_clusters", "max_local_dimension", "max_local_workspace_bytes",
             "max_support_workspace_bytes", "threads", "local_graphs", "selection_rules",
             "thermal_scalar_sources", "thermal_bridge_responses", "thermal_two_cuts",
             "thermal_dense_supports", "thermal_time_reversal", "thermal_compact_corrections"});
    auto &limits = r.limits;
    int d = option(l, "max_local_dimension", 4096),
        count = option(l, "max_clusters", int(limits.max_clusters));
    need(d > 0 && count > 0, "expected positive local dimension and cluster limits");
    limits.max_clusters = count;
    if (l.contains("max_states")) {
        int m = integer(l.at("max_states"));
        need(m > 0, "expected positive max_states");
        limits.max_states = m;
    }
    auto budget = [&](const char *key, std::size_t &limit) {
        if (!l.contains(key))
            return;
        const auto &v = l.at(key);
        need(v.is_number_integer() && v > 0 && v <= std::numeric_limits<std::size_t>::max(),
             std::string(key) + " must be a positive integer");
        limit = v.get<std::size_t>();
    };
    budget("max_local_workspace_bytes", limits.max_dense_workspace_bytes);
    budget("max_support_workspace_bytes", limits.max_support_workspace_bytes);
    limits.threads = option(l, "threads", 1);
    need(limits.threads > 0 && limits.threads <= 256, "threads must be in [1,256]");
    limits.high_field_graphs = l.value("local_graphs", true);
    limits.selection_rules = l.value("selection_rules", true);
    limits.thermal_scalar_sources = l.value("thermal_scalar_sources", true);
    limits.thermal_bridge_responses = l.value("thermal_bridge_responses", true);
    auto mode = [&](const char *key) {
        if (!l.contains(key) || l.at(key) == "auto" || l.at(key) == true)
            return strong::Mode::Auto;
        if (l.at(key) == false || l.at(key) == "off")
            return strong::Mode::Off;
        need(l.at(key) == "force", std::string(key) + " expects auto, off or force");
        need(!r.dense, std::string(key) + " requires a path or Zeeman trace");
        return strong::Mode::Force;
    };
    r.time_reversal = l.value("thermal_time_reversal", true);
    r.compact_corrections = l.value("thermal_compact_corrections", true);
    r.two_cuts = mode("thermal_two_cuts");
    r.dense_supports = mode("thermal_dense_supports");
    need(r.two_cuts != strong::Mode::Force || r.dense_supports != strong::Mode::Force,
         "cannot force both thermal trace optimizations on the same support");
    const bool by_t = e.contains("temperatures");
    need(by_t != e.contains("betas"), "specify temperatures or betas");
    const auto &points = e.at(by_t ? "temperatures" : "betas");
    need(points.is_array() && !points.empty(), "expected nonempty temperature grid");
    std::map<Real, int> ids;
    std::vector<int> indices;
    json betas = json::array(), temps = json::array();
    for (auto &x : points) {
        need(x.is_number() && x >= 0 && (!by_t || x > 0), "expected finite T > 0 or beta >= 0");
        Real b = x.get<Real>();
        if (by_t)
            b = 1 / b;
        need(std::isfinite(b) && std::isfinite(double(b)) && (!b || std::isfinite(double(1 / b))),
             "temperature outside representable range");
        auto [it, fresh] = ids.try_emplace(b, int(r.betas.size()));
        if (fresh)
            r.betas.push_back(b);
        indices.push_back(it->second);
        betas.push_back(b);
        temps.push_back(b ? json(1 / b) : json(nullptr));
    }
    need(indices.size() <= limits.max_support_workspace_bytes / ((r.order + 1) * 8 * sizeof(json)),
         "output grid exceeds max_support_workspace_bytes");
    auto &model = input.at("model");
    // Keep site field overrides separate from arbitrary onsite matrices for
    // the structural test. Only the spin builder can certify the ladder.
    auto kind = input.contains("observable") ? input.at("observable").value("kind", "components")
                                              : "spin";
    const bool candidate = (method == "auto" || method == "zeeman") &&
                           (kind == "spin" || kind == "moment") &&
                           (!model.contains("products") || model.at("products").empty());
    auto m = parse_local_model(model, d, false, candidate);
    const bool eligible = candidate && strong::zeeman_sites(m);
    if (method == "auto")
        method = eligible ? "zeeman" : "paths";
    need(method != "zeeman" || eligible,
         "zeeman requires one physical spin per block, pure spin fields, bilinear exchange "
         "bonds and an optional spin or moment source");
    // Only explicit site fields use a different representation in the
    // general solver. Avoid rebuilding arbitrary large blocks on fallback.
    if (candidate && !eligible && std::any_of(m.sites.begin(), m.sites.end(), [](const auto &s) {
            return std::any_of(s.spins.begin(), s.spins.end(),
                               [](const auto &a) { return a.field.has_value(); });
        }))
        m = parse_local_model(model, d);
    if (input.contains("observable")) {
        r.source = probe(input.at("observable"), m, model.value("mu_b", Real(1)));
        need(!r.source->components.empty(), "expected nonempty source");
    }
    // Preserve the original source for the precision guard. Small entries
    // created by rotation alone do not imply a weak input component.
    if (eligible)
        r.zeeman_gaps = strong::zeeman_reference(m);
    auto result = strong::solve(std::move(m), r, std::move(progress));
    json rows = json::object(), stats = json::array();
    for (auto &s : result.stats)
        stats.push_back({{"placements", s.placements},
                         {"graphs", s.graphs},
                         {"skipped", s.skipped},
                         {"bridge_splits", s.splits},
                         {"bridge_monomials", s.factored},
                         {"bridge_retries", s.bridge_retries},
                         {"double_cuts", s.double_cuts},
                         {"loop_cuts", s.loop_cuts},
                         {"cut_hits", s.cut_hits},
                         {"arc_pairs", s.arc_pairs},
                         {"cut_skips", s.cut_skips},
                         {"coefficient_bytes", s.coefficient_bytes},
                         {"cut_work_skips", s.cut_work_skips},
                         {"cut_channel_skips", s.cut_channel_skips},
                         {"cut_memory_skips", s.cut_memory_skips},
                         {"max_cut_channels", s.max_cut_channels},
                         {"max_input_factors", s.max_input_factors},
                         {"compact_links", s.compact_links},
                         {"certified_links", s.certified_links},
                         {"matrix_unit_links", s.matrix_unit_links},
                         {"factor_mismatches", s.factor_mismatches},
                         {"corrected_links", s.corrected_links},
                         {"max_corrected_channels", s.max_corrected_channels},
                         {"dense_supports", s.dense_supports},
                         {"words", s.words},
                         {"closed_paths", s.paths},
                         {"ladder_paths", s.ladder_paths},
                         {"spin_traces", s.spin_traces},
                         {"fragment_cache_hits", s.hits},
                         {"max_live_entries", s.high_water},
                         {"serial_retries", s.retries},
                         {"interval_tables", s.tables},
                         {"workspace_bytes", s.memory},
                         {"max_dimension", s.dimension},
                         {"forbidden_residual", s.forbidden}});
    for (int n = 0; n <= r.order; ++n) {
        json row = json::object();
        for (int j : indices) {
            auto x = result.pressure[n][j];
            Real b = r.betas[j];
            auto put = [&](const char *name, Real v) {
                if (!std::isfinite(double(v)))
                    throw std::overflow_error("nonfinite strong coupling coefficient");
                row[name].push_back(v);
            };
            put("log_partition", x.v);
            if (b)
                put("free_energy", -x.v / b);
            else
                row["free_energy"].push_back(nullptr);
            put("energy", -x.b);
            put("entropy", x.v - b * x.b);
            put("heat_capacity", b * b * x.bb);
            if (r.source) {
                put("expectation", b ? x.s / b : (n ? 0 : result.infinite_mean));
                put("susceptibility", b ? x.ss / b : 0);
            }
        }
        for (auto &[name, v] : row.items())
            rows[name].push_back(std::move(v));
    }
    return json{{"backend", "strong_coupling"},
                {"experimental", "strong_coupling_v1"},
                {"version", version},
                {"arithmetic", "floating"},
                {"algorithm", method},
                {"input", input},
                {"order", r.order},
                {"variable", "lambda"},
                {"normalization", "cell"},
                {"convention", "H0 + lambda V - s Q"},
                {"temperatures", temps},
                {"betas", betas},
                {"unique_betas", r.betas.size()},
                {"spins_per_cell", result.spins ? json(*result.spins) : json(nullptr)},
                {"conserved_source", result.conserved},
                {"odd_bridges", result.bridges},
                {"antiunitary_bridges", result.antiunitary},
                {"worker_threads", result.workers},
                {"supports", stats},
                {"coefficients", rows},
                {"elapsed_seconds",
                 {{"preparation", result.preparation},
                  {"traces", result.traces},
                  {"subtraction", result.subtraction}}}};
}

OperatorModel nlce_model(const json &j, int max_dim) {
    return parse_local_model(j, max_dim, true);
}
LocalProbe nlce_probe(const json &q, const OperatorModel &m, Real mu) {
    return probe(q, m, mu);
}
#endif

bool is_local_model(const json &j) {
    if (j.contains("products"))
        return true;
    for (const auto &s : j.at("sites"))
        if (s.contains("kind") || s.contains("h0") || s.contains("operators") ||
            s.contains("spins"))
            return true;
    for (const auto &b : j.value("bonds", json::array()))
        if (b.contains("left_spin") || b.contains("right_spin"))
            return true;
    return false;
}
Model local_geometry(const json &saved) {
    Model m;
    auto &model = saved.at("input").at("model");
    auto &frames = saved.at("local_frames");
    need(saved.at("local_schema") == 1 && frames.is_array() &&
             frames.size() == model.at("sites").size() && !frames.empty(),
         "invalid saved local model");
    m.dimension = option(model, "dimension", 1);
    need(m.dimension >= 1 && m.dimension <= 3 && model.at("sites").is_array() &&
             saved.at("blocks_per_cell") == frames.size(),
         "invalid saved block geometry");
    std::optional<std::int64_t> spins = 0;
    for (const auto &s : model.at("sites")) {
        auto &frame = frames.at(m.atoms.size());
        auto &a = m.atoms.emplace_back();
        if (s.contains("position"))
            a.position = vec(s.at("position"));
        int d = integer(frame.at("dimension"));
        need(d >= 2 && frame.at("levels").is_array() && int(frame.at("levels").size()) == d &&
                 frame.at("retained").is_array() && frame.at("rotation").is_array() &&
                 int(frame.at("rotation").size()) == d,
             "invalid saved local frame size");
        int previous = 0;
        for (const auto &level : frame.at("retained")) {
            int value = integer(level);
            need(value > previous && value < d, "invalid saved retained levels");
            previous = value;
        }
        for (const auto &x : frame.at("levels"))
            need(x.is_number() && std::isfinite(x.get<Real>()), "invalid saved local energy");
        for (const auto &row : frame.at("rotation")) {
            need(row.is_array() && int(row.size()) == d, "invalid saved rotation dimensions");
            Real norm = 0;
            for (const auto &z : row)
                norm += std::norm(complex_value(z));
            need(std::abs(norm - 1) < 1e-10L, "invalid saved rotation norm");
        }
        auto kind = s.value("kind", "spin");
        if (kind == "local") {
            need(s.at("h0").is_array() && int(s.at("h0").size()) == d,
                 "saved local dimension mismatch");
            if (!s.contains("physical_spins"))
                spins.reset();
            else {
                int n = integer(s.at("physical_spins"));
                need(n > 0, "invalid saved local spin count");
                if (spins)
                    *spins += n;
            }
        } else {
            int dimension = 1;
            auto add = [&](const json &atom) {
                int t = option(atom, "twice_spin", 1);
                need(t >= 1 && t <= 100 && dimension <= d / (t + 1),
                     "invalid saved spin dimension");
                dimension *= t + 1;
                if (spins)
                    ++*spins;
            };
            if (kind == "spin")
                add(s);
            else {
                need(kind == "block" && s.at("spins").is_array(), "invalid saved block");
                for (const auto &atom : s.at("spins"))
                    add(atom);
            }
            need(dimension == d, "saved block dimension mismatch");
        }
    }
    const auto &physical = saved.at("physical_spins_per_cell");
    need(spins ? *spins == integer(physical) && *spins == integer(saved.at("sites_per_cell"))
               : physical.is_null(),
         "invalid saved physical normalization");
    return m;
}
json run_local_json(const json &input, int override_order, Progress progress,
                    const std::string &version, bool inspect, bool covariance_only, bool coupled,
                    bool inspect_internal) {
    check_thermal_request(input);
    keys(input, {"model", "expansion", "limits", "observable", "observables", "susceptibilities",
                 "spatial_susceptibilities", "dynamics", "symmetry", "static_response",
                 "static_structure", "thermal_frequency_moments", "quantum_fisher_information",
                 "experimental", "ground_frequency_moments", "renyi_entropy"});
    const auto &e = input.at("expansion");
    auto kind = e.at("kind").get<std::string>();
    need(kind == "local_product" || kind == "high_temperature",
         "local systems require local_product or high_temperature");
    keys(e, {"kind", "arithmetic", "order", "field_order", "algorithm", "excitations", "excitation_levels",
             "evaluate_at", "momenta", "two_particle", "internal_symmetry"});
    const bool graphs = e.value("algorithm", "clusters") == "abstract_graphs";
    const bool inverse = e.value("algorithm", "clusters") == "inverse_response" ||
                         (graphs && input.contains("static_response") &&
                          input.at("static_response").value("gap", false));
    if (graphs)
        need(kind == "local_product" && !coupled && !inspect && !inspect_internal &&
                 !covariance_only && !input.contains("renyi_entropy"),
             "abstract_graphs requires local_product without entropy or inspection");
    need(e.value("arithmetic", "floating") == "floating" &&
             (graphs || inverse || e.value("algorithm", "clusters") == "clusters"),
         "local systems require floating arithmetic and clusters");
    int n = override_order < 0 ? option(e, "order", 4) : override_order;
    need(n >= 0 && n <= 32, "invalid local order");
    auto l = input.value("limits", json::object());
    keys(l, {"max_states",
             "max_support_workspace_bytes",
             "max_clusters",
             "worker_batch_size",
             "threads",
             "max_local_dimension",
             "max_local_workspace_bytes",
             "compact_states",
             "reference_certificate",
             "selection_rules",
             "kernel_cache_bytes",
             "reuse_response",
             "require_vacuum_bridge",
             "conserved_onsite",
             "endpoint_symmetry",
             "local_graphs",
             "split_components",
             "pair_reduction",
             "occupation_bound",
             "sparse_waves",
             "wave_storage",
             "matrix_free_vacuum",
             "thermal_half_powers",
             "thermal_orbits",
             "thermal_defer_sources",
             "thermal_profile",
             "thermal_parallel_prepare",
             "thermal_connected_subsets",
             "thermal_compensated_sums",
             "thermal_exact_zeros",
             "thermal_order_bound_zeros",
             "parallel_enumeration"});
    auto &j = input.at("model");
    auto m = parse_local_model(j, option(l, "max_local_dimension", 4096));
    LocalRequest request;
    request.thermal = kind == "high_temperature";
    request.thermal_pairs = thermal_pairs(input);
    request.field_order = e.value("field_order", std::size_t{2});
    if (e.contains("field_order"))
        need(request.field_order <= std::size_t(n), "field_order exceeds thermal order");
    if (e.contains("internal_symmetry")) {
        need(!request.thermal && !coupled, "internal_symmetry requires ordinary local_product");
        request.internal_symmetry = parse_internal(e.at("internal_symmetry"), m);
    }
    request.pairs = e.value("two_particle", false);
    request.excitations = e.value("excitations", e.contains("excitation_levels") ||
                                                     input.contains("dynamics") || request.pairs);
    need(request.excitations ||
             (!e.contains("excitation_levels") && !input.contains("dynamics") && !request.pairs),
         "excitations=false conflicts with the requested sectors");
    if (e.contains("excitation_levels")) {
        auto &levels = e.at("excitation_levels");
        if (levels == "all") {
            for (const auto &s : m.sites) {
                auto &v = request.levels.levels.emplace_back(s.dimension() - 1);
                std::iota(v.begin(), v.end(), 1);
            }
        } else if (levels != "lowest_multiplet") {
            need(levels.is_array() && levels.size() == m.sites.size(),
                 "excitation_levels needs one array per site");
            for (const auto &row : levels) {
                need(row.is_array(), "invalid excitation level list");
                auto &v = request.levels.levels.emplace_back();
                for (auto &i : row)
                    v.push_back(integer(i));
            }
        }
    }
    auto &limits = request.limits;
    limits.abstract_graphs = graphs;
    if (l.contains("pair_reduction") && (!graphs || !request.pairs))
        throw std::invalid_argument("pair_reduction requires abstract_graphs and two_particle");
    limits.pair_reduction = l.value("pair_reduction", true);
    if (l.contains("occupation_bound")) {
        const auto &mode = l.at("occupation_bound");
        need(kind == "local_product" && request.excitations && !coupled && !inverse &&
                 !input.contains("ground_frequency_moments") && !input.contains("renyi_entropy"),
             "occupation_bound requires local_product excitations");
        need(mode == "auto" || mode.is_boolean(), "occupation_bound must be auto, true or false");
        if (mode.is_boolean())
            request.occupation_bound = mode.get<bool>();
    }
    if (l.contains("max_states")) {
        int states = integer(l.at("max_states"));
        need(states > 0, "max_states must be a positive integer");
        limits.max_states = states;
    }
    int clusters = option(l, "max_clusters", int(limits.max_clusters)),
        batch = option(l, "worker_batch_size", 0);
    need(clusters > 0 && batch >= 0, "invalid local cluster or batch limit");
    limits.max_clusters = clusters;
    limits.worker_batch_size = batch;
    limits.selection_rules = l.value("selection_rules", true);
    limits.parallel_enumeration = l.value("parallel_enumeration", true);
    limits.thermal_defer_sources = l.value("thermal_defer_sources", true);
    limits.thermal_profile = l.value("thermal_profile", false);
    limits.thermal_parallel_prepare = l.value("thermal_parallel_prepare", true);
    limits.thermal_connected_subsets = l.value("thermal_connected_subsets", true);
    limits.thermal_compensated_sums = l.value("thermal_compensated_sums", true);
    limits.thermal_exact_zeros = l.value("thermal_exact_zeros", true);
    limits.thermal_order_bound_zeros = l.value("thermal_order_bound_zeros", true);
    limits.thermal_half_powers = l.value("thermal_half_powers", true);
    limits.thermal_orbits = l.value("thermal_orbits", true);
    request.split_components = l.value("split_components", true);
    limits.sector_blocks = request.split_components;
    if (l.contains("matrix_free_vacuum")) {
        need(l.at("matrix_free_vacuum").is_boolean(), "matrix_free_vacuum must be boolean");
        request.matrix_free_vacuum = l.at("matrix_free_vacuum").get<bool>();
    }
    need(!l.contains("sparse_waves") || !l.contains("wave_storage"),
         "use only one of wave_storage and sparse_waves");
    if (l.contains("sparse_waves")) {
        need(l.at("sparse_waves").is_boolean(), "sparse_waves must be boolean");
        request.sparse_waves = l.at("sparse_waves").get<bool>();
    }
    if (l.contains("wave_storage")) {
        const auto &mode = l.at("wave_storage");
        need(mode == "auto" || mode == "dense" || mode == "sparse",
             "wave_storage must be auto, dense or sparse");
        if (mode == "dense")
            request.wave_storage = WaveStorage::dense;
        if (mode == "sparse")
            request.wave_storage = WaveStorage::sparse;
    }
    auto storage = request.storage_mode();
    request.require_vacuum_bridge = l.value("require_vacuum_bridge", false);
    request.conserved_onsite = l.value("conserved_onsite", true);
    request.endpoint_symmetry = l.value("endpoint_symmetry", true);
    limits.high_field_graphs = l.value("local_graphs", true);
    if (l.contains("kernel_cache_bytes")) {
        auto &v = l.at("kernel_cache_bytes");
        need(v.is_number_integer() && v >= 0, "invalid graph cache budget");
        limits.kernel_cache_bytes = v.get<std::size_t>();
    }
    limits.reuse_response = l.value("reuse_response", true);
    limits.compact_states = l.value("compact_states", true);
    limits.reference_certificate = l.value("reference_certificate", true);
    limits.threads = option(l, "threads", 1);
    if (l.contains("max_support_workspace_bytes")) {
        const auto &v = l.at("max_support_workspace_bytes");
        if (!v.is_number_integer() || v <= 0)
            throw std::invalid_argument("max_support_workspace_bytes must be a positive integer");
        limits.max_support_workspace_bytes = v.get<std::size_t>();
    }
    if (l.contains("max_local_workspace_bytes")) {
        auto &v = l.at("max_local_workspace_bytes");
        need(v.is_number_integer() && v > 0, "invalid workspace budget");
        request.max_local_workspace_bytes = v.get<std::size_t>();
        limits.max_dense_workspace_bytes = request.max_local_workspace_bytes;
    }
    if (input.contains("observable"))
        request.observable = probe(input.at("observable"), m, j.value("mu_b", Real(1)));
    if (input.contains("observables"))
        for (const auto &q : input.at("observables")) {
            auto op = probe(q, m, j.value("mu_b", Real(1)));
            need(!op.components.empty(), "thermal observable needs at least one component");
            request.thermal_observables.push_back(std::move(op));
        }
    if (input.contains("dynamics")) {
        keys(input.at("dynamics"), {"probes"});
        for (auto &q : input.at("dynamics").at("probes"))
            request.probes.push_back(probe(q, m, j.value("mu_b", Real(1))));
        need(!request.probes.empty(), "dynamics needs a local probe");
    }
    json reports;
    if (inverse) {
#ifdef GLC_QUAD
        throw std::invalid_argument("inverse_response requires floating arithmetic");
#else
        need(
            kind == "local_product" && !inspect && !inspect_internal && !covariance_only &&
                !coupled && input.contains("static_response") && !request.excitations,
            "inverse_response requires local_product with a static field and no excitation sector");
        keys(input, {"model", "expansion", "limits", "symmetry", "static_response"});
        keys(e, {"kind", "algorithm", "order", "arithmetic"});
        keys(l, {"max_states", "max_local_dimension", "max_clusters", "threads",
                 "max_support_workspace_bytes", "max_local_workspace_bytes", "selection_rules",
                 "parallel_enumeration", "local_graphs"});
        if (input.contains("symmetry")) {
            keys(input.at("symmetry"), {"enabled"});
            need(!input.at("symmetry").value("enabled", false),
                 "inverse_response uses graph reuse, omit spatial symmetry");
        }
        need(m.sites.size() == 1, "inverse_response requires one block per translation cell");
        need(m.sites.front().dimension() <= 16,
             "inverse_response supports at most 16 local levels");
        json fields = input;
        auto &field = fields.at("static_response");
        need(field.is_object() && field.value("kind", "field") == "field" &&
                 (!field.contains("gap") || field.at("gap").is_boolean()),
             "inverse_response requires kind=field with an optional boolean gap");
        need(!field.contains("method") || field.at("method") == "auto",
             "inverse_response does not accept an explicit static response method");
        const bool pole = field.value("gap", false);
        field.erase("gap");
        auto cm =
            compile_local(std::move(m), {}, false, false, {}, 0, limits.support_bytes_per_worker());
        json out = {{"schema_version", 1},
                    {"software_version", version},
                    {"computed_order", n},
                    {"local_schema", 1},
                    {"backend", kind},
                    {"algorithm", graphs ? "abstract_graphs" : "inverse_response"},
                    {"model", j.value("name", "local_model")},
                    {"blocks_per_cell", cm.frames.size()},
                    {"input", input}};
        run_static_json<LocalProbe>(
            out, fields, limits, cm.physical_spins,
            [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); },
            [&](const StaticRequest<LocalProbe> &req) {
                auto result = local_detail::inverse_response(cm, n, req, pole, progress);
                out["cluster_count"] = result.supports;
                if (graphs)
                    out["abstract_graphs"] = {
                        {"topologies", result.topologies},
                        {"embeddings", result.supports},
                        {"subtractions", result.response.abstract_subtractions}};
                out["inverse_response"] = {{"topologies", result.topologies},
                                           {"support_workspace_estimate", result.support_bytes},
                                           {"bridge_pruning", limits.selection_rules && n > 1},
                                           {"local_graphs", limits.high_field_graphs},
                                           {"gap", pole}};
                auto &series = out["series"];
                series["energy_per_cell"] =
                    encode_series(result.energy, "lambda", "per translation cell");
                out["physical_spins_per_cell"] = nullptr;
                if (cm.physical_spins) {
                    out["sites_per_cell"] = out["physical_spins_per_cell"] = *cm.physical_spins;
                    series["energy_per_site"] =
                        encode_series((Real(1) / *cm.physical_spins) * result.energy, "lambda",
                                      "per physical spin");
                }
                if (pole)
                    series["response_gap"] =
                        encode_series(result.gap, "lambda", "excitation energy");
                return std::move(result.response);
            });
        return out;
#endif
    }
    if (inspect_internal) {
        need(!request.thermal && !coupled, "internal_symmetry requires ordinary local_product");
        auto cm = compile_local(
            std::move(m), request.levels, false, limits.selection_rules, request.internal_symmetry,
            request.pairs ? 2 : int(request.excitations || !request.probes.empty()),
            limits.support_bytes_per_worker());
        return internal_report(cm, request);
    }
    parse_symmetry(input, limits, reports, inspect);
    if (input.contains("renyi_entropy")) {
        if (inspect || inspect_internal || coupled || covariance_only || n > 22)
            throw std::invalid_argument("incompatible experimental Renyi request");
        auto req = experimental::parse_renyi(input);
        auto cm = compile_local(std::move(m), {}, false, limits.selection_rules,
                                request.internal_symmetry, 0, limits.support_bytes_per_worker());
        json out = {{"schema_version", 1}, {"software_version", version},
                    {"computed_order", n}, {"local_schema", 1}, {"backend", kind},
                    {"algorithm", "clusters"}, {"input", input}};
        auto r = experimental::renyi_entropy(cm, n, req, limits, progress);
        return experimental::renyi_output(std::move(out), req, r);
    }
    if (input.contains("ground_frequency_moments")) {
        if (inspect || inspect_internal || coupled || covariance_only)
            throw std::invalid_argument("incompatible experimental moment measurement");
        experimental::check_moment_request(input);
        const auto &section = input.at("ground_frequency_moments");
        auto cm = compile_local(std::move(m), {}, false, limits.selection_rules,
                                request.internal_symmetry, 0, limits.support_bytes_per_worker());
        std::vector<LocalProbe> operators;
        for (const auto &q : section.at("probes"))
            operators.push_back(probe(q, cm.model, j.value("mu_b", Real(1))));
        json out = {{"schema_version", 1}, {"software_version", version},
                    {"computed_order", n}, {"local_schema", 1},
                    {"backend", kind},     {"algorithm", graphs ? "abstract_graphs" : "clusters"},
                    {"input", input}};
        if (cm.physical_spins)
            out["sites_per_cell"] = *cm.physical_spins;
        return experimental::moment_output(std::move(out), experimental::ground_moments(
            cm, n, operators, section.at("powers").get<std::vector<int>>(), limits, progress));
    }
    auto equal_time = [&](json &out, const CompiledModel &cm) {
        run_static_json<LocalProbe>(
            out, input, limits, cm.physical_spins,
            [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); },
            [&](const StaticRequest<LocalProbe> &req) {
                return thermal_covariance(cm, n, req, progress);
            });
    };
    if (covariance_only) {
        json out;
        auto cm = compile_local(std::move(m), {}, true, limits.selection_rules);
        equal_time(out, cm);
        return out;
    }
    if (inspect && !request.thermal_observables.empty()) {
        local_expansion(std::move(m), n, request);
        return inspection(reports);
    }
    if (inspect) {
        auto cm =
            compile_local(std::move(m), request.levels, request.thermal, limits.selection_rules,
                          request.coupled ? InternalSymmetry{} : request.internal_symmetry,
                          request.pairs ? 2 : int(request.excitations || !request.probes.empty()),
                          limits.support_bytes_per_worker());
        symmetry_detail::local_plan(cm, request);
        json scratch;
        run_static_json<LocalProbe>(
            scratch, input, limits, cm.physical_spins,
            [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); },
            [&](const StaticRequest<LocalProbe> &req) {
                return request.thermal ? thermal_covariance(cm, n, req) : static_response(cm, n, req);
            });
        return inspection(reports);
    }
    if (coupled) {
        need(!limits.use_symmetry && request.pairs && !request.thermal && !request.observable &&
                 storage != WaveStorage::sparse,
             "coupled local calculation requires floating local_product, translations and dense "
             "waves");
        request.coupled = true;
        storage = WaveStorage::dense;
        request.wave_storage = WaveStorage::dense;
        request.split_components = false;
        limits.compact_states = false;
        limits.high_field_graphs = false;
    }
    auto result = local_expansion(std::move(m), n, request, progress);
    auto &cm = result.compiled;
    auto &r = result.ground;
    json out = {{"schema_version", 1},
                {"local_schema", 1},
                {"software_version", version},
                {"input", input},
                {"model", j.value("name", "local_model")},
                {"backend", kind},
                {"algorithm", graphs ? "abstract_graphs" : "clusters"},
                {"computed_order", n},
                {"blocks_per_cell", cm.frames.size()},
                {"cluster_count", r.clusters},
                {"pruned_bridge_clusters", result.pruned_bridges},
                {"pruned_endpoint_clusters", result.pruned_endpoint_clusters},
                {"rejected_bridge_extensions", result.rejected_extensions},
                {"max_invariant_components", result.max_components},
                {"response_clusters", r.response_clusters},
                {"response_solves", r.response_solves},
                {"local_graphs", limits.high_field_graphs},
                {"wave_storage", storage == WaveStorage::automatic ? "auto"
                                 : storage == WaveStorage::sparse  ? "sparse"
                                                                   : "dense"},
                {"sparse_waves", result.sparse_wave_solves != 0},
                {"matrix_free_vacuum_solves", result.matrix_free_vacuum_solves},
                {"dense_wave_solves", result.dense_wave_solves},
                {"sparse_wave_solves", result.sparse_wave_solves},
                {"wave_workspace_switches", result.workspace_switches},
                {"graph_reuse",
                 {{"hits", r.cache.hits},
                  {"finite_solves", r.cache.misses},
                  {"peak_entries", r.cache.entries},
                  {"peak_key_bytes", r.cache.bytes}}},
                {"enumeration", encode_enumeration(r.enumeration)},
                {"phase_seconds", r.phase_seconds},
                {"largest_cluster_states", r.largest_cluster_states},
                {"compact_solves", result.compact},
                {"full_solves", result.exhaustive},
                {"energy_sum_certificates", result.energy_sum_certificates},
                {"removed_source_rows", result.removed_source_rows},
                {"worker_threads", r.worker_threads},
                {"largest_dense_workspace_estimate", result.peak_workspace},
                {"peak_batch_dense_workspace_estimate", result.peak_batch_workspace},
                {"vacuum_bridge_bound", result.vacuum_bridge},
                {"max_support_order", result.support_limit},
                {"forbidden_weight_residual", r.forbidden_weight_residual},
                {"series", json::object()},
                {"local_frames", json::array()},
                {"coefficient_convention",
                 "coefficient[n] multiplies variable^n; ordinary Taylor coefficients"}};
    if (cm.physical_spins)
        out["sites_per_cell"] = out["physical_spins_per_cell"] = *cm.physical_spins;
    else
        out["physical_spins_per_cell"] = nullptr;
    for (std::size_t a = 0; a < cm.frames.size(); ++a) {
        auto &f = cm.frames[a];
        json levels = json::array();
        for (auto z : f.energies)
            levels.push_back(z.real());
        out["local_frames"].push_back({{"dimension", f.energies.size()},
                                       {"levels", levels},
                                       {"total_spin", f.total_spin},
                                       {"magnetic_number", f.magnetic_number},
                                       {"retained", f.retained},
                                       {"rotation", encode_matrix(f.rotation)}});
        auto &frame = out["local_frames"].back();
        if (!f.twice_m.empty() || !f.magnetic_number.empty())
            frame["quantization_axis"] = {f.quantization_axis[0], f.quantization_axis[1],
                                          f.quantization_axis[2]};
        if (!f.twice_m.empty())
            for (int m : f.twice_m)
                frame["magnetic_number"].push_back(Real(0.5) * m);
        if (!f.coupled_spins.empty())
            for (const auto &path : f.coupled_spins) {
                frame["total_spin"].push_back(Real(0.5) * path.back());
                json labels = json::array();
                for (int t : path)
                    labels.push_back(t < 0 ? json(nullptr) : json(Real(0.5) * t));
                frame["coupled_spins"].push_back(std::move(labels));
            }
        if (!f.parity.empty())
            frame["parity"] = f.parity;
        for (const auto &g : f.involutions)
            frame["involutions"][g.name] = g.signs;
    }
    if (!request.thermal && !coupled) {
        auto &report = out["internal_symmetry"];
        report = internal_report(cm, request);
        report["charge_certificates"] = result.charge_certificates;
        report["charge_limit_fallbacks"] = result.charge_limit_fallbacks;
        report["peak_charge_entries"] = result.peak_charge_entries;
        report["energy_sum_certificates"] = result.energy_sum_certificates;
        report["interval_certificates"] = result.compact - result.charge_certificates -
                                          result.energy_sum_certificates -
                                          result.compact_representation_solves;
        report["full_solves"] = result.exhaustive;
        report["su2_certificates"] =
            cm.representations && cm.representations->su2 ? result.representation_certificates : 0;
        if (cm.representations) {
            report["peak_forbidden_rhs"] = result.peak_forbidden_rhs;
            report["representation_certificates"] = result.representation_certificates;
            report["compact_representation_solves"] = result.compact_representation_solves;
            report["representation_limit_fallbacks"] = result.representation_limit_fallbacks;
            report["representation_comparisons"] = result.representation_comparisons;
            report["peak_rank_columns"] = result.peak_rank_columns;
            report["peak_representation_entries"] = result.peak_representation_entries;
        }
        for (const auto &g : cm.internal_sectors)
            for (size_t a = 0; a < cm.frames.size(); ++a)
                out["local_frames"][a]["internal_charges"][g.name] = g.charges[a];
    }
    auto add = [&](const std::string &name, const Series &s) {
        auto variable = request.thermal ? "beta" : "lambda";
        out["series"][name + "_per_cell"] = encode_series(s, variable, "per translation cell");
        if (cm.physical_spins)
            out["series"][name + "_per_site"] =
                encode_series((Real(1) / *cm.physical_spins) * s, variable, "per physical spin");
    };
    if (request.thermal) {
        equal_time(out, cm);
        run_thermal_moments<LocalProbe>(out, input, cm, n, limits,
            [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); }, progress);
        auto &z = result.log_partition;
        symmetry_output(out, reports, limits);
        add("log_partition", z);
        add("energy", (-Real(1)) * z.derivative());
        add("heat_capacity_over_kB", z.derivative().derivative().shifted(2));
        add("entropy_over_kB", z - z.derivative().shifted(1));
        if (result.thermal_response) {
            const auto &t = *result.thermal_response;
            thermal_output(out, t, add);
            quantum_spatial_response<LocalProbe>(
                out, input, cm, n, limits, cm.physical_spins,
                [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); },
                progress);
            if (!t.work_seconds.empty())
                out["thermal_work_seconds"] = t.work_seconds;
            out["cluster_orbits"] = t.cluster_orbits;
            out["largest_thermal_block"] = t.largest_thermal_block;
            out["kernel_batching"] = {{"cluster_limit", t.cluster_batch_limit},
                                      {"nonempty_batches", t.worker_batches},
                                      {"evaluated_kernels", t.batched_kernels},
                                      {"largest_kernel_batch", t.largest_worker_batch}};
        }
        return out;
    }
    for (auto [basis, shift] : result.conserved_onsite_shifts)
        out["conserved_onsite_shifts"].push_back({{"block", basis}, {"first_order", shift}});
    add("energy", r.energy);
    if (request.observable)
        add("observable", r.expectation);
    if (request.excitations && !coupled) {
        auto &bound = out["occupation_bound"];
        bound = {{"applied", result.occupation_bound},
                 {"reason", result.occupation_bound ? "certified" : result.occupation_bound_reason},
                 {"max_vertices", std::min(result.support_limit + 1, result.occupation_max_vertices)},
                 {"skipped_graphs", result.occupation_skips}};
        if (!graphs)
            bound["rejected_extensions"] = result.occupation_rejections;
    }
    if (graphs)
        out["enumeration_reduction"] = "induced site graphs";
    if (graphs)
        out["abstract_graphs"] = {{"topologies", r.clusters},
                                  {"embeddings", r.abstract_embeddings},
                                  {"subtractions", r.abstract_subtractions}};
    run_static_json<LocalProbe>(
        out, input, limits, cm.physical_spins,
        [&](const json &q) { return probe(q, cm.model, j.value("mu_b", Real(1))); },
        [&](const StaticRequest<LocalProbe> &req) { return static_response(cm, n, req); });
    if (!request.excitations) {
        symmetry_output(out, reports, limits);
        return out;
    }
    out["excitation_flavors"] = json::array();
    for (auto [a, lvl] : r.flavors)
        out["excitation_flavors"].push_back(
            {{"site_index", a}, {"local_level", lvl}, {"index", out["excitation_flavors"].size()}});
    auto entries = [](const auto &map) {
        json list = json::array();
        for (const auto &[key, v] : map) {
            json values = json::array();
            for (auto z : v)
                values.push_back(complex_number(z));
            list.push_back({{"a", key.a},
                            {"b", key.b},
                            {"delta", key.displacement},
                            {"coefficients", values}});
        }
        return list;
    };
    out["hopping"] = entries(r.hopping);
    out["bands"] = json::array();
    if (!request.probes.empty()) {
        auto &d = out["dynamics"];
        d["probes"] = d["momenta"] = json::array();
        d["normalization"] = cm.physical_spins ? "per physical spin" : "per translation cell";
        d["worker_threads"] = r.worker_threads;
        d["response_clusters"] = r.response_clusters;
        for (int p = 0; p < int(r.transitions.size()); ++p) {
            auto &t = r.transitions[p];
            json components = json::array();
            for (int k = 0; k < int(t.positions.size()); ++k) {
                auto &part = request.probes[p].components[k];
                components.push_back({{"index", k},
                                      {"id", part.id},
                                      {"position", position(t.positions[k])},
                                      {"site_index", part.op.sites.front().basis}});
            }
            d["probes"].push_back({{"name", t.name},
                                   {"known_order", n},
                                   {"components", components},
                                   {"transition_amplitudes", entries(t.amplitudes)}});
        }
    }
    Real lambda = e.value("evaluate_at", Real(1));
    auto momenta = e.value("momenta", json::array({json::array({0, 0, 0})}));
    need(momenta.is_array(), "momenta must be an array");
    if (request.pairs) {
        auto &block = out["two_particle"];
        block = encode_pairs(result);
        block["schema_version"] = 3;
        block["statistics"] = "flavored_hard_core";
        block["workers"] = r.worker_threads;
        block["normalization"] = cm.physical_spins ? "per physical spin" : "per translation cell";
        if (!request.probes.empty()) {
            block["momenta"] = json::array();
            auto geometry = cm.geometry();
            for (const auto &q : momenta) {
                auto tensors = pair_weight_series(geometry, result, vec(q));
                json names = json::array();
                for (int p = 0; p < int(request.probes.size()); ++p) {
                    Series total(n);
                    for (int i = 0; i <= n; ++i)
                        total.c[i] = checked_real(tensors[i](p, p), "pair intensity");
                    auto name = "two_particle_weight_q" + std::to_string(block["momenta"].size()) +
                                "_probe" + std::to_string(p);
                    names.push_back(name);
                    out["series"][name] = encode_series(
                        total, "lambda",
                        cm.physical_spins ? "two-particle integrated weight per physical spin"
                                          : "two-particle integrated weight per cell");
                }
                block["momenta"].push_back({{"q", q},
                                            {"series_keys", names},
                                            {"total_tensor_series", encode_matrices(tensors)}});
            }
        }
    }
    if (!momenta.empty()) {
        auto points = spectrum_json(out, momenta, lambda, n);
        for (auto &p : points) {
            json band = {{"q", p["q"]}, {"lambda", lambda}, {"energies", p["energies"]}};
            if (p.contains("series"))
                band["series"] = p["series"];
            out["bands"].push_back(band);
            if (p.contains("probes")) {
                int index = out["dynamics"]["momenta"].size();
                for (auto &[i, channel] : p["probes"].items()) {
                    auto key = "one_particle_weight_q" + std::to_string(index) + "_probe" + i;
                    channel["series_key"] = key;
                    out["series"][key] = channel["total_weight_series"];
                }
                out["dynamics"]["momenta"].push_back(p);
            }
        }
    }
    symmetry_output(out, reports, limits);
    return out;
}
} // namespace glc
