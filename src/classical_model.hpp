#pragma once
#include "json_values.hpp"
#include "classical.hpp"
#include "glc/symmetry.hpp"
#include "classical_series.hpp"
#include "cluster_geometry.hpp"
#include "thermal_json.hpp"

// The original physical model is serialized. Its intrinsic coordinates,
// projected Hamiltonian and source channels exist only within a request.
namespace glc::classical {
inline void keys(const json &obj, std::initializer_list<std::string_view> allowed) {
    require(obj.is_object(), "expected an object");
    for (auto &[k, v] : obj.items())
        if (std::find(allowed.begin(), allowed.end(), k) == allowed.end())
            throw std::invalid_argument("unsupported classical key: " + k);
}
inline std::size_t natural(const json &j, std::size_t bound, const std::string &name) {
    require(j.is_number_unsigned() || (j.is_number_integer() && j.get<long long>() >= 0),
            name + " must be a nonnegative integer");
    auto v = j.get<unsigned long long>();
    require(v <= bound, name + " exceeds supported range");
    return v;
}
inline void size(const json &j, std::size_t n, const std::string &name) {
    require(j.is_array() && j.size() == n, name + " needs " + std::to_string(n) + " entries");
}
template <class T> T number(const json &j) {
    if constexpr (std::is_same_v<T, Real>) {
        require(j.is_number() && std::isfinite(j.get<Real>()),
                "expected a finite real coefficient");
        return j.get<Real>();
    }
#ifdef GLC_WITH_EXACT
    else
        return exact::rational_token(j, "classical input");
#endif
}
template <class T> json encode(const T &x) {
    if constexpr (std::is_same_v<T, Real>) {
        if (!std::isfinite(double(x)))
            throw std::overflow_error("classical coefficient exceeds JSON numeric range");
        return x;
    } else
        return x.get_str();
}
template <class T> json encode(const Row<T> &row) {
    auto out = json::array();
    for (const auto &v : row)
        out.push_back(encode(v));
    return out;
}
template <class T> json encode(const Matrix<T> &m) {
    auto out = json::array();
    for (const auto &v : m)
        out.push_back(encode(v));
    return out;
}
template <class T> Row<T> vector_of(const json &j, int n) {
    size(j, n, "vector");
    Row<T> r;
    for (const auto &v : j)
        r.push_back(number<T>(v));
    return r;
}
template <class T> Matrix<T> tensor_of(const json &j, int n) {
    Matrix<T> m;
    if (j.is_array()) {
        size(j, n, "tensor");
        for (auto &r : j)
            m.push_back(vector_of<T>(r, n));
    } else {
        m.assign(n, Row<T>(n));
        auto v = number<T>(j);
        for (int i = 0; i < n; ++i)
            m[i][i] = v;
    }
    return m;
}
template <class T> void normalize(Row<T> &v) {
    T norm = 0;
    if constexpr (std::is_same_v<T, Real>) {
        T scale = 0;
        for (auto &x : v)
            scale = std::max(scale, std::abs(x));
        require(scale > 0, "zero axis or normal");
        for (auto &x : v) {
            x /= scale;
            norm += x * x;
        }
        norm = std::sqrt(norm);
    }
#ifdef GLC_WITH_EXACT
    else {
        for (auto &x : v)
            norm += x * x;
        require(norm > 0, "zero axis or normal");
        auto a = norm.get_num(), b = norm.get_den();
        require(
            mpz_perfect_square_p(a.get_mpz_t()) && mpz_perfect_square_p(b.get_mpz_t()),
            "irrational normalization, supply a rational embedding or choose floating arithmetic");
        norm = T(sqrt(a), sqrt(b));
    }
#endif
    for (auto &x : v)
        x /= norm;
}

template <class T> Matrix<T> embedding(const json &s, int d, int n) {
    require(s.count("axis") + s.count("normal") + s.count("embedding") <= 1, "conflicting frames");
    using std::abs;
    Matrix<T> p(d, Row<T>(n));
    if (s.contains("embedding")) {
        size(s.at("embedding"), d, "embedding");
        for (int i = 0; i < d; ++i)
            p[i] = vector_of<T>(s.at("embedding")[i], n);
    } else if (s.contains("axis")) {
        require(d == 3 && n == 1, "axis requires a three-dimensional Ising embedding");
        auto a = vector_of<T>(s.at("axis"), 3);
        normalize(a);
        for (int i = 0; i < 3; ++i)
            p[i][0] = a[i];
    } else if (s.contains("normal")) {
        require(d == 3 && n == 2, "normal requires a plane in three dimensions");
        auto a = vector_of<T>(s.at("normal"), 3);
        normalize(a);
        int k = 0;
        for (int i = 1; i < 3; ++i)
            if (abs(a[i]) < abs(a[k]))
                k = i;
        Row<T> u(3);
        for (int i = 0; i < 3; ++i)
            u[i] = int(i == k) - a[k] * a[i];
        normalize(u);
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, l = (i + 2) % 3;
            p[i][0] = u[i];
            p[i][1] = a[j] * u[l] - a[l] * u[j];
        }
    } else {
        require(d == n || d == 3, "specify the spin embedding");
        for (int i = 0; i < n; ++i)
            p[d == 3 && n == 1 ? 2 : i][i] = 1;
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            T dot = 0;
            for (auto &row : p)
                dot += row[i] * row[j];
            if constexpr (std::is_same_v<T, Real>)
                require(std::abs(dot - int(i == j)) <= 1e-12L,
                        "embedding columns must be orthonormal");
            else
                require(dot == int(i == j), "rational embedding columns must be orthonormal");
        }
    return p;
}

template <class T> Poly<T> times(const Poly<T> &a, const Poly<T> &b, Space &space) {
    Poly<T> out;
    for (const auto &[p, c] : a)
        for (const auto &[q, t] : b) {
            Powers k = p;
            for (std::size_t i = 0; i < k.size(); ++i)
                k[i] = add_power(k[i], q[i]);
            space.check(out.size() + a.size() + b.size() + 1,
                        128 + sizeof(T) + k.size() * sizeof(unsigned), "polynomial projection");
            out[k] += c * t;
        }
    return out;
}

// On a unit spin, the common part of the diagonal quadratic terms
// contributes only to the constant. Extract it before projection (even for
// tilted axes) and again in intrinsic coordinates. No tolerance is used.
template <class T> void unit_shift(Poly<T> &f, int dim) {
    if (f.size() < std::size_t(dim))
        return;
    Powers k(dim);
    using std::abs;
    T part = 0;
    for (int j = 0; j < dim; ++j) {
        k[j] = 2;
        auto it = f.find(k);
        if (it == f.end() || it->second == 0 || (j && (part > 0) != (it->second > 0)))
            return;
        if (!j || abs(it->second) < abs(part))
            part = it->second;
        k[j] = 0;
    }
    f[k] += part;
    for (int j = 0; j < dim; ++j) {
        k[j] = 2;
        auto it = f.find(k);
        it->second -= part;
        if (it->second == 0)
            f.erase(it);
        k[j] = 0;
    }
}

template <class T>
void project(Poly<T> &out, const json &record, const Matrix<T> &p, int sign, Space &space) {
    keys(record, {"dimension", "terms"});
    int d = int(p.size()), n = int(p.front().size());
    require(natural(record.at("dimension"), INT_MAX, "polynomial dimension") == p.size(),
            "polynomial must use ambient coordinates");
    require(record.at("terms").is_array(), "expected a polynomial term list");
    Poly<T> ambient;
    for (auto &e : record.at("terms")) {
        keys(e, {"coefficient", "powers"});
        size(e.at("powers"), d, "powers");
        Powers key(d);
        for (int i = 0; i < d; ++i)
            key[i] = natural(e.at("powers")[i], UINT_MAX, "polynomial exponent");
        space.check(ambient.size() + 1, 128 + sizeof(T) + sizeof(unsigned) * d,
                    "ambient polynomial");
        ambient[key] += number<T>(e.at("coefficient")) * sign;
    }
    unit_shift(ambient, d);
    for (const auto &[powers, value] : ambient) {
        if (value == 0)
            continue;
        Poly<T> term{{Powers(n), value}};
        for (int i = 0; i < d; ++i) {
            unsigned exponent = powers[i];
            if (!exponent)
                continue;
            space.check(exponent, sizeof(T), "polynomial degree");
            Poly<T> linear;
            for (int j = 0; j < n; ++j)
                if (p[i][j] != 0) {
                    Powers k(n);
                    k[j] = 1;
                    linear[k] = p[i][j];
                }
            while (exponent) {
                if (exponent & 1)
                    term = times(term, linear, space);
                exponent >>= 1;
                if (exponent)
                    linear = times(linear, linear, space);
            }
        }
        for (auto &[k, v] : term) {
            Powers key = k;
            if (n == 1)
                key[0] &= 1;
            if (!out.contains(key))
                space.keep(3, 128 + key.size() * sizeof(unsigned) + storage(v),
                           "projected polynomial");
            out[key] += v;
        }
    }
    if (n > 1)
        unit_shift(out, n);
}

template <class T> struct Local {
    int n;
    Matrix<T> p, gp;
    Channels<T> terms; // -V and the onsite sources
    Row<T> field;
    void linear(int channel, const Row<T> &v, bool magnetic, T weight) {
        const auto &matrix = magnetic ? gp : p;
        for (int j = 0; j < n; ++j) {
            T h = 0;
            for (std::size_t i = 0; i < v.size(); ++i)
                h += v[i] * matrix[i][j];
            Powers k(n);
            k[j] = 1;
            terms[channel][k] += h * weight;
        }
    }
};

template <class T> struct Link {
    int a, b;
    Cell delta;
    Channels<T> terms; // -H and all bond sources in the canonical orientation
};

template <class T> void clean(Channels<T> &channels) {
    for (auto &f : channels)
        std::erase_if(f, [](const auto &element) { return element.second == 0; });
}

struct Settings {
    int order, degree;
    Limits limits;
    bool reference = false, xy_currents = true, renormalized = false, legacy_renormalized = false;
    json symmetry;
    ThermalPairs selected;
    std::vector<json> probes;
    Settings(const json &input, int override_order) {
        keys(input, {"model", "expansion", "limits", "symmetry", "observable", "observables",
                     "susceptibilities", "static_structure", "spatial_susceptibilities"});
        auto &e = input.at("expansion");
        keys(e, {"kind", "order", "field_order", "algorithm", "arithmetic"});
        require(e.at("kind") == "high_temperature", "classical spins require high_temperature");
        const auto algorithm = e.value("algorithm", "auto");
        legacy_renormalized = algorithm == "experimental_renormalized";
        const bool explicit_blocks = algorithm == "renormalized" || legacy_renormalized;
        require(algorithm == "auto" || algorithm == "clusters" || algorithm == "ordinary" ||
                    explicit_blocks,
                "classical algorithm must be auto, clusters or renormalized");

        // Decide once, after all measurements have been attached. The presence of
        // a cluster-specific setting (even false) requests its actual semantics.
        // A budget failure or numerical error never causes a change of algorithm.
        auto l = input.value("limits", json::object());
        keys(l, {"threads", "max_clusters", "kernel_cache_bytes", "max_local_workspace_bytes",
                 "max_support_workspace_bytes", "selection_rules", "thermal_graphs",
                 "parallel_enumeration", "thermal_orbits", "thermal_parallel_prepare",
                 "classical_reference", "xy_currents"});
        const bool spatial = input.contains("static_structure") ||
                             input.contains("spatial_susceptibilities");
        require(!explicit_blocks || !spatial,
                "renormalized diagrams do not support static_structure or spatial "
                "susceptibilities; use algorithm=clusters");
        renormalized = explicit_blocks || (algorithm == "auto" && !spatial);
        for (const auto &[key, value] : l.items()) {
            if (key == "threads" || key == "max_clusters" || key == "max_local_workspace_bytes" ||
                key == "max_support_workspace_bytes")
                continue;
            require(!explicit_blocks, "renormalized diagrams do not support limits." + key +
                                          "; use algorithm=clusters");
            renormalized = false;
        }

        // Common thermal source validation expects the cluster spelling. Keep
        // the original request intact for replay and for the result's input.
        if (!e.contains("algorithm") || algorithm == "clusters")
            check_thermal_request(input);
        else {
            auto request = input;
            request["expansion"]["algorithm"] = "clusters";
            check_thermal_request(request);
        }
        selected = thermal_pairs(input);
        order = override_order >= 0 ? override_order : int(natural(e.at("order"), 32, "order"));
        degree = int(natural(e.value("field_order", json(2)), 32, "field_order"));
        require(2 <= degree && degree <= order && order <= 32,
                "require 2 <= field_order <= order <= 32");
        if (input.contains("observable"))
            probes.push_back(input.at("observable"));
        if (input.contains("observables"))
            probes = input.at("observables").get<std::vector<json>>();
        std::set<std::string> names;
        for (auto &q : probes) {
            auto name = q.at("name").get<std::string>();
            require(!name.empty() && names.insert(name).second, "missing or duplicate source name");
        }
        symmetry = input.value("symmetry", json::object());
        require(symmetry.is_object(), "symmetry must be an object");
        auto set = [&](auto &v, const char *k) {
            if (l.contains(k))
                v = natural(l.at(k), std::numeric_limits<std::decay_t<decltype(v)>>::max(), k);
        };
        set(limits.threads, "threads");
        limits.max_clusters = cluster_limit_from_json(l);
        set(limits.kernel_cache_bytes, "kernel_cache_bytes");
        set(limits.max_dense_workspace_bytes, "max_local_workspace_bytes");
        set(limits.max_support_workspace_bytes, "max_support_workspace_bytes");
        require(limits.threads >= 1 && limits.threads <= 256, "invalid thread count");
#ifndef GLC_HAVE_OPENMP
        require(limits.threads == 1, "no OpenMP support");
#endif
        limits.selection_rules = l.value("selection_rules", true);
        limits.thermal_graphs = l.value("thermal_graphs", true);
        limits.parallel_enumeration = l.value("parallel_enumeration", true);
        limits.thermal_orbits = l.value("thermal_orbits", true);
        limits.thermal_parallel_prepare = l.value("thermal_parallel_prepare", true);
        reference = l.value("classical_reference", false);
        xy_currents = l.value("xy_currents", true);
    }
};

template <class T> struct PreparedSpins {
    int d = 0, signs = 0;
    T mu;
    std::vector<Local<T>> sites;
    std::vector<Link<T>> links;
    SupportGeometry geo;
    SymmetryInfo group;
    bool orbits = false;
    json info;
    using Key = std::tuple<int, int, Cell>;
    struct Target {
        int index;
        bool reverse;
    };
    std::map<Key, int> indices;
    std::vector<Target> original;
    int channels;

    Target support(const json &b, int dim, int order) {
        int i = natural(b.at("a"), sites.size() - 1, "bond endpoint");
        int j = natural(b.at("b"), sites.size() - 1, "bond endpoint");
        auto &shift = b.at("delta");
        require(shift.is_array() && shift.size() >= std::size_t(dim) && shift.size() <= 3,
                "bad shift");
        Cell delta{}, back{};
        for (int k = 0; k < int(shift.size()); ++k) {
            auto &v = shift[k];
            int max = INT_MAX / (2 * order + 2);
            require(v.is_number_integer() && v >= -max && v <= max, "unsafe cell displacement");
            delta[k] = v.get<int>();
            require(k < dim || delta[k] == 0, "nonperiodic displacement");
            back[k] = -delta[k];
        }
        require(i != j || delta != Cell{}, "self-link requires an onsite polynomial");
        Key key{i, j, delta}, other{j, i, back};
        bool reverse = other < key;
        if (reverse)
            key = other;
        auto [it, inserted] = indices.emplace(key, int(links.size()));
        if (inserted) {
            auto &[a, c, t] = it->first;
            links.push_back({a, c, t, Channels<T>(channels)});
        }
        return {it->second, reverse};
    }

    void bilinear(Target target, const Matrix<T> &tensor, int channel, int sign, Space &space) {
        auto &link = links[target.index];
        const auto &a = sites[link.a], &b = sites[link.b];
        for (int i = 0; i < a.n; ++i)
            for (int j = 0; j < b.n; ++j) {
                T value = 0;
                for (int r = 0; r < d; ++r)
                    if (a.p[r][i] != 0)
                        for (int c = 0; c < d; ++c)
                            if (b.p[c][j] != 0)
                                value += a.p[r][i] *
                                         (target.reverse ? tensor[c][r] : tensor[r][c]) * b.p[c][j];
                if (value != 0) {
                    Powers v(a.n + b.n);
                    v[i] = v[a.n + j] = 1;
                    // Include the projected tensor and both directed graph colors.
                    if (!link.terms[channel].contains(v))
                        space.keep(3, 128 + v.size() * sizeof(unsigned) + storage(value),
                                   "projected tensors");
                    link.terms[channel][v] += value * sign;
                }
            }
    }
    void source(const json &q, int channel, Space &space) {
        const auto kind = q.at("kind").get<std::string>();
        if (kind == "moment" || kind == "spin") {
            keys(q, {"name", "kind", "direction", "weights"});
            auto v = vector_of<T>(q.at("direction"), d);
            Row<T> weights(sites.size(), 1);
            if (q.contains("weights"))
                weights = vector_of<T>(q.at("weights"), int(sites.size()));
            for (std::size_t i = 0; i < sites.size(); ++i)
                sites[i].linear(channel, v, kind == "moment", weights[i]);
        } else if (kind == "onsite") {
            keys(q, {"name", "kind", "polynomials"});
            size(q.at("polynomials"), sites.size(), "onsite probe");
            for (std::size_t i = 0; i < sites.size(); ++i)
                project(sites[i].terms[channel], q.at("polynomials")[i], sites[i].p, 1, space);
        } else if (kind == "bond") {
            keys(q, {"name", "kind", "bond_indices", "tensors"});
            auto &idx = q.at("bond_indices");
            require(idx.is_array() && !idx.empty() && !original.empty(), "missing bond index");
            size(q.at("tensors"), idx.size(), "probe tensors");
            std::set<int> seen;
            for (std::size_t k = 0; k < idx.size(); ++k) {
                int i = natural(idx[k], original.size() - 1, "bond index");
                require(seen.insert(i).second, "duplicate probe bond");
                bilinear(original[i], tensor_of<T>(q.at("tensors")[k], d), channel, 1, space);
            }
        } else
            require(false, "unsupported source " + kind);
    }

    PreparedSpins(const json &m, const Settings &cfg, Space &space, bool keep_links = false)
        : channels(int(cfg.probes.size()) + 1) {
        keys(m, {"classical_schema", "dimension", "lattice", "sites", "field", "mu_b", "name",
                 "bonds", "products"});
        const auto &schema = m.at("classical_schema");
        require(schema == "v1" || schema == "experimental_v1", "unknown schema");
        const int depth = cfg.order + (keep_links ? 2 : 0);
        const int dim = natural(m.at("dimension"), 3, "dimension");
        require(dim > 0, "invalid periodic dimension");
        auto coordinates = [](const json &j) {
            size(j, 3, "geometry vector");
            for (auto &v : j) {
                // Exact file input preserves decimal tokens as strings.
                if (v.is_string()) {
                    std::size_t used;
                    auto token = v.get<std::string>();
                    require(std::isfinite(std::stold(token, &used)) && used == token.size(),
                            "invalid coordinate");
                } else
                    require(v.is_number() && std::isfinite(v.get<Real>()), "invalid coordinate");
            }
        };
        size(m.at("lattice"), 3, "lattice");
        for (auto &r : m.at("lattice"))
            coordinates(r);
        auto &all = m.at("sites");
        require(all.is_array() && !all.empty() && all.size() <= INT_MAX, "missing sites");
        mu = number<T>(m.value("mu_b", json(1)));
        info = {{"schema", "v1"},
                {"components", json::array()},
                {"embeddings", json::array()},
                {"links", json::array()},
                {"fields", json::array()}};
        for (const auto &s : all) {
            keys(s, {"kind", "position", "ambient", "components", "axis", "normal", "embedding",
                     "g", "field", "onsite"});
            require(s.at("kind") == "classical", "hybrid quantum/classical model");
            coordinates(s.at("position"));
            int ambient = natural(s.at("ambient"), INT_MAX, "ambient dimension");
            require(ambient > 0 && (!d || d == ambient), "mixed ambient dimensions");
            d = ambient;
            int n = natural(s.at("components"), d, "components");
            require(n > 0, "invalid intrinsic dimension");
            space.keep(checked_product(d, d), sizeof(T) * 4 + sizeof(json), "site embedding");
            space.keep(checked_product(n, channels), 3 * (128 + sizeof(T) + n * sizeof(unsigned)),
                       "field and source terms");
            Local<T> a{
                n, embedding<T>(s, d, n), Matrix<T>(d, Row<T>(n)), Channels<T>(channels), {}};
            signs += n == 1;
            auto g = tensor_of<T>(s.value("g", json(1)), d);
            for (int i = 0; i < d; ++i)
                for (int k = 0; k < d; ++k)
                    if (g[i][k] != 0)
                        for (int j = 0; j < n; ++j)
                            a.gp[i][j] += mu * g[i][k] * a.p[k][j];
            if (s.contains("onsite"))
                project(a.terms[0], s.at("onsite"), a.p, -1, space);
            if (s.contains("field") || m.contains("field"))
                a.linear(0, vector_of<T>((s.contains("field") ? s : m).at("field"), d), true, T(1));
            a.field.resize(n);
            for (int k = 0; k < n; ++k) {
                Powers v(n);
                v[k] = 1;
                a.field[k] = a.terms[0][v];
            }
            info["fields"].push_back(encode(a.field));
            info["embeddings"].push_back(encode(a.p));
            info["components"].push_back(n);
            sites.push_back(std::move(a));
        }
        if (m.contains("field"))
            vector_of<T>(m.at("field"), d);
        require(m.at("bonds").is_array(), "expected a bond list");
        space.keep(m.at("bonds").size(), 256 + channels * sizeof(Poly<T>), "bond channels");
        for (auto &b : m.at("bonds")) {
            keys(b, {"a", "b", "delta", "J"});
            auto t = support(b, dim, depth);
            require(t.index == int(original.size()), "duplicate or reversed bond");
            original.push_back(t);
            bilinear(t, tensor_of<T>(b.at("J"), d), 0, -1, space);
        }
        if (m.contains("products")) {
            require(d == 3 && m.at("products").is_array(), "Cartesian products require D=3");
            space.keep(m.at("products").size(), 256 + channels * sizeof(Poly<T>),
                       "product channels");
            auto axis = [](std::string axis) {
                require(axis == "sx" || axis == "sy" || axis == "sz", "unknown product component");
                return axis.back() - 'x';
            };
            for (auto &b : m.at("products")) {
                keys(b, {"a", "b", "delta", "left", "right", "coefficient"});
                Matrix<T> j(3, Row<T>(3));
                j[axis(b.at("left"))][axis(b.at("right"))] = number<T>(b.at("coefficient"));
                bilinear(support(b, dim, depth), j, 0, -1, space);
            }
        }
        for (int i = 1; i < channels; ++i)
            source(cfg.probes[i - 1], i, space);
        for (auto &a : sites)
            clean(a.terms);
        for (auto &e : links) {
            clean(e.terms);
            int u = sites[e.a].n, v = sites[e.b].n;
            Matrix<T> j(u, Row<T>(v));
            for (auto &[k, c] : e.terms[0]) {
                auto i = std::find(k.begin(), k.begin() + u, 1) - k.begin();
                auto b = std::find(k.begin() + u, k.end(), 1) - (k.begin() + u);
                j[i][b] = -c;
            }
            info["links"].push_back({{"a", e.a}, {"b", e.b}, {"delta", e.delta}, {"J", encode(j)}});
        }
        if (!keep_links)
            std::erase_if(links, [](const auto &edge) {
                return std::all_of(edge.terms.begin(), edge.terms.end(),
                                   [](auto &f) { return f.empty(); });
            });
        for (auto &e : links)
            geo.terms.push_back({{{{}, e.a}, {e.delta, e.b}}});
        info["ambient"] = d;
        info["kernel"] = cfg.reference                ? "reference"
                         : signs == int(sites.size()) ? "scalar_ising"
                                                      : "sphere_moments";
        info["ising_sites"] = signs;
        info["measure"] = signs == 0                   ? "normalized"
                          : signs == int(sites.size()) ? "counting"
                                                       : "counting Ising, normalized spheres";
    }
};

struct Marker {
    int component, channel;
    std::vector<Site> sites;
    Poly<Real> polynomial;
};

template <class T>
void symmetry_plan(const json &, const Settings &, PreparedSpins<T> &, bool,
                   const std::vector<Marker> &markers = {});
} // namespace glc::classical
