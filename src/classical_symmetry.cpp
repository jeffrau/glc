#include "classical_model.hpp"
#include "symmetry_internal.hpp"
#include "symmetry_json.hpp"
#include <chrono>

namespace glc::classical {
namespace {
using symmetry_detail::Rejection;
using Mode = SymmetryRequest::Mode;

template <class T> Real approximate(const T &v) {
    if constexpr (std::is_same_v<T, Real>)
        return v;
    else
        return v.get_d();
}

template <class T> Matrix<T> identity(int d) {
    Matrix<T> out(d, Row<T>(d));
    for (int i = 0; i < d; ++i)
        out[i][i] = 1;
    return out;
}

template <class T> Matrix<T> transpose(const Matrix<T> &a) {
    Matrix<T> b(a.front().size(), Row<T>(a.size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            b[j][i] = a[i][j];
    return b;
}

template <class T> Matrix<T> multiply(const Matrix<T> &a, const Matrix<T> &b) {
    Matrix<T> c(a.size(), Row<T>(b.front().size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < b.size(); ++k)
            if (a[i][k] != 0)
                for (std::size_t j = 0; j < c[i].size(); ++j)
                    c[i][j] += a[i][k] * b[k][j];
    return c;
}

template <class T> bool same(const Matrix<T> &a, const Matrix<T> &b, Real tol) {
    if constexpr (std::is_same_v<T, Real>) {
        for (std::size_t i = 0; i < a.size(); ++i)
            for (std::size_t j = 0; j < a[i].size(); ++j)
                if (!(std::abs(a[i][j] - b[i][j]) <= tol))
                    return false;
        return true;
    } else
        return a == b;
}

// Pull a destination polynomial back to the source variables, including a
// possible interchange of the two bond legs. Never compare sampled energies.
template <class T>
bool invariant(const Poly<T> &src, const Poly<T> &dst, const std::vector<Site> &sites,
               const std::vector<Matrix<T>> &maps, bool reverse, Real tol, Space &space) {
    if (src.empty() || dst.empty())
        return src.empty() && dst.empty();
    auto n = src.begin()->first.size();
    std::vector<Poly<T>> variables;
    for (std::size_t t = 0; t < sites.size(); ++t) {
        auto leg = reverse ? 1 - t : t;
        auto first = leg ? maps[sites[0].basis].size() : 0;
        for (auto &row : maps[sites[leg].basis]) {
            auto &p = variables.emplace_back();
            for (std::size_t j = 0; j < row.size(); ++j)
                if (row[j] != 0) {
                    Powers v(n);
                    v[first + j] = 1;
                    p.emplace(std::move(v), row[j]);
                }
        }
    }
    Poly<T> image;
    for (auto &[key, v] : dst) {
        Poly<T> term{{Powers(n), v}};
        for (std::size_t i = 0; i < n; ++i) {
            auto k = key[i];
            if (!k)
                continue;
            auto base = variables[i];
            while (k) {
                if (k & 1)
                    term = times(term, base, space);
                k >>= 1;
                if (k)
                    base = times(base, base, space);
            }
        }
        space.check(image.size() + term.size(), 128 + sizeof(T) + n * sizeof(unsigned),
                    "symmetry polynomial");
        for (auto &[p, c] : term)
            image[p] += c;
    }
    std::erase_if(image, [](auto &e) { return e.second == 0; });
    if (src.size() != image.size())
        return false;
    // A small coefficient, including a tiny symmetry-breaking field, has
    // its own scale. Missing monomials cannot be accepted by a tolerance.
    for (auto &[key, c] : src) {
        auto it = image.find(key);
        if (it == image.end())
            return false;
        if constexpr (std::is_same_v<T, Real>) {
            if (!(std::abs(c - it->second) <= tol * std::abs(c)))
                return false;
        } else if (it->second != c)
            return false;
    }
    return true;
}

template <class T>
void verify(const PreparedSpins<T> &m, const std::vector<Marker> &markers, PermutationSymmetry &op,
            const Matrix<T> &spin, Real tol, Space &space) {
    using symmetry_detail::require;
    require(same(multiply(transpose(spin), spin), identity<T>(m.d), tol), "orthogonality");
    std::vector<Matrix<T>> maps;
    for (int i = 0; i < int(m.sites.size()); ++i) {
        auto &a = m.sites[i], &b = m.sites[op.basis_map[i]];
        require(a.n == b.n, "spin_dimension");
        auto rotated = multiply(spin, a.p);
        auto &u = maps.emplace_back(rotated == b.p ? identity<T>(a.n)
                                                   : multiply(transpose(b.p), rotated));
        require(same(multiply(b.p, u), rotated, tol) &&
                    same(multiply(transpose(u), u), identity<T>(a.n), tol),
                "spin_subspace");
        for (int j = 0; j < m.channels; ++j)
            require(invariant(a.terms[j], b.terms[j], {{{}, i}}, maps, false, tol, space),
                    j ? "source" : "onsite");
    }
    const int first = int(m.links.size());
    using Key = std::pair<int, std::vector<Site>>;
    std::map<Key, int> index;
    auto channel = [&](int i) { return i < first ? -1 : markers.at(i - first).channel; };
    for (int i = 0; i < int(m.geo.terms.size()); ++i)
        require(index.emplace(Key{channel(i), m.geo.terms[i].sites}, i).second,
                "ambiguous_support");
    std::set<int> mapped;
    for (int i = 0; i < int(m.geo.terms.size()); ++i) {
        auto &sites = m.geo.terms[i].sites;
        auto target = sites;
        for (auto &site : target)
            site = transform_site(op, site);
        bool reverse = false;
        auto lookup = [&]() {
            auto v = target;
            for (auto &s : v)
                s.cell = s.cell - target.front().cell;
            return index.find({channel(i), v});
        };
        auto it = lookup();
        if (it == index.end() && target.size() == 2) {
            reverse = true;
            std::swap(target[0], target[1]);
            it = lookup();
        }
        require(it != index.end() && mapped.insert(it->second).second, "support");
        int k = it->second;
        op.term_map.push_back(k);
        op.term_shift.push_back(target.front().cell);
        if (i < first) {
            for (int j = 0; j < m.channels; ++j)
                require(invariant(m.links[i].terms[j], m.links[k].terms[j], sites, maps, reverse,
                                  tol, space),
                        j ? "source" : "exchange");
        } else if constexpr (std::is_same_v<T, Real>)
            require(invariant(markers[i - first].polynomial, markers[k - first].polynomial, sites,
                              maps, reverse, tol, space),
                    "static_probe");
    }
}

// Geometry is floating even for exact series. Ambient fields and exchange
// tensors suggest spin-space candidates only. The projected polynomials
// above are authoritative, including any higher-degree onsite terms.
template <class T>
Model geometry(const json &raw, const PreparedSpins<T> &m, std::vector<Vec3> &fields) {
    Model geo;
    geo.dimension = raw.at("dimension").get<int>();
    auto position = [](const json &v) {
        Vec3 x;
        for (int j = 0; j < 3; ++j)
            x[j] = v[j].is_string() ? Real(std::stold(v[j].get<std::string>())) : v[j].get<Real>();
        return x;
    };
    for (int j = 0; j < 3; ++j)
        geo.lattice.row(j) = position(raw.at("lattice")[j]).transpose();
    require(std::abs(geo.lattice.determinant()) > 1e-14L * std::pow(geo.lattice.norm(), 3),
            "singular symmetry embedding");
    for (int i = 0; i < int(m.sites.size()); ++i) {
        auto &s = m.sites[i];
        auto &a = geo.atoms.emplace_back();
        a.position = position(raw.at("sites")[i].at("position"));
        a.twice_spin = s.n; // spatial discovery uses this field solely as a species label
        if (m.d == 3) {
            auto &field = fields.emplace_back(Vec3::Zero());
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < s.n; ++j)
                    field[k] += approximate(s.p[k][j]) * approximate(s.field[j]);
        }
    }
    if (m.d == 3)
        for (auto &e : m.links) {
            auto &a = m.sites[e.a], &b = m.sites[e.b];
            Tensor t = Tensor::Zero();
            for (auto &[key, c] : e.terms[0]) {
                int i = std::find(key.begin(), key.begin() + a.n, 1) - key.begin();
                int j = std::find(key.begin() + a.n, key.end(), 1) - key.begin() - a.n;
                for (int r = 0; r < 3; ++r)
                    for (int s = 0; s < 3; ++s)
                        t(r, s) -= approximate(c) * approximate(a.p[r][i]) * approximate(b.p[s][j]);
            }
            geo.bonds.push_back({e.a, e.b, e.delta, t});
        }
    return geo;
}
} // namespace

template <class T>
void symmetry_plan(const json &model, const Settings &cfg, PreparedSpins<T> &m, bool inspect,
                   const std::vector<Marker> &markers) {
    auto start = std::chrono::steady_clock::now();
    auto options = cfg.symmetry;
    // The common parser uses 3x3 spin matrices. For explicit classical maps
    // preserve the ambient dimension and original exact coefficient tokens.
    std::vector<json> explicit_spin;
    if (options.contains("generators") && options.at("generators").is_array())
        for (auto &g : options["generators"]) {
            require(!g.contains("local") && !g.contains("constituent_map"),
                    "supply one ambient spin matrix per generator");
            if (g.contains("spin"))
                require(g.at("spin").is_array(), "expected a spin matrix");
            explicit_spin.push_back(g.value("spin", json(1)));
            g.erase("spin");
        }
    json reports;
    Limits l = cfg.limits;
    parse_symmetry({{"symmetry", options}}, l, reports);
    if (!l.use_symmetry)
        return;
    auto &r = *l.symmetry;
    const Real tol = l.symmetry_tensor_tolerance;
    require(tol > 0 && tol < 1e-4L && l.symmetry_geometry_tolerance > 0 &&
                l.symmetry_geometry_tolerance < .1L,
            "invalid symmetry tolerances");
    const bool supplied = r.mode == Mode::Explicit;
    require(m.d == 3 || supplied || r.mode == Mode::Fixed,
            "use fixed or explicit spin actions outside three ambient dimensions");
    Space space{r.max_bytes};
    space.keep(checked_product(m.d, m.d), checked_product(m.sites.size() + 8, sizeof(T)),
               "symmetry maps");
    std::vector<Vec3> fields;
    Model geo = geometry(model, m, fields);
    Prepared empty;
    empty.model = &geo;
    symmetry_detail::Input input(empty);
    input.classical_fields = &fields;
    input.thermal = true;
    SymmetryInfo info;
    auto list = symmetry_detail::candidates(input, geo, l, info);
    info.candidates = list.size();
    auto id = SymmetryGenerator{};
    for (int i = 0; i < 3; ++i)
        id.rotation[i][i] = 1;
    std::set<std::vector<int>> known;
    json actions = json::array();
    for (int pos = -1; pos < int(list.size()); ++pos) {
        auto &g = pos < 0 ? id : list[pos];
        try {
            symmetry_detail::require(!g.antiunitary || r.antiunitary, "antiunitary_disabled");
            auto op = symmetry_detail::map_geometry(input, geo, g, l, pos < 0).op;
            std::vector<int> key;
            for (auto &row : op.rotation)
                key.insert(key.end(), row.begin(), row.begin() + geo.dimension);
            for (int i = 0; i < int(op.basis_map.size()); ++i) {
                key.push_back(op.basis_map[i]);
                for (int shift : op.basis_shift[i] - op.basis_shift[0])
                    key.push_back(shift);
            }
            if (!supplied && known.contains(key))
                continue;
            auto spin = identity<T>(m.d);
            if (pos >= 0 && supplied)
                spin = tensor_of<T>(explicit_spin.at(pos), m.d);
            else if (g.spin)
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        Real v = (*g.spin)(i, j);
                        if (std::abs(v - std::round(v)) < 64 * std::numeric_limits<Real>::epsilon())
                            v = std::round(v);
                        if constexpr (std::is_same_v<T, Real>)
                            spin[i][j] = v;
                        else {
                            symmetry_detail::require(v == 0 || v == 1 || v == -1,
                                                     "nonintegral_action");
                            spin[i][j] = int(v);
                        }
                    }
            verify(m, markers, op, spin, tol, space);
            if (!known.insert(key).second)
                continue;
            if (known.size() > r.max_operations)
                throw std::length_error("classical symmetry exceeds max_operations");
            space.keep(1,
                       sizeof(op) + sizeof(int) * key.size() +
                           (sizeof(int) + sizeof(Cell)) *
                               (op.term_map.size() + op.basis_map.size()),
                       "symmetry operations");
            if (inspect)
                actions.push_back({{"rotation", op.rotation},
                                   {"basis_map", op.basis_map},
                                   {"basis_shift", op.basis_shift},
                                   {"term_map", op.term_map},
                                   {"term_shift", op.term_shift},
                                   {"spin", encode(spin)}});
            info.operations.push_back(std::move(op));
        } catch (const Rejection &e) {
            if (supplied || pos < 0)
                throw std::invalid_argument("classical symmetry generator " + g.name + ": " +
                                            e.reason);
            ++info.rejected[e.reason];
        }
    }
    require(!r.require_reduction || known.size() > 1, "no nontrivial verified lattice map");
    info.lattice_maps = known.size();
    info.bytes = space.peak;
    info.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    r.report("thermal", info);
    auto &report = m.info["symmetry"] = reports["thermal"];
    report.erase("hamiltonian_actions");
    report.erase("internal_actions");
    report["probe_policy"] = "invariant";
    if (inspect)
        report["operations"] = std::move(actions);
    // Independently verified maps are enough for post-enumeration reuse.
    // Counting stabilizers requires a closed group of distinct term maps.
    // Different permutations of unused sites can induce the same map.
    m.orbits =
        cfg.limits.thermal_orbits && info.operations.size() > 1 &&
        symmetry_detail::closed_term_group_size(info, geo.dimension) == info.operations.size();
    m.group = std::move(info);
}

template void symmetry_plan(const json &, const Settings &, PreparedSpins<Real> &, bool,
                            const std::vector<Marker> &);
#ifdef GLC_WITH_EXACT
template void symmetry_plan(const json &, const Settings &, PreparedSpins<mpq_class> &, bool,
                            const std::vector<Marker> &);
#endif
} // namespace glc::classical
