#include "cluster_geometry.hpp"
#include "local_subsets.hpp"
#include "nlce_cuda.hpp"
#include "renyi_cuts.hpp"
#include "symmetry_internal.hpp"
#include <chrono>
#include <numeric>
#include <set>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::experimental {
namespace nlce_detail {
using Kind = Scheme::Kind;
using Order = Scheme::Ordering;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

Site move_site(Site a, Cell d) {
    a.cell = a.cell + d;
    return a;
}
Link move_link(Link a, Cell d) {
    return {move_site(a[0], d), move_site(a[1], d)};
}
Link ordered(Link a) {
    if (a[1] < a[0])
        std::swap(a[0], a[1]);
    return a;
}
Link periodic(Link a) {
    a = ordered(a);
    return move_link(a, Cell{} - a[0].cell);
}
std::pair<Unit, Cell> normalize(Unit u) {
    for (auto &a : u)
        a = ordered(a);
    std::sort(u.begin(), u.end());
    Cell base = u.front()[0].cell;
    for (auto &a : u)
        a = move_link(a, Cell{} - base);
    return {u, base};
}

Matrix reverse(const Matrix &a, int d) {
    Matrix b(a.rows(), a.cols());
    const int e = int(a.rows()) / d;
    for (int i = 0; i < a.rows(); ++i)
        for (int j = 0; j < a.cols(); ++j)
            b(i / d + e * (i % d), j / d + e * (j % d)) = a(i, j);
    return b;
}

struct Probe {
    std::vector<Site> sites;
    const Action *op;
    bool correlation;
    int index, matrix_color, reversed_color;
    const FactoredOperator *source;
};

Real one_norm(const Matrix &v) {
    return v.cwiseAbs().colwise().sum().maxCoeff();
}

// Sufficient certificates on individual factors. A cancellation between
// factors can hide an extra symmetry but cannot create a false certificate.
void describe(Action &a, const FactoredOperator &t, int d) {
    a.source = &t;
    a.dimension = d;
    for (const auto &f : t.factors) {
        if (f.c == Complex{} || !f.left.nonzeros() || !f.right.nonzeros())
            continue;
        a.zero = false;
        auto classify = [&](const LocalMatrix &v) {
            bool even = true, odd = true, real = true, imag = true;
            for (int j = 0; j < v.cols(); ++j)
                v.column(j, [&](int i, Complex z) {
                    a.diagonal &= i == j;
                    real &= z.imag() == 0;
                    imag &= z.real() == 0;
                    const auto other = v(v.rows() - 1 - i, v.cols() - 1 - j);
                    even &= z == other;
                    odd &= z == -other;
                });
            return std::pair{even ? 1 : odd ? -1 : 0, real ? 0 : imag ? 1 : -1};
        };
        auto [l, x] = classify(f.left);
        auto [r, y] = classify(f.right);
        a.flip &= l * r == 1;
        a.real &= x >= 0 && y >= 0 && (x == y ? f.c.imag() == 0 : f.c.real() == 0);
    }
}

// Never materialize a dense product to decide whether it is sparse.
// Bound retained columns before allocation. A cache miss always uses the
// same exact accumulation and zero tests as a cache hit.
Size cache_columns(Action &a, Size available) {
    const Size d = a.dimension;
    Size bytes = product(d + 1, sizeof(Size));
    if (a.zero || bytes > available)
        return 0;
    Size remaining = std::min((available - bytes) / sizeof(Action::Item), product(d, 64));
    Size nnz = 0;
    for (auto &f : a.source->factors) {
        if (f.c == Complex{})
            continue;
        Size count = product(f.left.nonzeros(), f.right.nonzeros());
        if (count > remaining)
            return 0;
        remaining -= count;
        nnz += count;
    }
    a.offsets.reserve(d + 1);
    a.items.reserve(nnz);
    a.offsets.push_back(0);
    for (int x = 0; x < a.dimension; ++x) {
        const auto col = a.source->column(x);
        Real sum = 0;
        for (const auto &[y, z] : col)
            sum += std::abs(z);
        a.norm = std::max(a.norm, sum);
        a.items.insert(a.items.end(), col.begin(), col.end());
        a.offsets.push_back(a.items.size());
    }
    return plus(bytes, product(nnz, sizeof(Action::Item)));
}

// Absolute positions are kept for measured operators. Link lookup alone
// uses the unordered translation class. All factors on a pair count once.
struct Inventory {
    const CompiledModel &model;
    const NLCERequest &request;
    std::vector<const Action *> local;
    std::map<Link, const Action *> links;
    std::vector<Probe> probes;
    std::map<KernelKey, int> colors;
    std::map<int, Action> actions;
    std::map<Link, std::array<int, 2>> edge;
    std::vector<int> vertex;
    Size factored = 0;
    int count, dim;

    int intern(KernelKey key) {
        return colors.try_emplace(std::move(key), int(colors.size() + 1)).first->second;
    }
    int color(const LocalMatrix &v) {
        if (v.nonzeros() * 4 > v.size())
            return color(v.dense());
        KernelKey key{-2, Real(v.rows()), Real(v.cols())};
        for (int j = 0; j < v.cols(); ++j)
            v.column(j, [&](int i, Complex z) {
                key.insert(key.end(), {Real(j), Real(i), z.real(), z.imag()});
            });
        return intern(std::move(key));
    }
    int color(const Matrix &v) {
        KernelKey key;
        append_matrix(key, v);
        return intern(std::move(key));
    }
    // Use exact local matrix identities and both oriented endpoint dimensions.
    // The negative prefix separates sums of products from matrix keys. The
    // source column routine sums products exactly, independent of factor order.
    int factor_color(const FactoredOperator *t, int left, int right, bool swap) {
        KernelKey key{-1, Real(swap ? right : left), Real(swap ? left : right)};
        std::vector<std::array<Real, 4>> terms;
        if (t)
            for (const auto &f : t->factors)
                if (f.c != Complex{} && f.left.nonzeros() && f.right.nonzeros())
                    terms.push_back({Real(color(swap ? f.right : f.left)),
                                     Real(color(swap ? f.left : f.right)), f.c.real(), f.c.imag()});
        std::sort(terms.begin(), terms.end());
        for (auto &term : terms)
            key.insert(key.end(), term.begin(), term.end());
        return intern(std::move(key));
    }
    std::array<int, 2> make(const FactoredOperator *t, int left, int right = 0, bool corr = false) {
        Size d = product(left, right ? right : 1);
        check(d <= Size(std::numeric_limits<int>::max()), "operator dimension exceeds index range");
        if (t) {
            check(t->filters.empty() && t->left_dimension() == left, "probe dimension mismatch");
            // Ordered correlations may be non-Hermitian. Validate their shape
            // too, before using either factor in a graph key or an action.
            for (const auto &f : t->factors)
                check(f.left.rows() == left && f.left.cols() == left && f.right.rows() == right &&
                          f.right.cols() == right && f.left.allFinite() && f.right.allFinite() &&
                          std::isfinite(f.c.real()) && std::isfinite(f.c.imag()),
                      "invalid probe factor or dimension mismatch");
            if (!corr)
                t->validate();
        }
        const auto &limits = request.limits;
        // Retain the dense fast path for small pairs. A 64 by 64 matrix
        // occupies 128 KiB with the usual extended-precision Complex.
        if (right && d > 64) {
            int tag = factor_color(t, left, right, false);
            auto [it, added] = actions.try_emplace(tag);
            if (added && t) {
                ++factored;
                auto &a = it->second;
                describe(a, *t, int(d));
            }
            return {tag, factor_color(t, left, right, true)};
        }
        check(d <= limits.max_dense_workspace_bytes / sizeof(Complex) / d,
              "dense local operator exceeds byte limit");
        Matrix v = Matrix::Zero(d, d);
        if (t)
            for (int x = 0; x < int(d); ++x)
                for (auto [y, z] : t->column(x))
                    v(y, x) = z;
        check(v.allFinite(), "nonfinite local operator");
        LocalMatrix matrix(v);
        int tag = color(matrix), reversed = right ? color(LocalMatrix(reverse(v, left))) : tag;
        auto [it, added] = actions.try_emplace(tag);
        if (added) {
            auto &a = it->second;
            a.dimension = int(d);
            a.zero = (v.array() == Complex{}).all();
            a.real = v.imag().isZero(0);
            a.diagonal = v.isDiagonal(0);
            a.flip = v == v.reverse();
            a.norm = one_norm(v);
            a.local = std::move(matrix);
        }
        return {tag, reversed};
    }
    void valid(Site s) const {
        check(s.basis >= 0 && s.basis < count, "unknown site");
        for (int k = 0; k < 3; ++k)
            check(std::abs(int64_t(s.cell[k])) <= std::numeric_limits<int>::max() / 512 &&
                      (k < dim || !s.cell[k]),
                  "invalid site shift");
    }
    void declare(Link a) {
        valid(a[0]);
        valid(a[1]);
        check(a[0] != a[1], "self link");
        links.try_emplace(periodic(a));
    }
    Inventory(const CompiledModel &m, const NLCERequest &r)
        : model(m), request(r), count(int(m.model.sites.size())), dim(m.model.dimension) {
        std::vector<const FactoredOperator *> onsite(count);
        for (auto &l : r.declared)
            declare(l);
        for (auto &t : m.terms) {
            if (t.sites.size() == 1) {
                onsite[t.sites[0].basis] = &t;
            } else {
                Link l{t.sites[0], t.sites[1]};
                declare(l);
                check(l == ordered(l), "noncanonical compiled link");
                edge[periodic(l)] = make(&t, m.model.sites[l[0].basis].dimension(),
                                         m.model.sites[l[1].basis].dimension());
            }
        }
        for (int i = 0; i < count; ++i) {
            int tag = make(onsite[i], m.model.sites[i].dimension())[0];
            vertex.push_back(tag);
            local.push_back(&actions.at(tag));
        }
        auto add_probes = [&](const std::vector<LocalProbe> &ops, bool corr, bool timed) {
            std::set<std::string> names;
            int component = 0;
            for (int i = 0; i < int(ops.size()); ++i) {
                check(!ops[i].name.empty() && names.insert(ops[i].name).second &&
                          !ops[i].components.empty(),
                      "expected distinct nonempty operator names and components");
                for (auto &c : ops[i].components) {
                    const auto &a = c.op;
                    check(c.position.allFinite() && (a.sites.size() == 1 || a.sites.size() == 2),
                          "invalid probe support");
                    for (auto s : a.sites)
                        valid(s);
                    int right = 0;
                    if (a.sites.size() == 2) {
                        declare({a.sites[0], a.sites[1]});
                        right = local[a.sites[1].basis]->dimension;
                    }
                    auto tags = make(&a, local[a.sites[0].basis]->dimension, right, corr || timed);
                    int index = corr ? component++ : i + (timed ? int(r.means.size()) : 0);
                    probes.push_back(
                        {a.sites, &actions.at(tags[0]), corr, index, tags[0], tags[1], &a});
                }
            }
        };
        add_probes(r.means, false, false);
        add_probes(r.time_probes, false, true);
        add_probes(r.correlations, true, false);
        if (r.susceptibilities)
            for (auto [a, b] : *r.susceptibilities)
                check(a < r.means.size() && b < r.means.size(), "unknown susceptibility index");
        for (auto &[key, v] : links) {
            if (!edge.contains(key))
                edge[key] =
                    make(nullptr, local[key[0].basis]->dimension, local[key[1].basis]->dimension);
            v = &actions.at(edge.at(key)[0]);
        }
    }
};

std::vector<Unit> cover(const Inventory &m, const Scheme &s, Size &residual) {
    std::vector<Unit> units;
    std::set<Link> used;
    for (auto u : s.units) {
        check(!u.empty(), "empty unit");
        for (auto &link : u) {
            m.valid(link[0]);
            m.valid(link[1]);
            auto key = periodic(link);
            check(m.links.contains(key), "unit refers to an undeclared link");
            check(used.insert(key).second, "a link has multiple translated owners");
        }
        std::set<Site> reached{u.front()[0]};
        Size last;
        do {
            last = reached.size();
            for (auto &l : u)
                if (reached.contains(l[0]) || reached.contains(l[1]))
                    reached.insert(l.begin(), l.end());
        } while (reached.size() != last);
        for (auto &l : u)
            check(reached.contains(l[0]), "disconnected unit");
        units.push_back(normalize(u).first);
    }
    for (auto &[l, v] : m.links)
        if (!used.contains(l)) {
            check(s.kind == Kind::bonds || s.remaining_bonds,
                  "uncovered link between sites " + std::to_string(l[0].basis) + " and " +
                      std::to_string(l[1].basis) + ". Use sites, bonds, or remaining='bonds'");
            if (s.kind != Kind::bonds)
                ++residual;
            units.push_back({l});
        }
    return units;
}

// Encode adjacency by sharing one auxiliary marker for each translated
// physical link. This lets sites, cells and units use the same exact
// connected-support growth and connected-child iterator as thermal GLC.
SupportGeometry geometry(const Inventory &m, Kind kind, const std::vector<Unit> &units) {
    SupportGeometry g;
    if (kind == Kind::sites || kind == Kind::cells) {
        bool cells = kind == Kind::cells;
        int n = cells ? 1 : m.count;
        for (int i = 0; i < n; ++i)
            g.terms.push_back({{{{}, i}}});
        for (auto &[l, v] : m.links) {
            if (cells && l[0].cell == l[1].cell)
                continue;
            for (auto &a : l)
                g.terms[cells ? 0 : a.basis].sites.push_back({Cell{} - a.cell, n});
            ++n;
        }
    } else
        for (auto &u : units) {
            std::set<Site> sites;
            for (auto &l : u)
                sites.insert(l.begin(), l.end());
            g.terms.push_back({{sites.begin(), sites.end()}});
        }
    return g;
}

// Means (including the operators used for Kubo derivatives) are sums over
// translations. Test each named operator's exact multiset in the fixed local
// bases. A reversed bond needs the matrix with exchanged tensor factors.
bool preserves_probes(const Inventory &m, const PermutationSymmetry &op) {
    std::multimap<std::pair<int, Link>, const Probe *> remaining;
    for (auto &p : m.probes)
        remaining.emplace(std::pair{p.index, periodic({p.sites.front(), p.sites.back()})}, &p);
    for (auto &p : m.probes) {
        Link l{transform_site(op, p.sites.front()), transform_site(op, p.sites.back())};
        auto [begin, end] = remaining.equal_range({p.index, periodic(l)});
        auto match = std::find_if(begin, end, [&](auto &candidate) {
            const auto &q = *candidate.second;
            if ((l[1] < l[0]) == (q.sites.back() < q.sites.front()))
                return p.matrix_color == q.matrix_color;
            return p.reversed_color == q.matrix_color;
        });
        if (match == end)
            return false;
        remaining.erase(match);
    }
    return true;
}

bool rotates_spins(const NLCERequest &r) {
    return r.spatial && r.limits.symmetry &&
           (r.limits.symmetry->mode == SymmetryRequest::Mode::Axial ||
            r.limits.symmetry->mode == SymmetryRequest::Mode::SpinSpace);
}

bool explicit_images(const NLCERequest &r) {
    // Ordered covariances carry component identities and displacements.
    return !r.correlations.empty() || ((!r.weight_reuse || rotates_spins(r)) && r.uniform_count());
}

SymmetryInfo spatial(const Inventory &m, Kind kind, const NLCERequest &r, NLCEResult &out) {
    SymmetryInfo result;
    if (!r.spatial || (kind == Kind::rectangles && !rotates_spins(r)))
        return result;
    if (!spglib_available()) {
        check(!rotates_spins(r), "spin rotation symmetry requires spglib");
        out.spatial_note = "no spglib, using translations";
        return result;
    }
    std::vector<PermutationSymmetry> ops;
    if (rotates_spins(r)) {
        // Verify the Hamiltonian alone. A measured operator need not be
        // invariant or belong to a closed multiplet of requested probes.
        LocalRequest trial;
        trial.thermal = true;
        trial.limits = r.limits;
        auto request = std::make_shared<SymmetryRequest>(*r.limits.symmetry);
        request->max_bytes = std::min(request->max_bytes, r.limits.max_support_workspace_bytes);
        trial.limits.symmetry = request;
        auto verified = symmetry_detail::local_plan(m.model, trial);
        result.bytes = verified.bytes;
        ops = std::move(verified.operations);
        out.spatial_note = request->mode == SymmetryRequest::Mode::SpinSpace
                               ? "verified spin_space rotations"
                               : "verified axial spin rotations";
    } else {
        auto grid = m.model.geometry();
        for (int i = 0; i < m.count; ++i)
            grid.atoms[i].twice_spin = m.vertex[i];
        try {
            ops = spatial_operations(grid, r.limits.symmetry_geometry_tolerance);
        } catch (const std::exception &e) {
            out.spatial_note = std::string("using translations: ") + e.what();
            return result;
        }
        PermutationSymmetry identity;
        for (int i = 0; i < 3; ++i)
            identity.rotation[i][i] = 1;
        for (int a = 0; a < m.count; ++a) {
            identity.basis_map.push_back(a);
            identity.basis_shift.push_back({});
        }
        ops.insert(ops.begin(), identity);
    }
    std::map<Unit, int> lookup;
    for (auto &u : out.units)
        lookup.emplace(u, int(lookup.size()));
    std::set<std::vector<int>> seen;
    const bool check_probes = !explicit_images(r) && !m.probes.empty();
    for (auto op : ops) {
        auto image = [&](Link l) {
            return Link{transform_site(op, l[0]), transform_site(op, l[1])};
        };
        bool ok = true;
        if (!rotates_spins(r))
            for (int a = 0; a < m.count; ++a)
                ok &= m.vertex[a] == m.vertex.at(op.basis_map[a]);
        for (auto &[l, e] : m.edge) {
            auto target = image(l);
            auto it = m.edge.find(periodic(target));
            if (it == m.edge.end() ||
                (!rotates_spins(r) && it->second[target[1] < target[0]] != e[0])) {
                ok = false;
                break;
            }
        }
        if (!ok)
            continue;
        op.term_map.clear();
        op.term_shift.clear();
        if (kind == Kind::sites) {
            op.term_map = op.basis_map;
            op.term_shift = op.basis_shift;
        } else if (kind == Kind::cells || kind == Kind::rectangles) {
            // Boxes must map to boxes in the lattice coordinates.
            if (kind == Kind::rectangles)
                for (int i = 0; i < m.dim; ++i) {
                    int norm = 0;
                    for (int j = 0; j < m.dim; ++j)
                        norm += std::abs(op.rotation[i][j]);
                    ok &= norm == 1;
                }
            for (auto &s : op.basis_shift)
                ok &= s == op.basis_shift.front();
            op.term_map = {0};
            op.term_shift = {op.basis_shift.front()};
        } else
            for (auto u : out.units) {
                for (auto &l : u)
                    l = image(l);
                auto [v, base] = normalize(u);
                if (!lookup.contains(v)) {
                    ok = false;
                    break;
                }
                op.term_map.push_back(lookup.at(v));
                op.term_shift.push_back(base);
            }
        if (!ok || op.term_map.empty() || (check_probes && !preserves_probes(m, op)))
            continue;
        std::vector<int> key = op.term_map;
        for (auto shift : op.term_shift)
            for (int x : shift - op.term_shift.front())
                key.push_back(x);
        for (int i = 0; i < m.dim; ++i)
            for (int j = 0; j < m.dim; ++j)
                key.push_back(op.rotation[i][j]);
        if (seen.insert(key).second)
            result.operations.push_back(std::move(op));
    }
    if (result.operations.size() > 1 && !symmetry_detail::closed_term_group_size(result, m.dim)) {
        out.spatial_note = "incomplete action group, using translations";
        result.operations.clear();
    }
    if (rotates_spins(r) && r.limits.symmetry->require_reduction)
        check(result.operations.size() > 1, "no spin symmetry reduction for this covering");
    for (const auto &op : result.operations)
        if (op.action && op.action->anti)
            ++out.antiunitary_operations;
    out.spatial_operations = std::max<Size>(1, result.operations.size());
    return result;
}

// Weight equivalence is finer than spectral equivalence. A record has a
// single order, an extensive raw measurement and a subtraction recipe.
using Children = std::map<Size, Size>;
using WeightKey = std::tuple<int, Size, Signature, Children>;
struct Record {
    int grade;
    Size multiplicity;
    Size job, measurement;
    Children children;
    Size embeddings;
    Values weight;
};

// The representative maps to a physical image followed by canonical translation.
// Keep the slot order of the representative even when a bond reverses.
struct Image {
    const PermutationSymmetry *op = nullptr;
    Cell shift{};
    Size record = 0;
    Site operator()(Site site) const {
        return op ? move_site(transform_site(*op, site), Cell{} - shift) : site;
    }
};

struct Planner {
    const NLCERequest &r;
    const FiniteSolver &solver;
    const State *state;
    std::optional<Model> cut_geometry;
    std::optional<CutGeometry> cuts;
    Inventory m;
    NLCEResult out;
    std::vector<Record> records;
    std::map<WeightKey, Size> weights;
    std::vector<Job> jobs;
    std::unordered_map<GraphKey, Size, GraphHash> cache;
    Size retained = 0;
    explicit Planner(const CompiledModel &cm, const NLCERequest &req, const FiniteSolver &solver,
                     const State *state)
        : r(req), solver(solver), state(state), m(cm, req) {
        if (state) {
            out.spatial_note = "state measurement uses translated placements";
            if (!state->evolving()) {
                cut_geometry.emplace(cut_model(cm, state->planes));
                cuts.emplace(*cut_geometry, state->planes);
            }
        }
        out.physical_spins = cm.physical_spins;
        for (int i = 0; i <= r.order; ++i) {
            out.orders.emplace_back();
            out.orders.back().order = i;
        }
    }
    void reserve(Size bytes) {
        retained = plus(retained, bytes);
        check(retained <= r.limits.max_support_workspace_bytes,
              "cluster inventory exceeds max_support_workspace_bytes");
    }

    // The factored actions in the solver borrow these operators. A probe
    // component fixes its physical endpoints, hence the inverse endpoints
    // are unique for a given action, independent of the cluster translation.
    struct Pullback {
        FactoredOperator op;
        int color;
    };
    std::map<std::shared_ptr<const SymmetryAction>, std::map<const Probe *, Pullback>> pulled;

    int pull(const SymmetryAction &action, Pullback &item, const Probe &p, int a, int b) {
        auto &op = item.op;
        op.sites = p.sites;
        auto rotate = [&](const LocalMatrix &matrix, int site) {
            const Matrix &u = action.frame.at(site);
            check(matrix.rows() == u.rows(), "inconsistent rotated probe dimension");
            Matrix rotated = u.adjoint() * matrix.dense() * u;
            if (action.anti)
                rotated = rotated.conjugate();
            return LocalMatrix(std::move(rotated));
        };
        const Size left = m.local.at(a)->dimension, right = b < 0 ? 0 : m.local.at(b)->dimension;
        const Size entries = plus(product(left, left), product(right, right));
        const Size d = product(left, right ? right : 1);
        const Size keys = right && d > 64 ? 0 : product(3, product(d, d));
        const Size factors = product(p.source->factors.size(), product(2, entries));
        reserve(plus(256, product(sizeof(Complex), plus(factors, keys))));
        for (const auto &f : p.source->factors)
            op.factors.push_back({symmetry_detail::conjugate(f.c, action.anti), rotate(f.left, a),
                                  b < 0 ? LocalMatrix{} : rotate(f.right, b)});
        return m.make(&op, left, right, p.correlation || p.index >= int(r.means.size()))[0];
    }

    template <class Subclusters>
    Size add(int grade, const std::vector<Site> &sites, const std::vector<Link> *selected,
             Size multiplicity, bool representative, Subclusters subclusters, Image image = {}) {
        check(!sites.empty(), "empty finite problem");
        auto &stats = out.orders.at(grade);
        check(sites.size() < std::numeric_limits<Size>::digits,
              "cluster Hilbert space exceeds addressability");
        int n = int(sites.size());
        auto &multiples = stats.sizes[sites.size()];
        multiples = plus(multiples, multiplicity);
        stats.translated = plus(stats.translated, multiplicity);
        stats.representatives += representative;
        stats.largest_sites = std::max(stats.largest_sites, sites.size());
        Size spins = 0, d = 1;
        Graph g;
        g.edges.assign(n, std::vector<int>(n));
        std::map<Site, int> position;
        for (int i = 0; i < n; ++i) {
            auto a = sites[i].basis;
            position[sites[i]] = i;
            g.vertices.push_back(m.vertex.at(a));
            auto &s = m.model.model.sites[a];
            spins = plus(spins, s.physical_spins.value_or(0));
            d = product(d, s.dimension());
        }
        if (out.physical_spins)
            stats.largest_spins = std::max(spins, stats.largest_spins);
        stats.dimension = std::max(stats.dimension, d);
        if (!r.inspect) {
            check(d <= Size(std::numeric_limits<int>::max()),
                  "ED dimension exceeds index range at order " + std::to_string(grade));
            check(!r.limits.max_states || d <= *r.limits.max_states,
                  "finite space exceeds max_states at order " + std::to_string(grade));
        }
        std::set<Link> present;
        std::vector<Entry> entries;
        for (int i = 0; i < n; ++i) {
            auto &v = m.local.at(sites[i].basis);
            if (!v->zero)
                entries.push_back({i, -1, v});
        }
        auto connect = [&](Link l) {
            l = ordered(l);
            auto key = periodic(l);
            int i = position.at(l[0]), j = position.at(l[1]);
            auto colors = m.edge.at(key);
            g.edges[i][j] = colors[0];
            g.edges[j][i] = colors[1];
            present.insert(l);
            auto &v = m.links.at(key);
            if (!v->zero)
                entries.push_back({i, j, v});
        };
        if (selected) {
            for (auto &l : *selected)
                connect(l);
        } else
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j) {
                    Link l{sites[i], sites[j]};
                    if (m.links.contains(periodic(l)))
                        connect(l);
                }
        CanonicalGraph canonical;
        if (r.graphs)
            canonical = canonical_graph(g);
        else {
            canonical.order.resize(n);
            std::iota(canonical.order.begin(), canonical.order.end(), 0);
        }
        std::vector<int> idx(n);
        for (int i = 0; i < n; ++i)
            idx[canonical.order[i]] = i;
        Size id = jobs.size();
        // A spatial image uses the very same support in the representative
        // frame. This reuse also works when graph isomorphism is disabled.
        if (image.op)
            id = records.at(image.record).job;
        else if (r.graphs)
            id = cache.try_emplace(std::move(canonical.key), id).first->second;
        if (id == jobs.size()) {
            ++stats.solves;
            reserve(plus(512, product(Size(n), 128 + n * sizeof(int))));
            auto &job = jobs.emplace_back();
            job.grade = grade;
            job.state = state;
            auto &h = job.h;
            h.size = d;
            h.graph.edges.assign(n, std::vector<int>(n));
            for (int i : canonical.order) {
                h.dims.push_back(m.local[sites[i].basis]->dimension);
                h.graph.vertices.push_back(g.vertices[i]);
                for (int j = 0; j < n; ++j)
                    h.graph.edges[idx[i]][idx[j]] = g.edges[i][j];
            }
            for (auto e : entries) {
                e.i = idx[e.i];
                if (e.j >= 0)
                    e.j = idx[e.j];
                h.terms.push_back(e);
                h.diagonal &= e.op->diagonal;
            }
        }
        Measurement meas;
        meas.anti = image.op && image.op->action->anti && !m.probes.empty();
        if (state && state->evolving()) {
            reserve(product(n, sizeof(int)));
            for (int i : canonical.order)
                meas.basis_sites.push_back(sites[i].basis);
        }
        if (cuts) {
            std::vector<Site> ordered_sites;
            for (int i : canonical.order)
                ordered_sites.push_back(sites[i]);
            meas.cuts = cuts->weights(ordered_sites);
            reserve(plus(product(96, meas.cuts.size()), product(384, state->indices.size())));
        }
        // Match probes on the physical placement. Only the operator factors
        // are pulled back to the solved basis. Origins, component indices
        // and the subtraction recipe all stay in physical coordinates.
        std::vector<Site> mapped;
        if (image.op) {
            position.clear();
            for (int i = 0; i < n; ++i)
                position[mapped.emplace_back(image(sites[i]))] = i;
            std::set<Link> links;
            for (const auto &l : present)
                links.insert(ordered({image(l[0]), image(l[1])}));
            present.swap(links);
        }
        const auto &physical = image.op ? mapped : sites;
        for (auto &p : m.probes)
            for (int i = 0; i < n; ++i) {
                if (physical[i].basis != p.sites.front().basis)
                    continue;
                auto shift = physical[i].cell - p.sites.front().cell;
                int j = -1;
                if (p.sites.size() == 2) {
                    auto b = move_site(p.sites[1], shift);
                    if (!present.contains(ordered({physical[i], b})))
                        continue;
                    j = position.at(b);
                }
                int color = p.matrix_color;
                if (image.op) {
                    const auto &action = image.op->action;
                    auto [it, fresh] = pulled[action].try_emplace(&p);
                    if (fresh)
                        it->second.color = pull(*action, it->second, p, sites[i].basis,
                                                j < 0 ? -1 : sites[j].basis);
                    color = it->second.color;
                }
                meas.ops.push_back({{idx[i], j < 0 ? -1 : idx[j], &m.actions.at(color)},
                                    p.index,
                                    shift,
                                    p.correlation,
                                    color});
            }

        // Induced sites and selected bonds have graph-intrinsic children:
        // restricting the coloured graph and its insertions to a connected
        // vertex/edge subset commutes with the isomorphism. Other schemes
        // can have different partitions of exactly the same Hamiltonian.
        const bool reuse = r.weight_reuse && r.graphs && r.correlations.empty();
        const bool intrinsic = r.scheme.kind == Kind::sites || r.scheme.kind == Kind::bonds;
        Children children;
        Size embeddings = 0;
        auto collect = [&](Size sub, Size count = 1) {
            check(sub < records.size(), "children must precede parents");
            auto [it, created] = children.try_emplace(sub, 0);
            if (created)
                reserve(64);
            it->second = plus(it->second, count);
            embeddings = plus(embeddings, count);
        };
        if (!intrinsic)
            subclusters(collect);
        // Keep the historical children count before coalescing identical
        // weights. With probes this includes each spatial image.
        const Size copies = m.probes.empty() ? 1 : multiplicity;
        if (reuse) {
            WeightKey key{grade, id, signature(meas), children};
            auto [it, fresh] = weights.try_emplace(std::move(key), records.size());
            if (!fresh) {
                auto &other = records[it->second];
                other.multiplicity = plus(other.multiplicity, multiplicity);
                stats.children = plus(stats.children, product(copies, other.embeddings));
                retained -= product(children.size(), 64);
                return it->second;
            }
            reserve(plus(160, plus(product(64, children.size()),
                                   product(meas.ops.size(), sizeof(InsertionKey)))));
        }
        if (intrinsic)
            subclusters(collect);
        stats.children = plus(stats.children, product(copies, embeddings));
        stats.subtractions = plus(stats.subtractions, children.size());
        ++stats.weights;

        auto &job = jobs[id];
        Size measurement = 0;
        if (state || !m.probes.empty() || job.measurements.empty()) {
            measurement = job.measurements.size();
            reserve(plus(128, product(meas.ops.size(), sizeof(Insertion))));
            Size corr = std::count_if(meas.ops.begin(), meas.ops.end(),
                                      [](auto &v) { return v.correlation; });
            job.width = std::max(job.width, plus(r.uniform_count(), corr));
            // Account for the raw values, subtraction weights and cached matrix elements.
            Size extra = plus(response_count(r), product(corr, corr));
            reserve(product(product(3, extra), plus(112, product(r.points(), sizeof(Complex)))));
            reserve(product(product(3, r.time_pairs.size()),
                            plus(112, product(r.times.size(), sizeof(Complex)))));
            job.measurements.push_back(std::move(meas));
        }
        const Size points = state && state->evolving() ? state->points() : r.points();
        const Size channels = plus(4, r.means.size());
        // Charge sweeps cache the shifted thermodynamics separately for each
        // measurement signature, in addition to the raw and linked rows.
        reserve(plus(128, product(product(points, sizeof(Complex)),
                                  r.charge_sweep ? product(3, channels) : channels)));
        if (state && state->thermal_cut())
            reserve(plus(384, product(points, 3 * sizeof(Complex))));
        if (state && state->evolving())
            reserve(product(channels, plus(256, product(points, 2 * sizeof(Complex)))));
        records.push_back(
            {grade, multiplicity, id, measurement, std::move(children), embeddings, {}});
        return records.size() - 1;
    }
    std::vector<Site> cells(const Cluster &c) const {
        std::vector<Site> result;
        for (auto &i : c)
            for (int a = 0; a < m.count; ++a)
                result.push_back({i.origin, a});
        return result;
    }
    void boxes(Progress progress) {
        const auto sym = spatial(m, Kind::rectangles, r, out);
        reserve(sym.bytes);
        using Box = std::array<int, 3>;
        std::map<Box, Size> index;
        std::vector<std::pair<int, Box>> list;
        auto grade = [&](Box x) -> Size {
            if (r.scheme.ordering == Order::extent)
                return *std::max_element(x.begin(), x.end());
            if (r.scheme.ordering == Order::arithmetic)
                return Size(x[0]) + x[1] + x[2] - 3;
            return product(product(x[0], x[1]), x[2]);
        };
        Box b{1, 1, 1};
        auto visit = [&](auto &&self, int k) -> void {
            if (k == m.dim) {
                check(list.size() < r.limits.cluster_limit(), "boxes exceed max_clusters");
                // Account for the sorted list, its growth and the lookup map.
                reserve(3 * sizeof(decltype(list)::value_type) + 64 + sizeof(Box));
                list.emplace_back(int(grade(b)), b);
                return;
            }
            for (; grade(b) <= Size(r.order); ++b[k])
                self(self, k + 1);
            b[k] = 1;
        };
        if (grade(b) <= Size(r.order))
            visit(visit, 0);
        std::sort(list.begin(), list.end());
        for (auto &[n, x] : list) {
            Size volume = product(product(x[0], x[1]), x[2]);
            check(volume <= Size(std::numeric_limits<Size>::digits - 1) / m.count,
                  "box Hilbert space exceeds addressability");
            Box rep = x;
            Image image;
            for (const auto &op : sym.operations) {
                Box source{1, 1, 1};
                Cell low = op.basis_shift.front();
                for (int i = 0; i < m.dim; ++i)
                    for (int j = 0; j < m.dim; ++j)
                        if (op.rotation[i][j]) {
                            source[j] = x[i];
                            if (op.rotation[i][j] < 0)
                                low[i] -= x[i] - 1;
                        }
                if (source < rep) {
                    rep = source;
                    image = {&op, low, index.at(rep)};
                }
            }
            Cluster c;
            for (int i = 0; i < rep[0]; ++i)
                for (int j = 0; j < rep[1]; ++j)
                    for (int k = 0; k < rep[2]; ++k)
                        c.push_back({0, {i, j, k}});
            Size id = add(
                n, cells(c), nullptr, 1, rep == x,
                [&](auto child) {
                    for (auto &[y, sub] : index) {
                        Size mult = 1;
                        for (int k = 0; k < 3; ++k)
                            mult *= std::max(0, x[k] - y[k] + 1);
                        if (mult)
                            child(sub, mult);
                    }
                },
                image);
            index[x] = id;
        }
        retained -= list.size() * (3 * sizeof(decltype(list)::value_type) + 64 + sizeof(Box));
        if (progress)
            for (auto &row : out.orders)
                if (row.translated)
                    progress(row.order, row.translated);
    }
    void build(Progress progress) {
        auto start = Clock::now();
        Kind kind = r.scheme.kind;
        bool grouped = kind == Kind::bonds || kind == Kind::units;
        if (kind == Kind::rectangles)
            boxes(progress);
        else {
            std::vector<Size> singletons;
            if (grouped) {
                out.units = cover(m, r.scheme, out.residual);
                out.unit_incidence.resize(m.count);
                for (auto &u : out.units) {
                    std::set<Site> vertices;
                    for (auto &l : u)
                        vertices.insert(l.begin(), l.end());
                    for (auto &v : vertices)
                        ++out.unit_incidence[v.basis];
                }
            }
            auto g = geometry(m, kind, out.units);
            auto sym = spatial(m, kind, r, out);
            reserve(sym.bytes);
            if (grouped)
                for (int a = 0; a < m.count; ++a) {
                    int rep = a;
                    Image image;
                    if (rotates_spins(r))
                        for (const auto &op : sym.operations)
                            for (int i = 0; i < rep; ++i)
                                if (op.basis_map[i] == a) {
                                    rep = i;
                                    image = {&op, op.basis_shift[i], singletons.at(i)};
                                }
                    singletons.push_back(
                        add(0, {{{}, rep}}, nullptr, 1, rep == a, [](auto) {}, image));
                }
            auto orbits = sym.operations.size() > 1 ? &sym : nullptr;
            EnumerationStats stats;
            std::vector<Cluster> clusters;
            if (r.order && !g.terms.empty()) {
                Limits growth = r.limits;
                growth.max_support_workspace_bytes -= retained;
                clusters = enumerate_connected_supports(g, r.order, growth, progress, stats, orbits);
            }
            // Both the packed supports and any expanded image keys coexist
            // with the plan until all proper subclusters have been located.
            Size transient = 0;
            auto temporary = [&](Size bytes) {
                reserve(bytes);
                transient += bytes;
            };
            temporary(product(clusters.capacity(), sizeof(Cluster)));
            for (auto &c : clusters)
                temporary(plus(16, product(c.capacity(), sizeof(Instance))));
            std::map<Cluster, Size> index;
            for (auto &c : clusters) {
                std::map<Cluster, Image> images;
                images.try_emplace(c);
                if (orbits)
                    for (const auto &op : sym.operations) {
                        auto v = canonicalize(g, transform_cluster(op, c));
                        images.try_emplace(std::move(v.terms),
                                           Image{rotates_spins(r) ? &op : nullptr, v.shift});
                    }
                bool expand = explicit_images(r);
                for (auto &[image, mapping] : images) {
                    bool first = image == c;
                    if (!first && !expand)
                        continue;
                    // Enumeration and the map use the same lexicographic
                    // minimum, so the representative job is already known.
                    if (mapping.op)
                        mapping.record = index.at(c);
                    const auto &support = mapping.op ? c : image;
                    std::vector<Site> sites;
                    std::vector<Link> placed;
                    if (grouped) {
                        sites = cluster_sites(g, support);
                        for (auto &i : support)
                            for (auto &l : out.units[i.term])
                                placed.push_back(move_link(l, i.origin));
                    } else if (kind == Kind::sites) {
                        for (auto &i : support)
                            sites.push_back({i.origin, i.term});
                    } else
                        sites = cells(support);
                    Size id = add(
                        int(image.size()), sites, grouped ? &placed : nullptr,
                        expand ? 1 : images.size(), first,
                        [&](auto child) {
                            if (grouped)
                                for (auto &s : sites)
                                    child(singletons.at(mapping(s).basis));
                            auto budget = (r.limits.max_support_workspace_bytes - retained) /
                                          (64 + sizeof(Instance) * image.size());
                            for (auto &sub : local_detail::local_children(
                                     g, image, budget, "max_support_workspace_bytes")) {
                                auto label = support_representative(g, std::move(sub),
                                                                    expand ? nullptr : orbits);
                                child(index.at(label));
                            }
                        },
                        mapping);
                    temporary(plus(96, product(image.size(), sizeof(Instance))));
                    index.emplace(image, id);
                }
            }
            retained -= transient;
        }
        weights.clear();
        out.factored_operators = m.factored;
        // Build optional column tables only for retained jobs, using the
        // support budget left after geometry, subtraction and measurements.
        if (!r.inspect && m.factored && r.limits.kernel_cache_bytes) {
            std::set<const Action *> used;
            for (const auto &job : jobs) {
                for (auto &a : job.h.terms)
                    if (a.op->source)
                        used.insert(a.op);
                for (auto &meas : job.measurements)
                    for (auto &a : meas.ops)
                        if (a.op->source)
                            used.insert(a.op);
            }
            Size cap = std::min(r.limits.kernel_cache_bytes,
                                r.limits.max_support_workspace_bytes - retained);
            for (auto &[tag, a] : m.actions)
                if (used.contains(&a))
                    out.operator_cache_bytes += cache_columns(a, cap - out.operator_cache_bytes);
            reserve(out.operator_cache_bytes);
        }
        for (auto &job : jobs) {
            auto &row = out.orders[job.grade];
            reserve(plan_measurements(job, r, solver, row,
                                      r.limits.max_support_workspace_bytes - retained));
            row.workspace = std::max(row.workspace, job.bytes);
            if (r.inspect && !job.planned_blocks.empty()) {
                cuda_plan(r, job);
                row.cuda_workspace = std::max(row.cuda_workspace, job.cuda_workspace);
                for (const auto &[name, count] : job.cuda_fallbacks)
                    row.cuda_fallbacks[name] += count;
            }
            if (job.sector_stream) {
                ++row.sector_streams;
                row.density_solves += job.sector_density;
                row.permutation_solves += job.permutation_sites != 0;
                row.max_permutation_sites =
                    std::max(row.max_permutation_sites, job.permutation_sites);
                for (auto [d, count] : job.planned_blocks)
                    row.planned_blocks[d] += count;
            }
            row.iterative_candidates += job.iterative_min != 0;
        }
        out.planning_seconds = elapsed(start);
    }
    void evaluate() {
        auto started = Clock::now();
        // The job owns the complete thermal trace for a graph. Admission
        // uses the sum of all workspaces in the batch, even with OpenMP.
        for (const auto &job : jobs) {
            if (job.bytes <= r.limits.max_dense_workspace_bytes)
                continue;
            std::string detail =
                "order " + std::to_string(job.grade) + " dimension " + std::to_string(job.h.size);
            if (!job.planned_blocks.empty())
                detail += " (largest projected block " +
                          std::to_string(job.planned_blocks.rbegin()->first) + ")";
            check(false, detail + " requires an estimated " + std::to_string(job.bytes) +
                             " bytes, exceeds max_local_workspace_bytes");
        }
        for (Size i = 0; i < jobs.size();) {
            Size end = i, bytes = 0;
            while (end < jobs.size() && end - i < Size(r.limits.threads) &&
                   jobs[end].bytes <= r.limits.max_dense_workspace_bytes - bytes)
                bytes += jobs[end++].bytes;
            out.peak_workspace = std::max(out.peak_workspace, bytes);
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(int(end - i)) if (end - i > 1)
#endif
            for (Size k = i; k < end; ++k) {
                try {
                    solve_measurements(jobs[k], r, solver);
                } catch (...) {
                    jobs[k].error = std::current_exception();
                }
            }
            for (; i < end; ++i) {
                auto &job = jobs[i];
                if (job.error)
                    std::rethrow_exception(job.error);
                auto &s = out.orders[job.grade];
                s.largest_sector = std::max(s.largest_sector, job.largest);
                s.sectors += job.sectors;
                if (job.gap && (!s.min_cluster_gap || *job.gap < *s.min_cluster_gap))
                    s.min_cluster_gap = job.gap;
                s.max_generators = std::max(s.max_generators, job.generators);
                s.reused_components += job.reused_components;
                s.reused_states += job.reused_states;
                for (auto [d, count] : job.dense_blocks)
                    s.dense_blocks[d] += count;
                for (auto [d, count] : job.mkl_blocks)
                    s.mkl_blocks[d] += count;
                for (const auto &[name, count] : job.mkl_routines)
                    s.mkl_routines[name] += count;
                s.cuda_workspace = std::max(s.cuda_workspace, job.cuda_workspace);
                for (auto [d, count] : job.cuda_blocks)
                    s.cuda_blocks[d] += count;
                for (const auto &[name, count] : job.cuda_routines)
                    s.cuda_routines[name] += count;
                for (const auto &[name, count] : job.cuda_fallbacks)
                    s.cuda_fallbacks[name] += count;
                for (auto [d, count] : job.iterative_blocks)
                    s.iterative_blocks[d] += count;
                s.iterative_solves += !job.iterative_blocks.empty();
                s.max_iterations = std::max(s.max_iterations, job.max_iterations);
                s.max_relative_residual =
                    std::max(s.max_relative_residual, job.max_relative_residual);
                s.dense_retries += job.dense_retries;
                s.restarts += job.restarts;
                s.projected += job.projected;
                s.label_solves += job.labels;
                s.label_responses += job.label_responses;
                s.time_direct_sums += job.time_direct_sums;
                s.time_recurrence_sums += job.time_recurrence_sums;
                s.time_moment_sums += job.time_moment_sums;
                s.kubo_direct_sums += job.kubo_direct_sums;
                s.kubo_regrouped_sums += job.kubo_regrouped_sums;
                s.kubo_direct_terms += job.kubo_direct_terms;
                s.kubo_regrouped_terms += job.kubo_regrouped_terms;
                s.batched_solves += job.batch_columns && job.batch_columns < job.h.size;
                s.batch_columns = std::max(s.batch_columns, job.batch_columns);
                s.streamed_solves += job.stream_block != 0;
                s.largest_streamed_component =
                    std::max(s.largest_streamed_component, job.stream_block);
            }
        }
        out.solve_seconds = elapsed(started);
        started = Clock::now();
        std::vector<Values> errors(out.orders.size());
        for (auto &record : records) {
            auto &w = record.weight;
            const auto &placement = jobs[record.job].measurements[record.measurement];
            w = placement.raw;
            // An antiunitary image gives the conjugate trace in the solved
            // basis, evaluated at -t for dynamics. Restore the physical
            // value before subtracting children in their own orientations.
            if (placement.anti)
                for (auto &[key, row] : w)
                    for (auto &z : row)
                        z = std::conj(z);
            Values err;
            for (auto [id, mult] : record.children)
                accumulate(w, err, records[id].weight, -Real(mult));
            finish(w, err);
            accumulate(out.orders[record.grade].increments, errors[record.grade], w,
                       Real(record.multiplicity));
        }
        for (Size i = 0; i < out.orders.size(); ++i)
            finish(out.orders[i].increments, errors[i]);
        out.subtraction_seconds = elapsed(started);
    }
};
} // namespace nlce_detail

NLCEResult nlce(const OperatorModel &model, const NLCERequest &r, Progress progress) {
    return nlce_detail::run(model, r, nullptr, std::move(progress));
}

NLCEResult nlce_detail::run(const OperatorModel &model, const NLCERequest &r, State *state,
                            Progress progress) {
    check(!state || (!r.spatial && !r.weight_reuse && !response_count(r) && r.correlations.empty()),
          "state measurements require translated placements and no thermal responses");
    check(r.time_sum == time_summation::automatic || !r.time_pairs.empty(),
          "nlce_time_sum requires equilibrium time correlations");
    check(r.kubo_sum == kubo_summation::automatic ||
              (!state && !r.ground_state && response_count(r) && !r.charge_sweep),
          "nlce_kubo_sum requires thermal susceptibilities without a charge sweep");
    if (!r.times.empty() || !r.time_probes.empty() || !r.time_pairs.empty()) {
        check(!state && !r.ground_state && r.betas.size() == 1,
              "time correlations require one equilibrium inverse temperature");
        check(!r.times.empty() && !r.time_probes.empty() && !r.time_pairs.empty(),
              "time correlations require times, probes and ordered pairs");
        for (Real t : r.times)
            check(std::isfinite(t), "invalid correlation time");
        std::set<std::pair<Size, Size>> seen;
        for (auto [a, b] : r.time_pairs) {
            check(a < r.time_probes.size() && b < r.time_probes.size(),
                  "unknown time correlation probe");
            check(seen.emplace(a, b).second, "duplicate ordered time correlation pair");
        }
    }
    auto kind = r.scheme.kind;
    if (r.spatial && r.limits.symmetry)
        check(rotates_spins(r) || r.limits.symmetry->mode == SymmetryRequest::Mode::Fixed,
              "expected fixed, axial or spin_space spatial action");
    if (rotates_spins(r)) {
        check(!state, "spin rotation symmetry is unavailable for initial states and cuts");
        for (const auto &site : model.sites)
            check(!site.spins.empty(),
                  "spin rotation symmetry requires physical spin representations");
    }
    const bool zero = kind == Kind::bonds || kind == Kind::units ||
                      (kind == Kind::rectangles && r.scheme.ordering == Order::arithmetic);
    check(r.order >= (zero ? 0 : 1) && r.order <= int(std::numeric_limits<int>::max() / 1024) &&
              product(Size(r.order) + 1, sizeof(NLCEOrder)) <= r.limits.max_support_workspace_bytes,
          "invalid order or order table exceeds max_support_workspace_bytes");
    check(kind == Kind::units ? !r.scheme.units.empty()
                              : (r.scheme.units.empty() && !r.scheme.remaining_bonds),
          "invalid scheme units");
    const bool thermal = !r.ground_state && (!state || state->thermal_cut());
    check(thermal ? !r.betas.empty() : r.betas.empty(),
          "supply a nonempty thermal grid or request the ground state");
    if (r.charge_sweep) {
        const auto &sweep = *r.charge_sweep;
        check(thermal && !state && r.correlations.empty() && r.time_probes.empty(),
              "charge sweep requires thermal equilibrium with uniform observables only");
        check(r.limits.sector_blocks, "charge sweep requires sector_blocks");
        check(!r.measurement_basis.value_or(false) && !r.batch_columns,
              "charge sweep excludes forced measurement basis and batch columns");
        check(sweep.source < r.means.size() && !sweep.shifts.empty(),
              "charge sweep requires a named observable and nonempty shifts");
        for (Real x : sweep.shifts)
            check(std::isfinite(x), "nonfinite charge shift");
        // Validate the Cartesian product before computing or allocating its rows.
        check(product(product(sweep.shifts.size(), r.betas.size()), sizeof(Complex)) <=
                  r.limits.max_support_workspace_bytes, "charge sweep grid exceeds support budget");
    }
    check(r.max_iterations > 0, "invalid nlce_max_iterations");
    if (r.solver == NLCESolver::xdiag) {
        check(r.ground_state, "XDiag requires ground_state=true");
        check(!response_count(r), "XDiag does not support static susceptibility, use solver=ed");
        check(has_xdiag(), "solver=xdiag requires a build with GLC_WITH_XDIAG=ON");
    }
    if (r.dense_solver == NLCEDenseSolver::cuda) {
        check(has_nlce_cuda(), "dense_solver=cuda requires GLC_WITH_CUDA=ON");
        check(r.double_precision && thermal,
              "dense_solver=cuda requires double thermal equilibrium ED");
        check(nlce_cuda_available(), "dense_solver=cuda requires CUDA libraries and a usable GPU");
    }
    if (r.dense_solver == NLCEDenseSolver::mkl) {
        check(has_nlce_mkl(), "dense_solver=mkl requires GLC_WITH_MKL=ON");
        check(r.double_precision && thermal,
              "dense_solver=mkl requires double thermal equilibrium ED");
    }
    check(!r.ground_state || !r.batch_columns, "nlce_batch_columns is thermal only");
    for (auto b : r.betas)
        check(b >= 0 && std::isfinite(b), "invalid inverse temperature");
    check(r.limits.threads > 0 && r.limits.threads <= 256, "threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    check(r.limits.threads == 1, "this build has no OpenMP support");
#endif
    auto m = compile_local(model, {}, true, false);
    bool iterative =
        r.ground_state && !response_count(r) && r.solver != NLCESolver::ed && has_xdiag();
    Planner plan(m, r, iterative ? iterative_ed : dense_ed, state);
    plan.build(progress);
    if (!r.inspect)
        plan.evaluate();
    if (state)
        for (const auto &job : plan.jobs) {
            const auto &s = job.state_stats;
            auto &t = state->stats;
            t.max_steps = std::max(t.max_steps, s.max_steps);
            t.max_vectors = std::max(t.max_vectors, s.max_vectors);
            t.max_tolerance = std::max(t.max_tolerance, s.max_tolerance);
            t.max_spread = std::max(t.max_spread, s.max_spread);
            if (state->thermal_cut()) {
                t.max_trace_error = std::max(t.max_trace_error, s.max_trace_error);
                t.max_small_negative_mass = std::max(t.max_small_negative_mass, s.max_small_negative_mass);
                auto &row = state->cut_orders[job.grade];
                row.transpose_block = std::max(row.transpose_block, s.transpose_block);
                row.density_entries = std::max(row.density_entries, s.density_entries);
                row.distinct_cuts = plus(row.distinct_cuts, s.distinct_cuts);
            }
        }
    if (!zero)
        plan.out.orders.erase(plan.out.orders.begin());
    return std::move(plan.out);
}
} // namespace glc::experimental
