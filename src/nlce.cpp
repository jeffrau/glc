#include "cluster_geometry.hpp"
#include "local_subsets.hpp"
#include "nlce_detail.hpp"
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
    Matrix op;
    bool correlation;
    int index, matrix_color;
};

// Ordered static products A^dagger B may contain a raising or lowering
// operator. Validate support and shape independently of Hermiticity. Keep
// the ordinary Hermitian validation for H and for thermodynamic sources.
Matrix correlation_matrix(const FactoredOperator &a, Size d, Size budget) {
    check(d <= Size(std::numeric_limits<int>::max()) && d <= budget / sizeof(Complex) / d,
          "static probe exceeds local workspace budget");
    int left = a.left_dimension(), right = a.sites.size() == 1 ? 0 : int(d) / left;
    check(a.filters.empty() && product(left, right ? right : 1) == d, "invalid static probe");
    for (auto &f : a.factors) {
        check(f.left.rows() == left && f.left.cols() == left && f.right.rows() == right &&
                  f.right.cols() == right && f.left.allFinite() && f.right.allFinite() &&
                  std::isfinite(f.c.real()) && std::isfinite(f.c.imag()),
              "invalid static probe factor");
    }
    Matrix v = Matrix::Zero(d, d);
    for (int i = 0; i < int(d); ++i)
        for (auto [j, z] : a.column(i))
            v(j, i) = z;
    check(v.allFinite(), "nonfinite static probe");
    return v;
}

// Absolute positions are kept for measured operators. Link lookup alone
// uses the unordered translation class. All factors on a pair count once.
struct Inventory {
    const CompiledModel &model;
    std::vector<Matrix> local;
    std::map<Link, Matrix> links;
    std::vector<Probe> probes;
    std::map<KernelKey, int> colors;
    std::map<Link, std::array<int, 2>> edge;
    std::vector<int> vertex;
    int count, dim;
    int color(const Matrix &v) {
        KernelKey key;
        append_matrix(key, v);
        return colors.try_emplace(std::move(key), int(colors.size() + 1)).first->second;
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
        : model(m), count(int(m.model.sites.size())), dim(m.model.dimension) {
        for (auto &s : m.model.sites)
            local.push_back(Matrix::Zero(s.dimension(), s.dimension()));
        for (auto &l : r.declared)
            declare(l);
        for (auto &t : m.terms) {
            auto v = t.dense(r.limits.max_dense_workspace_bytes);
            if (t.sites.size() == 1)
                local[t.sites[0].basis] = v;
            else {
                Link l{t.sites[0], t.sites[1]};
                declare(l);
                links.at(periodic(l)) = l[1] < l[0] ? reverse(v, t.left_dimension()) : v;
            }
        }
        for (bool corr : {false, true}) {
            const auto &ops = corr ? r.correlations : r.means;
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
                    Size d = 1;
                    for (auto s : a.sites) {
                        valid(s);
                        d = product(d, local[s.basis].rows());
                    }
                    if (a.sites.size() == 2)
                        declare({a.sites[0], a.sites[1]});
                    auto v = corr ? correlation_matrix(a, d, r.limits.max_dense_workspace_bytes)
                                  : a.dense(r.limits.max_dense_workspace_bytes);
                    check(Size(v.rows()) == d &&
                              a.left_dimension() == local[a.sites[0].basis].rows(),
                          "probe dimension mismatch");
                    int tag = color(v);
                    probes.push_back({a.sites, std::move(v), corr, corr ? component++ : i, tag});
                }
            }
        }
        if (r.susceptibilities)
            for (auto [a, b] : *r.susceptibilities)
                check(a < r.means.size() && b < r.means.size(), "unknown susceptibility index");
        for (auto &v : local)
            vertex.push_back(color(v));
        for (auto &[key, v] : links) {
            int d = int(local[key[0].basis].rows());
            if (v.size() == 0) {
                Size n = product(d, local[key[1].basis].rows());
                check(n <= r.limits.max_dense_workspace_bytes / sizeof(Complex) / n,
                      "zero link exceeds memory budget");
                v = Matrix::Zero(n, n);
            }
            edge[key] = {color(v), color(reverse(v, d))};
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

SymmetryInfo spatial(const Inventory &m, Kind kind, const NLCERequest &r, NLCEResult &out) {
    SymmetryInfo result;
    if (!r.spatial || kind == Kind::rectangles)
        return result;
    if (!spglib_available()) {
        out.spatial_note = "no spglib, using translations";
        return result;
    }
    std::vector<PermutationSymmetry> ops;
    auto grid = m.model.geometry();
    for (int i = 0; i < m.count; ++i)
        grid.atoms[i].twice_spin = m.vertex[i];
    try {
        ops = spatial_operations(grid, r.limits.symmetry_geometry_tolerance);
    } catch (const std::exception &e) {
        out.spatial_note = std::string("using translations: ") + e.what();
        return result;
    }
    std::map<Unit, int> lookup;
    for (auto &u : out.units)
        lookup.emplace(u, int(lookup.size()));
    std::set<std::vector<int>> seen;
    PermutationSymmetry identity;
    for (int i = 0; i < 3; ++i)
        identity.rotation[i][i] = 1;
    for (int a = 0; a < m.count; ++a) {
        identity.basis_map.push_back(a);
        identity.basis_shift.push_back({});
    }
    ops.insert(ops.begin(), identity);
    for (auto op : ops) {
        auto image = [&](Link l) {
            return Link{transform_site(op, l[0]), transform_site(op, l[1])};
        };
        bool ok = true;
        for (int a = 0; a < m.count; ++a)
            ok &= m.vertex[a] == m.vertex.at(op.basis_map[a]);
        for (auto &[l, e] : m.edge) {
            auto target = image(l);
            auto it = m.edge.find(periodic(target));
            if (it == m.edge.end() || it->second[target[1] < target[0]] != e[0]) {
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
        } else if (kind == Kind::cells) {
            for (auto &s : op.basis_shift)
                ok &= s == op.basis_shift.front();
            op.term_map = {0};
            op.term_shift = {{}};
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
        if (!ok || op.term_map.empty())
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
    out.spatial_operations = std::max<Size>(1, result.operations.size());
    return result;
}

// Physical ED sharing uses the canonical coloured graph. Child weights
// belong to placements, even when those placements share their spectrum.
struct Record {
    int grade;
    Size multiplicity;
    Size job, measurement;
    std::map<Size, Size> children;
    Values weight;
};

struct Planner {
    const NLCERequest &r;
    const FiniteSolver &solver;
    Inventory m;
    NLCEResult out;
    std::vector<Record> records;
    std::vector<Job> jobs;
    std::unordered_map<GraphKey, Size, GraphHash> cache;
    Size retained = 0;
    explicit Planner(const CompiledModel &cm, const NLCERequest &req, const FiniteSolver &solver)
        : r(req), solver(solver), m(cm, req) {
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

    Size add(int grade, const std::vector<Site> &sites, const std::vector<Link> *selected,
             Size multiplicity, bool representative = true) {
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
            if (!v.isZero(0))
                entries.push_back({i, -1, &v});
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
            if (!v.isZero(0))
                entries.push_back({i, j, &v});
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
        if (r.graphs)
            id = cache.try_emplace(std::move(canonical.key), id).first->second;
        if (id == jobs.size()) {
            ++stats.solves;
            reserve(plus(512, product(Size(n), 128 + n * sizeof(int))));
            auto &job = jobs.emplace_back();
            job.grade = grade;
            auto &h = job.h;
            h.size = d;
            h.graph.edges.assign(n, std::vector<int>(n));
            for (int i : canonical.order) {
                h.dims.push_back(int(m.local[sites[i].basis].rows()));
                h.graph.vertices.push_back(g.vertices[i]);
                for (int j = 0; j < n; ++j)
                    h.graph.edges[idx[i]][idx[j]] = g.edges[i][j];
            }
            for (auto e : entries) {
                e.i = idx[e.i];
                if (e.j >= 0)
                    e.j = idx[e.j];
                h.terms.push_back(e);
                h.diagonal &= e.op->isDiagonal(0);
            }
        }
        auto &job = jobs[id];
        Size measurement = 0;
        if (!m.probes.empty() || job.measurements.empty()) {
            Measurement meas;
            for (auto &p : m.probes)
                for (int i = 0; i < n; ++i) {
                    if (sites[i].basis != p.sites.front().basis)
                        continue;
                    auto shift = sites[i].cell - p.sites.front().cell;
                    int j = -1;
                    if (p.sites.size() == 2) {
                        auto b = move_site(p.sites[1], shift);
                        if (!present.contains(ordered({sites[i], b})))
                            continue;
                        j = idx[position.at(b)];
                    }
                    meas.ops.push_back(
                        {{idx[i], j, &p.op}, p.index, shift, p.correlation, p.matrix_color});
                }
            measurement = job.measurements.size();
            reserve(plus(128, product(meas.ops.size(), sizeof(Insertion))));
            Size corr = std::count_if(meas.ops.begin(), meas.ops.end(),
                                      [](auto &v) { return v.correlation; });
            job.width = std::max(job.width, plus(r.means.size(), corr));
            // Account for the raw values, subtraction weights and cached matrix elements.
            Size extra = plus(response_count(r), product(corr, corr));
            reserve(product(product(3, extra), plus(112, product(r.points(), sizeof(Complex)))));
            job.measurements.push_back(std::move(meas));
        }
        reserve(plus(128, product(product(r.points(), sizeof(Complex)), 4 + r.means.size())));
        records.push_back({grade, multiplicity, id, measurement, {}, {}});
        return records.size() - 1;
    }
    void child(Size parent, Size sub, Size count = 1) {
        auto &p = records.at(parent);
        check(sub < parent, "children must precede parents");
        auto [it, created] = p.children.try_emplace(sub, 0);
        if (created)
            reserve(64);
        it->second = plus(it->second, count);
        auto &stats = out.orders[p.grade];
        stats.children = plus(stats.children, count);
    }
    std::vector<Site> cells(const Cluster &c) const {
        std::vector<Site> result;
        for (auto &i : c)
            for (int a = 0; a < m.count; ++a)
                result.push_back({i.origin, a});
        return result;
    }
    void boxes(Progress progress) {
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
                check(list.size() < r.limits.max_clusters, "boxes exceed max_clusters");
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
            Cluster c;
            for (int i = 0; i < x[0]; ++i)
                for (int j = 0; j < x[1]; ++j)
                    for (int k = 0; k < x[2]; ++k)
                        c.push_back({0, {i, j, k}});
            Size id = add(n, cells(c), nullptr, 1);
            for (auto &[y, sub] : index) {
                Size mult = 1;
                for (int k = 0; k < 3; ++k)
                    mult *= std::max(0, x[k] - y[k] + 1);
                if (mult)
                    child(id, sub, mult);
            }
            index[x] = id;
        }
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
                for (int a = 0; a < m.count; ++a)
                    add(0, {{{}, a}}, nullptr, 1);
            }
            auto g = geometry(m, kind, out.units);
            auto sym = spatial(m, kind, r, out);
            auto orbits = sym.operations.size() > 1 ? &sym : nullptr;
            EnumerationStats stats;
            std::vector<Cluster> clusters;
            if (r.order && !g.terms.empty())
                clusters =
                    enumerate_connected_supports(g, r.order, r.limits, progress, stats, orbits);
            std::map<Cluster, Size> index;
            for (auto &c : clusters) {
                std::set<Cluster> images{c};
                if (orbits)
                    for (auto &op : sym.operations)
                        images.insert(canonicalize(g, transform_cluster(op, c)).terms);
                // Scalar thermodynamics needs one placement per orbit. For
                // operators retain every site map, sharing the ED by graph.
                bool expand = !m.probes.empty();
                for (auto &image : images) {
                    bool first = image == c;
                    if (!first && !expand)
                        continue;
                    std::vector<Site> sites;
                    std::vector<Link> placed;
                    if (grouped) {
                        sites = cluster_sites(g, image);
                        for (auto &i : image)
                            for (auto &l : out.units[i.term])
                                placed.push_back(move_link(l, i.origin));
                    } else if (kind == Kind::sites) {
                        for (auto &i : image)
                            sites.push_back({i.origin, i.term});
                    } else
                        sites = cells(image);
                    Size id = add(int(image.size()), sites, grouped ? &placed : nullptr,
                                  expand ? 1 : images.size(), first);
                    if (grouped)
                        for (auto &s : sites)
                            child(id, s.basis);
                    auto budget = (r.limits.max_support_workspace_bytes - retained) /
                                  (64 + sizeof(Instance) * image.size());
                    for (auto &sub : local_detail::local_children(g, image, budget)) {
                        auto label =
                            support_representative(g, std::move(sub), expand ? nullptr : orbits);
                        child(id, index.at(label));
                    }
                    index.emplace(image, id);
                }
            }
        }
        for (auto &job : jobs) {
            job.bytes = solver.estimate(job, r);
            auto &row = out.orders[job.grade];
            row.workspace = std::max(row.workspace, job.bytes);
            row.iterative_candidates += job.iterative_min != 0;
        }
        out.planning_seconds = elapsed(start);
    }
    void evaluate() {
        auto started = Clock::now();
        // The job owns the complete thermal trace for a graph. Admission
        // uses the sum of all workspaces in the batch, even with OpenMP.
        for (auto &job : jobs)
            check(job.bytes <= r.limits.max_dense_workspace_bytes,
                  "order " + std::to_string(job.grade) + " dimension " +
                      std::to_string(job.h.size) + " requires an estimated " +
                      std::to_string(job.bytes) + " bytes, exceeds max_local_workspace_bytes");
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
                    solver.solve(jobs[k], r);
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
                s.batched_solves += job.batch_columns && job.batch_columns < job.h.size;
                s.batch_columns = std::max(s.batch_columns, job.batch_columns);
            }
        }
        out.solve_seconds = elapsed(started);
        started = Clock::now();
        std::vector<Values> errors(out.orders.size());
        for (auto &record : records) {
            auto &w = record.weight;
            w = jobs[record.job].measurements[record.measurement].raw;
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
    using namespace nlce_detail;
    auto kind = r.scheme.kind;
    const bool zero = kind == Kind::bonds || kind == Kind::units ||
                      (kind == Kind::rectangles && r.scheme.ordering == Order::arithmetic);
    check(r.order >= (zero ? 0 : 1) && r.order <= int(std::numeric_limits<int>::max() / 1024) &&
              product(Size(r.order) + 1, sizeof(NLCEOrder)) <= r.limits.max_support_workspace_bytes,
          "invalid or unaffordable order");
    check(kind == Kind::units ? !r.scheme.units.empty()
                              : (r.scheme.units.empty() && !r.scheme.remaining_bonds),
          "invalid scheme units");
    check(r.ground_state ? r.betas.empty() : !r.betas.empty(),
          "supply a nonempty thermal grid or request the ground state");
    check(r.max_iterations > 0, "invalid nlce_max_iterations");
    if (r.solver == NLCESolver::xdiag) {
        check(r.ground_state, "XDiag requires ground_state=true");
        check(!response_count(r), "XDiag does not support static susceptibility, use solver=ed");
        check(has_xdiag(), "solver=xdiag requires a build with GLC_WITH_XDIAG=ON");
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
    Planner plan(m, r, iterative ? iterative_ed : dense_ed);
    plan.build(progress);
    if (!r.inspect)
        plan.evaluate();
    if (!zero)
        plan.out.orders.erase(plan.out.orders.begin());
    return std::move(plan.out);
}
} // namespace glc::experimental
