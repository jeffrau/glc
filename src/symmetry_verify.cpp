#include "local_space.hpp"
#include "symmetry_internal.hpp"
#include <Eigen/QR>
#include <sstream>

namespace glc::symmetry_detail {
namespace {
struct Match {
    Cell origin;
    bool reversed;
};
std::optional<Match> match(const PermutationSymmetry &op, const std::vector<Site> &from,
                           const std::vector<Site> &to) {
    if (from.size() != to.size())
        return {};
    for (int flip = 0; flip < int(from.size()); ++flip) {
        Cell shift = transform_site(op, from[0]).cell - to[flip].cell;
        bool ok = true;
        for (int i = 0; i < int(from.size()); ++i) {
            auto target = to[i ^ flip];
            target.cell = target.cell + shift;
            if (transform_site(op, from[i]) != target)
                ok = false;
        }
        if (ok)
            return Match{shift, bool(flip)};
    }
    return {};
}
void compare(Real error, Real scale, Real tol, const std::string &what, int index) {
    if (std::isfinite(error) && std::isfinite(scale) && error <= scale * tol)
        return;
    std::ostringstream os;
    os << "index " << index << ", residual " << error << ", bound " << scale * tol;
    throw Rejection{what, os.str()};
}
void same(const Matrix &x, const Matrix &y, Real tol, const std::string &what, int index) {
    compare((x - y).norm(), std::max(x.norm(), y.norm()), tol, what, index);
}
std::vector<Site> support(const Bond &b) {
    return {{{}, b.a}, {b.displacement, b.b}};
}
// Reshuffle the sum of products to X Y^T. Thin QR keeps the residual stable
// for two factorizations whose difference vanishes to working precision.
Real factored_norm(const std::vector<Factor> &v, std::size_t budget) {
    if (v.empty())
        return 0;
    int dx = v[0].left.size(), dy = std::max<Eigen::Index>(1, v[0].right.size());
    if (4.L * sizeof(Complex) * (dx + dy) * v.size() > budget) {
        // Stream a row of the reshuffled matrix at a time.
        if (std::size_t(dy) * sizeof(Complex) > budget)
            throw std::length_error("symmetry factor workspace");
        Vector row(dy);
        Real sum = 0;
        for (int i = 0; i < dx; ++i) {
            row.setZero();
            for (auto &f : v) {
                auto c = f.c * f.left.dense().data()[i];
                if (f.right.size())
                    row += c * f.right.dense().reshaped();
                else
                    row[0] += c;
            }
            sum += row.squaredNorm();
        }
        return std::sqrt(sum);
    }
    Matrix x(dx, v.size()), y(dy, v.size());
    for (int i = 0; i < int(v.size()); ++i) {
        auto &f = v[i];
        x.col(i) = f.c * f.left.dense().reshaped();
        if (f.right.size())
            y.col(i) = f.right.dense().reshaped();
        else
            y(0, i) = 1;
    }
    auto qr = [](const Matrix &a) -> Matrix {
        Eigen::HouseholderQR<Matrix> q(a);
        return q.matrixQR().topRows(std::min(a.rows(), a.cols())).triangularView<Eigen::Upper>();
    };
    return (qr(x) * qr(y).transpose()).norm();
}
void local_equal(const FactoredOperator &a, const FactoredOperator &b, const SymmetryAction &u,
                 bool rev, Real tol, int index, std::size_t budget) {
    std::vector<Factor> diff;
    for (auto &f : a.factors) {
        Factor h{conjugate(f.c, u.anti), operate(f.left, {a.sites.front()}, u), {}};
        if (a.sites.size() == 2)
            h.right = operate(f.right, {a.sites.back()}, u);
        if (rev)
            std::swap(h.left, h.right);
        diff.push_back(std::move(h));
    }
    auto scale = std::max(factored_norm(a.factors, budget), factored_norm(b.factors, budget));
    for (auto &f : b.factors)
        diff.push_back({-f.c, f.left, f.right});
    compare(factored_norm(diff, budget), scale, tol, "perturbation", index);
}
void sectors(Candidate &c, const Input &in, Real tol) {
    auto &u = c.action;
    std::vector<int> offset{0};
    for (auto &lev : in.levels)
        offset.push_back(offset.back() + lev.size());
    u.flavors.resize(offset.back());
    for (int a = 0; a < int(u.frame.size()); ++a) {
        auto &w = u.frame[a];
        int b = c.op.basis_map[a];
        if (in.thermal)
            continue;
        auto z = w(0, 0);
        compare(w.col(0).tail(w.rows() - 1).norm(), 1, tol, "reference_vacuum", a);
        require(std::abs(std::abs(z) - 1) <= tol, "vacuum_phase");
        if (in.levels.empty())
            continue;
        auto &from = in.levels[a], &to = in.levels[b];
        require(from.size() == to.size(), "retained_levels");
        Matrix d = w(to, from) / z;
        for (int k = 0; k < int(from.size()); ++k) {
            Vector residual = w.col(from[k]);
            for (int j = 0; j < int(to.size()); ++j) {
                residual[to[j]] = 0;
                if (d(j, k) != Complex{})
                    u.flavors[offset[a] + k].emplace_back(offset[b] + j, d(j, k));
            }
            compare(residual.norm(), 1, tol, "retained_leakage", a);
        }
        u.sector.push_back(std::move(d));
        if (in.pairs && !in.local && w.rows() >= 3) {
            Vector v = w.col(2);
            v[2] = 0;
            compare(v.norm(), 1, tol, "double_occupation", a);
            u.doubles.push_back(w(2, 2) / z);
        } else
            u.doubles.push_back(1);
    }
}
} // namespace
void verify_supports(Candidate &c, const Input &in, const Limits &l) {
    auto &op = c.op;
    auto &u = c.action;
    auto &p = in.graph;
    auto &m = *p.model;
    const Real tol = l.symmetry_tensor_tolerance;
    int count = in.interactions < 0 ? int(p.terms.size()) : in.interactions;
    for (int a = 0; a < int(op.basis_map.size()); ++a) {
        int b = op.basis_map[a];
        if (in.local) {
            if (!in.thermal) {
                auto &f = in.local->frames;
                Matrix h = f[a].energies.asDiagonal(), target = f[b].energies.asDiagonal();
                same(operate(h, {{{}, a}}, u), target, tol, "h0", a);
            }
        } else {
            if (l.symmetry->mode == Mode::Fixed)
                same(m.atoms[a].g.cast<Complex>(), m.atoms[b].g.cast<Complex>(), tol, "g_tensor",
                     a);
            same(operate(p.onsite[a], {{{}, a}}, u), p.onsite[b], tol, "onsite_or_field", a);
        }
    }
    if (!in.local) {
        for (int i = 0; i < int(m.bonds.size()); ++i) {
            auto s = support(m.bonds[i]);
            bool found = false;
            for (int j = 0; j < int(m.bonds.size()); ++j)
                if (auto mapped = match(op, s, support(m.bonds[j]))) {
                    same(operate(p.bond_h[i], s, u, mapped->reversed), p.bond_h[j], tol,
                         "exchange_tensor", i);
                    require(p.diagonal_links[i] == p.diagonal_links[j], "reference_connectivity");
                    found = true;
                    break;
                }
            require(found, "bond_graph");
        }
    }
    op.term_map.clear();
    op.term_shift.clear();
    std::set<int> covered;
    for (int i = 0; i < count; ++i) {
        auto &s = p.terms[i].sites;
        bool found = false;
        for (int j = 0; j < count; ++j)
            if (auto mapped = match(op, s, p.terms[j].sites)) {
                if (in.local)
                    local_equal(in.local->terms[i], in.local->terms[j], u, mapped->reversed, tol, i,
                                l.symmetry->max_bytes);
                else
                    same(operate(p.terms[i].h, s, u, mapped->reversed), p.terms[j].h, tol,
                         "perturbation", i);
                require(covered.insert(j).second, "support_bijection");
                op.term_map.push_back(j);
                op.term_shift.push_back(mapped->origin);
                found = true;
                break;
            }
        require(found, "perturbation_terms", "support " + std::to_string(i));
    }
    sectors(c, in, tol);
}
// Build a basis for each support and physical center. Retain the original
// operators and add an actual symmetry image only when it increases the
// span. An auxiliary column never changes what the caller measures.
void complete_sources(Input &in, const std::vector<Candidate> &group, const Limits &l,
                      SymmetryInfo &info) {
    if (!in.append || !l.symmetry->covariant || group.size() < 2)
        return;
    auto &model = *in.graph.model;
    const Real tol = l.symmetry_tensor_tolerance;
    struct Space {
        Vec3 center;
        std::vector<Matrix> basis;
    };
    std::map<std::vector<Site>, std::vector<Space>> spaces;
    std::size_t remaining = l.symmetry->max_bytes;
    auto charge = [&](std::size_t bytes) {
        if (bytes > remaining)
            throw std::length_error("symmetry probe completion exceeds max_bytes");
        remaining -= bytes;
    };
    auto independent = [&](const Source &s) {
        auto &on_support = spaces[s.sites];
        auto found = std::find_if(on_support.begin(), on_support.end(), [&](auto &space) {
            return (model.lattice.transpose() * (s.center - space.center)).norm() <=
                   l.symmetry_geometry_tolerance;
        });
        if (found == on_support.end()) {
            on_support.push_back({s.center, {}});
            found = std::prev(on_support.end());
        }
        Matrix v = s.matrix;
        Real scale = v.norm();
        for (int pass = 0; pass < 2; ++pass)
            for (auto &q : found->basis) {
                Complex f = q.reshaped().dot(v.reshaped());
                v -= f * q;
            }
        if (v.norm() <= tol * scale)
            return false;
        charge(v.size() * sizeof(Complex));
        v.normalize();
        found->basis.push_back(std::move(v));
        return true;
    };
    for (auto &s : in.sources)
        if (!s.scalar && !s.matrix.isZero(0))
            independent(s);
    const auto count = in.sources.size();
    // The full Hamiltonian group is available, including products of explicit
    // generators. One orbit of the requested columns therefore suffices.
    for (std::size_t i = 0; i < count; ++i) {
        if (in.sources[i].scalar || in.sources[i].matrix.isZero(0))
            continue;
        for (std::size_t k = 1; k < group.size(); ++k) {
            const auto &c = group[k];
            auto &op = c.op;
            const auto &s = in.sources[i];
            Source t;
            for (auto site : s.sites)
                t.sites.push_back(transform_site(op, site));
            int component = t.sites.front().basis;
            bool reverse = false;
            if (t.sites.size() == 2) {
                // Match the storage convention of the target bond, including
                // reversal of the two factors and the cell of the first end.
                if (!in.local) {
                    bool found = false;
                    for (int j = 0; j < int(model.bonds.size()); ++j)
                        if (auto m = match(op, s.sites, support(model.bonds[j]))) {
                            component = int(model.atoms.size()) + j;
                            reverse = m->reversed;
                            found = true;
                            break;
                        }
                    require(found, "probe_bond");
                } else {
                    for (auto &q : in.sources)
                        if (auto m = match(op, s.sites, q.sites)) {
                            reverse = m->reversed;
                            break;
                        }
                }
                if (reverse)
                    std::swap(t.sites[0], t.sites[1]);
            }
            auto shift = t.sites.front().cell;
            for (auto &site : t.sites)
                site.cell = site.cell - shift;
            t.center = tensor(op.rotation) * s.center + op.translation - vec(shift);
            t.matrix = operate(s.matrix, s.sites, c.action, reverse);
            if (!independent(t))
                continue;
            charge(t.matrix.size() * sizeof(Complex));
            t.key.second = component;
            in.append(t, s, c, reverse);
            in.sources.push_back(std::move(t));
            ++info.added_components;
        }
    }
}
// Each target column is expanded in the transformed source columns. This
// computes C^{-1} on the physical span, including unnormalized channels.
void verify_sources(Candidate &c, const Input &in, const Limits &l) {
    auto &op = c.op;
    auto &u = c.action;
    const auto &p = in.graph;
    auto &m = *p.model;
    const Real tol = l.symmetry_tensor_tolerance;
    if (!in.local && p.has_observable) {
        for (int a = 0; a < int(m.atoms.size()); ++a)
            same(operate(p.q_onsite[a], {{{}, a}}, u), p.q_onsite[op.basis_map[a]], tol,
                 "observable", a);
        for (int i = 0; i < int(m.bonds.size()); ++i) {
            auto s = support(m.bonds[i]);
            for (int j = 0; j < int(m.bonds.size()); ++j)
                if (auto mapped = match(op, s, support(m.bonds[j]))) {
                    same(operate(p.q_bonds[i], s, u, mapped->reversed), p.q_bonds[j], tol,
                         "observable", i);
                    break;
                }
        }
    }
    if (in.parity != Cell{}) {
        for (int j = 0; j < m.dimension; ++j) {
            int x = in.parity[j];
            for (int i = 0; i < m.dimension; ++i)
                x += in.parity[i] * op.rotation[i][j];
            require(x % 2 == 0, "source_parity");
        }
    }
    auto first = op.term_map.size();
    op.term_map.resize(p.terms.size(), -1);
    op.term_shift.resize(p.terms.size());
    std::set<int> used;
    // A summed scalar is transported as a whole. Match each occurrence
    // exactly once, even if several entries on a support are identical.
    std::set<ChannelKey> used_scalar;
    for (auto &s : in.sources)
        u.channels[s.key] = {};
    for (auto &target : in.sources) {
        if (!target.scalar && target.marker < 0 && target.matrix.isZero(0) && l.symmetry->covariant)
            continue;
        std::vector<Matrix> basis;
        std::vector<const Source *> src;
        std::vector<Cell> shifts;
        bool exact = false;
        for (auto &s : in.sources) {
            if ((s.scalar && used_scalar.contains(s.key)) || s.scalar != target.scalar ||
                s.staggered != target.staggered ||
                ((s.scalar || !l.symmetry->covariant) && s.key.first != target.key.first))
                continue;
            auto mapped = match(op, s.sites, target.sites);
            if (!mapped)
                continue;
            Vec3 d = tensor(op.rotation) * s.center + op.translation - target.center -
                     vec(mapped->origin);
            if ((m.lattice.transpose() * d).norm() > l.symmetry_geometry_tolerance)
                continue;
            if (s.marker >= 0) {
                if (target.marker < 0 ||
                    (op.term_map[s.marker] >= 0 && op.term_map[s.marker] != target.marker) ||
                    (op.term_map[s.marker] < 0 && used.contains(target.marker)))
                    continue;
            } else if (target.marker >= 0)
                continue;
            Matrix v = operate(s.matrix, s.sites, u, mapped->reversed);
            if (s.staggered) {
                for (int k = 0; k < 3; ++k)
                    if (in.parity[k] && mapped->origin[k] % 2)
                        v = -v;
            }
            const Real scale = std::max(v.norm(), target.matrix.norm());
            if ((v - target.matrix).norm() <= tol * scale) {
                basis = {std::move(v)};
                src = {&s};
                shifts = {mapped->origin};
                exact = true;
                break;
            }
            if (!s.scalar && l.symmetry->covariant && !v.isZero(0)) {
                basis.push_back(std::move(v));
                src.push_back(&s);
                shifts.push_back(mapped->origin);
            }
        }
        require(!src.empty(), "probe_span",
                "channel " + std::to_string(target.key.first) + ", component " +
                    std::to_string(target.key.second));
        if (target.scalar)
            used_scalar.insert(src.front()->key);
        Vector x = Vector::Ones(src.size());
        if (!exact) {
            if (target.matrix.size() &&
                src.size() > l.symmetry->max_bytes / sizeof(Complex) / target.matrix.size())
                throw std::length_error("symmetry probe span exceeds max_bytes");
            Matrix a(target.matrix.size(), src.size());
            for (int k = 0; k < a.cols(); ++k)
                a.col(k) = basis[k].reshaped() / basis[k].norm();
            Eigen::ColPivHouseholderQR<Matrix> qr(a);
            qr.setThreshold(std::max(tol, Real(1e-15L)));
            x = qr.solve(target.matrix.reshaped());
            compare((a * x - target.matrix.reshaped()).norm(), target.matrix.norm(), tol,
                    "probe_span", target.key.first);
            for (int k = 0; k < a.cols(); ++k)
                x[k] /= basis[k].norm();
        }
        for (int k = 0; k < int(src.size()); ++k)
            if (x[k] != Complex{}) {
                auto &s = *src[k];
                if (s.marker >= 0) {
                    op.term_map[s.marker] = target.marker;
                    op.term_shift[s.marker] = shifts[k];
                    used.insert(target.marker);
                }
                u.channels[s.key].push_back({target.key, shifts[k], x[k]});
            }
    }
    require(used.size() == p.terms.size() - first, "source_markers");
}
SymmetryInfo spin_plan(const Prepared &p, const Limits &l, const std::string &name,
                       bool excitations, const std::vector<Prepared> &probes,
                       const ExcitationSpace &space, bool pairs, bool last_static,
                       std::vector<Prepared> *extras) {
    if (!enabled(l)) {
        auto info = infer_permutation_symmetries(p, l.symmetry_geometry_tolerance,
                                                 l.symmetry_tensor_tolerance);
        restrict_to_local_probes(info, probes, l.symmetry_tensor_tolerance);
        return info;
    }
    Input in(p);
    in.thermal = name == "thermal";
    in.pairs = pairs;
    if (excitations)
        in.levels = resolve_excitation_space(*p.model, space).levels;
    auto &m = *p.model;
    for (int k = 0; k < int(probes.size()); ++k) {
        auto &q = probes[k];
        bool scalar = last_static && k + 1 == int(probes.size());
        for (int i = 0; i < int(m.atoms.size()); ++i)
            in.sources.push_back(
                {{k, i}, {{{}, i}}, m.atoms[i].position, q.q_onsite[i], -1, scalar});
        for (int i = 0; i < int(m.bonds.size()); ++i)
            if (!q.q_bonds[i].isZero(0)) {
                auto &b = m.bonds[i];
                Vec3 center =
                    (m.atoms[b.a].position + m.atoms[b.b].position + vec(b.displacement)).eval() /
                    2;
                in.sources.push_back(
                    {{k, int(m.atoms.size()) + i}, support(b), center, q.q_bonds[i], -1, scalar});
            }
    }
    std::map<int, int> depth;
    std::size_t remaining = l.symmetry->max_bytes;
    if (extras || l.symmetry->inspect_only)
        in.append = [&](Source &t, const Source &, const Candidate &, bool) {
            int component = t.key.second;
            // A channel can hold one matrix on each site and each bond.
            int j = depth[component]++;
            t.key.first = int(probes.size()) + j;
            if (!extras)
                return;
            if (int(extras->size()) == j) {
                Prepared extra;
                auto zero = [&](const Matrix &q) {
                    auto bytes = std::size_t(q.size()) * sizeof(Complex);
                    if (bytes > remaining)
                        throw std::length_error("symmetry probe columns exceed max_bytes");
                    remaining -= bytes;
                    return Matrix::Zero(q.rows(), q.cols());
                };
                for (auto &x : probes.front().q_onsite)
                    extra.q_onsite.push_back(zero(x));
                for (auto &x : probes.front().q_bonds)
                    extra.q_bonds.push_back(zero(x));
                extras->push_back(std::move(extra));
            }
            auto &q = extras->at(j);
            if (component < int(m.atoms.size()))
                q.q_onsite[component] = t.matrix;
            else
                q.q_bonds[component - m.atoms.size()] = t.matrix;
        };
    return verify(in, l, name);
}
SymmetryInfo local_plan(const CompiledModel &m, const LocalRequest &r,
                        std::vector<LocalProbe> *extras) {
    auto model = m.geometry();
    Prepared p;
    p.model = &model;
    Input in(p);
    in.local = &m;
    in.thermal = r.thermal;
    in.pairs = r.pairs;
    if (r.excitations || r.pairs || !r.probes.empty())
        for (auto &frame : m.frames)
            in.levels.push_back(frame.retained);
    for (auto &term : m.terms)
        p.terms.push_back({-1, term.sites, {}, {}});
    in.interactions = int(p.terms.size());
    std::map<std::vector<Site>, int> markers;
    auto add = [&](const LocalProbe &q, int k) {
        int j = 0;
        for (auto &item : q.components) {
            auto op = local_detail::rotate_component(m, item, model.dimension);
            int mark = -1;
            if (op.sites.size() > 1 || !r.limits.reuse_response) {
                auto [it, fresh] = markers.try_emplace(op.sites, int(p.terms.size()));
                if (fresh)
                    p.terms.push_back({-1, op.sites, {}, {}});
                mark = it->second;
            }
            in.sources.push_back({{k, j++},
                                  op.sites,
                                  item.position,
                                  op.dense(r.limits.symmetry->max_bytes),
                                  mark,
                                  k < 0});
        }
    };
    if (r.observable)
        add(*r.observable, -1);
    for (int k = 0; k < int(r.probes.size()); ++k)
        add(r.probes[k], k);
    int next = int(r.probes.size());
    if (extras || r.limits.symmetry->inspect_only)
        in.append = [&](Source &t, const Source &s, const Candidate &c, bool reverse) {
            t.key = {next++, 0};
            if (s.marker >= 0) {
                auto [it, fresh] = markers.try_emplace(t.sites, int(p.terms.size()));
                if (fresh)
                    p.terms.push_back({-1, t.sites, {}, {}});
                t.marker = it->second;
            }
            if (!extras)
                return;
            // Keep product operators factored. Transform each endpoint in its
            // local eigenbasis and return to the target physical input basis.
            const auto &src = r.probes.at(s.key.first).components.at(s.key.second);
            auto op = local_detail::rotate_component(m, src, model.dimension);
            auto map = [&](LocalMatrix &x, int site) {
                auto &w = c.action.frame.at(site);
                auto &basis = m.frames.at(c.op.basis_map[site]).rotation;
                Matrix u = basis * w;
                x = (u * conjugate(x.dense(), c.action.anti) * u.adjoint()).eval();
            };
            for (auto &f : op.factors) {
                f.c = conjugate(f.c, c.action.anti);
                map(f.left, s.sites[0].basis);
                if (s.sites.size() == 2)
                    map(f.right, s.sites[1].basis);
                if (reverse)
                    std::swap(f.left, f.right);
            }
            op.sites = t.sites;
            extras->push_back(LocalProbe{"", {{std::move(op), t.center, ""}}});
        };
    return verify(in, r.limits, "local");
}
} // namespace glc::symmetry_detail
