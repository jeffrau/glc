#include "symmetry_internal.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <limits>
#include <numeric>
namespace glc::symmetry_detail {
// Magnetic digit reversal, with the additional (-1)^k and conjugation
// for spin time reversal. In a general local space these are candidates
// only: all operator entries are checked in the actual working basis.
TraceAction TraceAction::reversal(const Prepared &p, bool anti) {
    TraceAction u(anti);
    for (const auto &atom : p.model->atoms) {
        auto &map = u.sites.emplace_back();
        for (int k = 0; k <= atom.twice_spin; ++k)
            map.push_back({atom.twice_spin - k, anti && k % 2 ? -Real(1) : Real(1)});
    }
    return u;
}

std::optional<TraceAction> TraceAction::exact(const SymmetryAction &u) {
    TraceAction out(u.anti);
    for (const auto &w : u.frame) {
        if (w.cols() != w.rows())
            return {};
        auto &map = out.sites.emplace_back();
        std::vector<bool> used(w.rows());
        for (int j = 0; j < w.cols(); ++j) {
            for (int i = 0; i < w.rows(); ++i) {
                const auto z = w(i, j);
                if (z == Complex{})
                    continue;
                if (used[i] || int(map.size()) != j ||
                    (z != Real(1) && z != -Real(1) && z != Complex(0, 1) && z != Complex(0, -1)))
                    return {};
                used[i] = true;
                map.push_back({i, z});
            }
            if (int(map.size()) != j + 1)
                return {};
        }
    }
    return out;
}

TraceSigns TraceAction::signs(const Term &term, const Matrix &op) const {
    // Follow the embedding convention: the first site's digit varies fastest.
    if (!op.size())
        return {};
    Eigen::Index size = 1;
    for (auto s : term.sites) {
        const auto d = Eigen::Index(sites.at(s.basis).size());
        if (!d || size > op.rows() / d)
            throw std::logic_error("invalid trace action dimensions");
        size *= d;
    }
    if (size != op.rows() || size != op.cols())
        throw std::logic_error("trace action and operator dimensions differ");
    std::vector<Image> map;
    map.reserve(size);
    for (int k = 0; k < op.rows(); ++k) {
        Image image{0, 1};
        int stride = 1;
        for (auto s : term.sites) {
            const auto &local = sites.at(s.basis);
            const auto &v = local[(k / stride) % local.size()];
            image.index += stride * v.index;
            image.phase *= v.phase;
            stride *= int(local.size());
        }
        map.push_back(image);
    }
    TraceSigns result;
    for (int j = 0; j < op.cols(); ++j)
        for (int i = 0; i < op.rows(); ++i) {
            const auto a = op(i, j);
            if (a == Complex{})
                continue; // the map is bijective
            const auto b = op(map[i].index, map[j].index);
            const auto x = map[i].phase * std::conj(map[j].phase) * conjugate(a, anti);
            result.even &= x == b;
            result.odd &= x == -b;
            if (!result.even && !result.odd)
                return result;
        }
    return result;
}

Cell rotate(const IntegerRotation &r, Cell a) {
    Cell b{};
    for (int i = 0; i < 3; ++i) {
        long long x = 0;
        for (int j = 0; j < 3; ++j)
            x += static_cast<long long>(r[i][j]) * a[j];
        if (std::abs(x) > std::numeric_limits<int>::max() / 2)
            throw std::overflow_error("symmetry translation overflow");
        b[i] = int(x);
    }
    return b;
}
Matrix product(const Matrix &a, const Matrix &b) {
    Matrix x(a.rows() * b.rows(), a.cols() * b.cols());
    for (int i = 0; i < b.rows(); ++i)
        for (int j = 0; j < b.cols(); ++j)
            x.block(i * a.rows(), j * a.cols(), a.rows(), a.cols()) = b(i, j) * a;
    return x;
}
Matrix operate(const Matrix &x, const std::vector<Site> &s, const SymmetryAction &u, bool reverse) {
    Matrix w = u.frame.at(s.front().basis);
    if (s.size() == 2) {
        auto &b = u.frame.at(s.back().basis);
        const int da = w.rows(), db = b.rows();
        w = product(w, b);
        if (reverse) {
            Matrix perm = w;
            for (int a = 0; a < da; ++a)
                for (int j = 0; j < db; ++j)
                    w.row(j + db * a) = perm.row(a + da * j);
        }
    }
    return w * conjugate(x, u.anti) * w.adjoint();
}
Matrix spin_rotation(int twice, const Tensor &r, bool anti, Real tol) {
    require(r.allFinite() && (r.transpose() * r - Tensor::Identity()).norm() <= tol &&
                std::abs(r.determinant() - (anti ? -1 : 1)) <= tol,
            "spin_rotation", "orthogonality or determinant");
    Tensor q = r;
    if (anti)
        q.col(1) *= -1;
    if (q == Tensor::Identity())
        return Matrix::Identity(twice + 1, twice + 1);
    Eigen::AngleAxis<Real> angle(q);
    auto s = spin_matrices(twice);
    Matrix n = s[0] * angle.axis()[0] + s[1] * angle.axis()[1] + s[2] * angle.axis()[2];
    Eigen::SelfAdjointEigenSolver<Matrix> es(n);
    require(es.info() == Eigen::Success, "spin_rotation", "eigensystem");
    Matrix u = es.eigenvectors() *
               es.eigenvalues()
                   .unaryExpr([&](Real x) { return std::polar(Real(1), -angle.angle() * x); })
                   .asDiagonal() *
               es.eigenvectors().adjoint();
    for (int k = 0; k < 3; ++k) {
        Matrix expected = r(0, k) * s[0] + r(1, k) * s[1] + r(2, k) * s[2];
        require((u * conjugate(s[k], anti) * u.adjoint() - expected).norm() <=
                    tol * expected.norm(),
                "spin_rotation", "spin algebra");
    }
    return u;
}
Model geometry(const Input &in) {
    Model g;
    auto &m = *in.graph.model;
    g.dimension = m.dimension;
    g.lattice = m.lattice;
    if (!in.local) {
        g.atoms = m.atoms;
        for (std::size_t i = 0; i < in.graph.physical_twice_spin.size(); ++i)
            g.atoms[i].twice_spin = in.graph.physical_twice_spin[i];
        return g;
    }
    std::map<std::vector<int>, int> types;
    for (auto &site : in.local->model.sites) {
        std::vector<int> species;
        Vec3 center = Vec3::Zero();
        for (auto &spin : site.spins) {
            species.push_back(spin.twice_spin);
            center += spin.position;
        }
        if (!species.empty())
            center /= Real(species.size());
        std::sort(species.begin(), species.end());
        species.push_back(site.dimension());
        species.push_back(site.physical_spins.value_or(0));
        auto &atom = g.atoms.emplace_back();
        atom.position = site.position + center;
        atom.twice_spin = types.try_emplace(species, int(types.size() + 1)).first->second;
    }
    return g;
}
namespace {
// A spin action carrying the source quantization axis to the target one
// is a local z rotation after removing conjugation. Its entire physical
// lift is diagonal, with successive levels differing by one phase. The
// common phase cancels in operator conjugation and relative to the vacuum.
Matrix level_rotation(int twice, int d, const Tensor &from, const Tensor &to, const Tensor &r,
                      bool anti, Real tol) {
    Tensor q = to.transpose() * r * from;
    if (anti)
        q.col(1) *= -1;
    const Complex phase(q(0, 0), q(1, 0));
    const Real length = std::abs(phase);
    if (!(length > 0) || !std::isfinite(length))
        return {};
    const Complex z = phase / length;
    Tensor ideal = Tensor::Identity();
    ideal(0, 0) = ideal(1, 1) = z.real();
    ideal(1, 0) = z.imag();
    ideal(0, 1) = -z.imag();
    // Only use the shortcut for roundoff-sized residuals. Allow for spin-S
    // amplification of an angular error (generator norm S) across d columns.
    // Otherwise retain the full physical lift and its leakage check.
    const Real eps = 64 * std::numeric_limits<Real>::epsilon();
    const Real err = (q - ideal).norm() + (r.transpose() * r - Tensor::Identity()).norm();
    if (!(err <= eps && Real(4) * twice * std::sqrt(Real(d)) * (eps + err) <= tol))
        return {};
    Matrix w = Matrix::Identity(d, d);
    for (int j = 1; j < d; ++j)
        w(j, j) = w(j - 1, j - 1) * z;
    return w;
}

// Many lattice operations have the same spin lift. Cache only for the
// duration of one verification, at a single tolerance.
Matrix lift(int t, const Tensor &r, bool anti, Real tol, RotationCache *cache) {
    if (!cache || !r.allFinite())
        return spin_rotation(t, r, anti, tol);
    std::array<Real, 9> entries;
    std::copy_n(r.data(), 9, entries.begin());
    auto key = std::make_tuple(t, anti, entries);
    if (auto it = cache->find(key); it != cache->end())
        return it->second;
    auto v = spin_rotation(t, r, anti, tol);
    // Bound this optional cache independently of the model's dimension.
    if (cache->size() < 64 && t <= 16)
        cache->emplace(key, v);
    return v;
}
bool compatible(Vec3 delta, const Tensor &l, Real tol) {
    return (l * delta).norm() <= tol;
}
std::vector<int> match(const LocalSystem &a, const LocalSystem &b, const Tensor &m, const Tensor &l,
                       Vec3 t, const std::vector<int> &specified, Real tol, bool identity) {
    std::vector<int> p;
    std::set<int> occupied;
    require(specified.empty() || specified.size() == a.spins.size(), "constituent_map");
    for (int i = 0; i < int(a.spins.size()); ++i) {
        Vec3 x = m * (a.position + a.spins[i].position) + t;
        int found = -1;
        for (int j = 0; j < int(b.spins.size()); ++j)
            if ((!identity || i == j) && (specified.empty() || specified[i] == j) &&
                a.spins[i].twice_spin == b.spins[j].twice_spin &&
                compatible(x - b.position - b.spins[j].position, l, tol)) {
                require(found < 0, "ambiguous_constituents", "provide constituent_map");
                found = j;
            }
        require(found >= 0 && occupied.insert(found).second, "block_covering",
                "constituent " + std::to_string(i));
        p.push_back(found);
    }
    return p;
}
Matrix block_rotation(const LocalSystem &a, const LocalSystem &b, const std::vector<int> &p,
                      const SymmetryLocalMap &spec, const Tensor &r, bool anti, Real tol,
                      RotationCache *cache) {
    if (spec.U.size())
        return spec.U;
    if (a.spins.empty()) {
        require(spec.spins.empty(), "raw_site", "supply U in the physical basis");
        return Matrix::Identity(a.dimension(), a.dimension());
    }
    require(spec.spins.empty() || spec.spins.size() == 1 || spec.spins.size() == p.size(),
            "local_spin_count");
    Matrix w = Matrix::Ones(1, 1);
    std::vector<int> stride;
    int d = 1;
    for (auto &spin : b.spins) {
        stride.push_back(d);
        require(d <= b.dimension() / (spin.twice_spin + 1), "block_dimension");
        d *= spin.twice_spin + 1;
    }
    require(d == b.dimension(), "block_dimension");
    for (int i = 0; i < int(p.size()); ++i) {
        auto &rot = spec.spins.empty() ? r : spec.spins[spec.spins.size() == 1 ? 0 : i];
        w = product(w, lift(a.spins[i].twice_spin, rot, anti, tol, cache));
    }
    Matrix u(d, d);
    for (int i = 0; i < d; ++i) {
        int q = i, j = 0;
        for (int k = 0; k < int(p.size()); ++k) {
            int radix = a.spins[k].twice_spin + 1;
            j += stride[p[k]] * (q % radix);
            q /= radix;
        }
        u.row(j) = w.row(i);
    }
    return u;
}
} // namespace
Candidate map_geometry(const Input &in, const Model &geo, const SymmetryGenerator &g,
                       const Limits &l, bool identity) {
    Candidate candidate;
    auto &op = candidate.op;
    auto &u = candidate.action;
    Real xt = l.symmetry_geometry_tolerance;
    auto m = tensor(g.rotation);
    const Tensor lattice = geo.lattice.transpose();
    require(m.cwiseAbs().maxCoeff() <= 4096 && std::abs(m.determinant()) == 1, "lattice_rotation");
    require(g.translation.allFinite() && g.translation.cwiseAbs().maxCoeff() < 1e7L, "translation");
    Tensor cart = lattice * m * lattice.inverse();
    require((cart.transpose() * cart - Tensor::Identity()).norm() <= xt, "lattice_metric");
    Tensor inv = m.inverse();
    op.rotation = g.rotation;
    op.translation = g.translation;
    u.anti = g.antiunitary;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            require(i < geo.dimension || j >= geo.dimension || !g.rotation[i][j],
                    "translation_subspace");
            require(std::abs(inv(i, j)) <= 4096, "lattice_rotation");
            op.inverse[i][j] = int(std::llround(inv(i, j)));
        }
    std::size_t n = geo.atoms.size();
    for (auto size :
         {g.basis_map.size(), g.basis_shift.size(), g.constituent_map.size(), g.local.size()})
        require(!size || size == n, "map_size");
    std::set<int> seen;
    for (int a = 0; a < int(n); ++a) {
        int b = -1;
        Cell shift{};
        for (int j = 0; j < int(n); ++j) {
            if ((identity && a != j) || (!g.basis_map.empty() && g.basis_map[a] != j) ||
                geo.atoms[a].twice_spin != geo.atoms[j].twice_spin)
                continue;
            Vec3 delta = m * geo.atoms[a].position + g.translation - geo.atoms[j].position;
            if (!delta.allFinite() || delta.cwiseAbs().maxCoeff() > 1e7L)
                continue;
            Cell d{};
            for (int k = 0; k < geo.dimension; ++k)
                d[k] = int(std::llround(delta[k]));
            if (!g.basis_shift.empty() && g.basis_shift[a] != d)
                continue;
            if (compatible(delta - vec(d), lattice, xt)) {
                require(b < 0, "ambiguous_site");
                b = j;
                shift = d;
            }
        }
        auto label = "vertex " + std::to_string(a);
        require(b >= 0 && seen.insert(b).second, "site_mapping", label);
        op.basis_map.push_back(b);
        op.basis_shift.push_back(shift);
        if (in.local) {
            const auto &sites = in.local->model.sites;
            u.constituents.push_back(
                match(sites[a], sites[b], m, lattice, g.translation - vec(shift),
                      g.constituent_map.empty() ? std::vector<int>{} : g.constituent_map[a], xt,
                      identity));
        }
    }
    return candidate;
}

Candidate make_action(const Input &in, const Model &geo, const SymmetryGenerator &g,
                      const Limits &l, bool identity, RotationCache *cache) {
    auto candidate = map_geometry(in, geo, g, l, identity);
    auto &op = candidate.op;
    auto &u = candidate.action;
    auto &p = in.graph;
    Real tol = l.symmetry_tensor_tolerance;
    if (l.symmetry && l.symmetry->mode == Mode::SpinSpace)
        u.inferred_spin = g.spin.value_or(Tensor::Identity());
    for (int a = 0; a < int(geo.atoms.size()); ++a) {
        int b = op.basis_map[a];
        auto label = "vertex " + std::to_string(a);
        const SymmetryLocalMap empty;
        const auto &spec = g.local.empty() ? empty : g.local[a];
        require(!spec.U.size() || spec.spins.empty(), "conflicting_local_actions");
        const auto r = g.spin.value_or(Tensor::Identity());
        Matrix w;
        if (in.local) {
            auto &sites = in.local->model.sites;
            auto &frames = in.local->frames;
            const auto &perm = u.constituents[a];
            if (sites[a].spins.empty() && !spec.U.size())
                require(!u.anti && r == Tensor::Identity(), "raw_site",
                        "nontrivial operations need explicit U");
            // Each column of F is a local spin axis in the common Cartesian frame.
            // A constituent permutation changes which target frame applies.
            SymmetryLocalMap local;
            if (!identity && l.symmetry && !l.symmetry->axial_frames.empty()) {
                const auto &f = l.symmetry->axial_frames;
                for (std::size_t i = 0; i < perm.size(); ++i)
                    local.spins.emplace_back(f[b][perm[i]].transpose() * r * f[a][i]);
            }
            auto v = block_rotation(sites[a], sites[b], perm, local.spins.empty() ? spec : local, r,
                                    u.anti, tol, cache);
            require(v.rows() == sites[b].dimension() && v.cols() == sites[a].dimension(),
                    "matrix_dimension", label);
            w = frames[b].rotation.adjoint() * v * conjugate(frames[a].rotation, u.anti);
        } else {
            require(g.constituent_map.empty() && spec.spins.size() <= 1, "constituent_map", label);
            int t = geo.atoms[a].twice_spin;
            const auto &rot = spec.spins.empty() ? r : spec.spins[0];
            const int d = p.model->atoms[a].twice_spin + 1;
            if (!p.bounded_frames.empty() && !spec.U.size())
                w = level_rotation(t, d, p.bounded_frames[a], p.bounded_frames[b], rot, u.anti, tol);
            if (!w.size()) {
                auto v = spec.U.size() ? spec.U : lift(t, rot, u.anti, tol, cache);
                require(v.rows() == t + 1 && v.cols() == t + 1, "matrix_dimension", label);
                if (!p.bounded_frames.empty()) {
                    auto from = lift(t, p.bounded_frames[a], false, tol, cache);
                    auto to = lift(t, p.bounded_frames[b], false, tol, cache);
                    // Keep all physical output rows to test leakage.
                    Matrix image = v * conjugate(from.leftCols(d), u.anti);
                    Matrix columns = to.adjoint() * image;
                    require(columns.bottomRows(t + 1 - d).norm() <= tol, "bounded_level_leakage");
                    w = columns.topRows(d);
                } else if (!p.frames.empty())
                    w = p.frames[b].adjoint() * v * conjugate(p.frames[a], u.anti);
                else
                    w = v;
            }
        }
        require(w.allFinite() && (w.adjoint() * w - Matrix::Identity(w.cols(), w.cols())).norm() <=
                                     tol * std::sqrt(Real(w.cols())),
                "unitarity", label);
        if (identity)
            w.setIdentity();
        u.frame.push_back(std::move(w));
    }
    return candidate;
}
} // namespace glc::symmetry_detail
