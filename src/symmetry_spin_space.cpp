// Spin-space inference for commensurate references, following J. G. Rau,
// "Spin Space Symmetry Without Spin Space Groups", arXiv:2610.37770v2,
// Appendix C and Supplement S2. Exchange-derived directions below extend
// the reference fit. Only verify_supports and verify_sources authorize reuse.
#include "glc/spin_tensors.hpp"
#include "symmetry_internal.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <numbers>

namespace glc::symmetry_detail {
namespace {
struct Spin {
    int vertex, constituent;
    Vec3 moment = Vec3::Zero(), field = Vec3::Zero();
    Matrix onsite{};
};
struct Link {
    int a, b;
    Cell delta;
    auto operator<=>(const Link &) const = default;
};
// Keep both orientations. A lattice map can interchange the two endpoints.
struct Texture {
    std::vector<Spin> spins;
    std::vector<int> start;
    std::map<Link, Tensor> exchange;

    void add(Link k, const Tensor &j) {
        exchange.try_emplace(k, Tensor::Zero()).first->second += j;
        exchange.try_emplace(Link{k.b, k.a, Cell{} - k.delta}, Tensor::Zero()).first->second +=
            j.transpose();
    }
};

Real inner(const Matrix &a, const Matrix &b) {
    return a.conjugate().cwiseProduct(b).sum().real();
}
// Keep ranks >= 2 in the physical Sz basis. The scalar cannot constrain
// a rotation, and the dipole is already part of the directional fit.
Matrix anisotropy(Matrix h, Real tol) {
    if (h.rows() < 3)
        return {};
    const Real scale = h.norm();
    Complex mean = h.trace() / Real(h.rows());
    h.diagonal().array() -= mean;
    for (auto &x : spin_matrices(int(h.rows()) - 1))
        h -= (inner(x, h) / x.squaredNorm()) * x;
    if (h.norm() <= tol * scale)
        return {};
    return h;
}
// A pure higher multipole may have no rank-two projection. Its angular
// derivatives still have a real Gram matrix transforming as R G R^T,
// including for antiunitary operations. Drop the isotropic part.
Tensor onsite_line_tensor(const Matrix &h, Real tol) {
    const int spin = int(h.rows()) - 1;
    Tensor q = SpinTensorBasis(spin, 2).quadrupole(h);
    if (q.norm() > tol * h.norm())
        return q;
    auto x = spin_matrices(spin);
    for (auto &a : x)
        a = (a * h - h * a).eval();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            q(i,j) = inner(x[i], x[j]);
    const Real trace = q.trace();
    q.diagonal().array() -= trace / 3;
    if (q.norm() <= tol * trace)
        q.setZero();
    return q;
}
// Normalized partial trace in the physical, first-spin-fastest product
// basis. Bilinear exchange between distinct spins has zero partial trace.
Matrix constituent_onsite(const LocalSystem &site, int i, Real tol) {
    int d = site.spins[i].twice_spin + 1;
    if (d < 3)
        return {};
    int stride = 1;
    for (int j = 0; j < i; ++j)
        stride *= site.spins[j].twice_spin + 1;
    Matrix h = Matrix::Zero(d, d);
    for (int k = 0; k < site.dimension(); k += d * stride)
        for (int t = 0; t < stride; ++t)
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b) {
                    int row = k + t + a * stride, col = k + t + b * stride;
                    h(a, b) += site.h0(row, col);
                    if (site.v.size())
                        h(a, b) += site.v(row, col);
                }
    h /= Real(site.dimension() / d);
    if (h.norm() <= tol * (site.h0.norm() + site.v.norm()) / std::sqrt(Real(site.dimension() / d)))
        return {};
    return anisotropy(std::move(h), tol);
}
void normalize_field(Spin &s, Real noise) {
    if (s.field.norm() <= noise)
        s.field.setZero();
    else
        s.field.normalize();
}
// Work in actual spin coordinates even though the solver has diagonalized
// the one-site Hamiltonian. Never use magnetic moments g<S> as pseudospins.
Texture ordinary(const Input &in, Real tol) {
    Texture data;
    const auto &p = in.graph;
    for (int a = 0; a < int(p.model->atoms.size()); ++a) {
        data.start.push_back(a);
        auto &s = data.spins.emplace_back(a, 0);
        if (in.classical_fields) {
            s.field = in.classical_fields->at(a);
            continue;
        }
        if (p.bounded_frames.empty() && p.model->atoms[a].onsite.size())
            s.onsite = anisotropy(p.model->atoms[a].onsite, tol);
        for (int k = 0; k < 3; ++k) {
            const auto &x = p.spins[a][k];
            if (!in.thermal)
                s.moment[k] = x(0, 0).real();
            if (p.bounded_frames.empty())
                s.field[k] = -inner(x, p.onsite[a]) / x.squaredNorm();
        }
        if (p.bounded_frames.empty())
            normalize_field(s, tol * p.onsite[a].norm() / p.spins[a][0].norm());
        else {
            s.field = p.ising ? p.model->atoms[a].spin_field(p.model->field, p.model->mu_b)
                              : Vec3(p.bounded_frames[a].col(2) *
                                     (p.onsite[a](1, 1) - p.onsite[a](0, 0)).real());
            normalize_field(s, 0);
        }
    }
    for (auto &b : p.model->bonds)
        data.add({b.a, b.b, b.displacement}, b.exchange);
    return data;
}

Texture blocks(const Input &in, Real tol) {
    Texture data;
    auto &cm = *in.local;
    using Address = std::pair<int, int>;
    std::map<std::pair<int, std::string>, Address> index;
    for (int a = 0; a < int(cm.model.sites.size()); ++a) {
        const auto &site = cm.model.sites[a];
        if (site.spins.empty())
            throw std::invalid_argument("spin_space requires physical spins on each vertex; use "
                                        "explicit U for raw local systems");
        int base = int(data.spins.size());
        data.start.push_back(base);
        // Compact NLCE blocks store sparse physical operators. Project both
        // dipoles and bilinears without expanding the component matrices.
        auto project = [&](const Sparse &x) {
            Real sum = 0;
            for (int col = 0; col < x.outerSize(); ++col)
                for (Sparse::InnerIterator it(x, col); it; ++it) {
                    Complex h = site.h0(it.row(), col);
                    if (site.v.size())
                        h += site.v(it.row(), col);
                    sum += (std::conj(it.value()) * h).real();
                }
            return sum / x.squaredNorm();
        };
        auto vacuum = cm.frames[a].rotation.col(0);
        std::vector<std::array<Sparse, 3>> operators(site.spins.size());
        Real scale = site.h0.norm() + site.v.norm();
        for (int i = 0; i < int(site.spins.size()); ++i) {
            auto &s = data.spins.emplace_back(a, i);
            s.onsite = constituent_onsite(site, i, tol);
            for (int k = 0; k < 3; ++k) {
                const auto name = LocalSystem::spin_name(i, k);
                if (!site.operators.contains(name) && !site.packed.contains(name))
                    throw std::invalid_argument("spin_space needs physical spin operators");
                const auto component = site.named(name);
                auto &x = operators[i][k];
                if (auto *packed = component.sparse())
                    x = *packed;
                else
                    x = component.dense().sparseView();
                if (!x.squaredNorm())
                    throw std::invalid_argument("spin_space needs nonzero physical spin operators");
                index[{a, name}] = {base + i, k};
                if (!in.thermal)
                    s.moment[k] = vacuum.dot(x * vacuum).real();
                s.field[k] = -project(x);
            }
            if (s.moment.norm() <= tol * site.spins[i].twice_spin)
                s.moment.setZero();
            normalize_field(s, tol * scale / operators[i][0].norm());
        }
        // Project the strong and weak intra-block Hamiltonian onto spin
        // bilinears. Sparse spin factors avoid a dense matrix product.
        for (int i = 0; i < int(site.spins.size()); ++i)
            for (int j = 0; j < i; ++j) {
                Tensor bond;
                for (int k = 0; k < 3; ++k)
                    for (int l = 0; l < 3; ++l)
                        bond(k, l) = project(operators[i][k] * operators[j][l]);
                if (bond.norm() > tol * scale / site.dimension())
                    data.add({base + i, base + j, {}}, bond);
            }
    }
    std::map<Link, Tensor> bonds;
    for (auto &p : cm.model.products) {
        if (p.a == p.b && p.delta == Cell{})
            continue; // already folded into v
        auto x = index.find({p.a, p.left}), y = index.find({p.b, p.right});
        if (x == index.end() || y == index.end())
            continue;
        auto [a, i] = x->second;
        auto [b, j] = y->second;
        bonds.try_emplace(Link{a, b, p.delta}, Tensor::Zero()).first->second(i, j) +=
            p.coefficient.real();
    }
    for (auto &[k, j] : bonds)
        data.add(k, j);
    return data;
}

using Vectors = std::vector<Vec3>;
// The rank of the actual direction vectors is better conditioned than
// testing the square of their singular values in the cross covariance.
struct Span {
    Tensor basis = Tensor::Zero();
    int rank = 0;
    bool insert(Vec3 v, Real tol) {
        if (rank == 3)
            return false;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < rank; ++i)
                v -= basis.col(i).dot(v) * basis.col(i);
        if (v.norm() <= tol)
            return false;
        basis.col(rank++) = v.normalized();
        return true;
    }
};

// With no oriented vector, a non-scalar real 3x3 exchange still selects
// a line. Use an isolated eigenvalue of its symmetric part or the axial
// vector of its skew part. Mapping the line with both signs handles O(3).
struct Axis {
    Link link;
    int column; // -1 denotes the skew part
    Vec3 n;
};
Vec3 skew(const Tensor &j) {
    return Vec3(j(2, 1) - j(1, 2), j(0, 2) - j(2, 0), j(1, 0) - j(0, 1));
}
std::optional<Axis> anchor(const Texture &data, Real tol) {
    std::optional<Axis> line;
    Real best = tol;
    for (auto &[k, j] : data.exchange) {
        Real scale = j.norm();
        if (!scale)
            continue;
        Vec3 d = skew(j);
        if (Real gap = d.norm() / scale; gap > best) {
            line = Axis{k, -1, d.normalized()};
            best = gap;
        }
        Eigen::SelfAdjointEigenSolver<Tensor> es((j + j.transpose()) / 2);
        if (es.info() != Eigen::Success)
            continue;
        for (int i : {0, 2}) {
            Real gap = std::abs(es.eigenvalues()[i] - es.eigenvalues()[1]) / scale;
            if (gap > best) {
                line = Axis{k, i, es.eigenvectors().col(i)};
                best = gap;
            }
        }
    }
    return line;
}
Vec3 target_axis(const Axis &a, const Tensor &j, Real tol) {
    if (a.column < 0) {
        auto d = skew(j);
        require(d.norm() > tol * j.norm(), "spin_space_axis");
        return d.normalized();
    }
    Eigen::SelfAdjointEigenSolver<Tensor> es((j + j.transpose()) / 2);
    require(es.info() == Eigen::Success &&
                std::abs(es.eigenvalues()[a.column] - es.eigenvalues()[1]) > tol * j.norm(),
            "spin_space_axis");
    return es.eigenvectors().col(a.column);
}

using Links = std::vector<std::pair<const Tensor *, const Tensor *>>;
using Onsites = std::vector<std::pair<const Matrix *, const Matrix *>>;
// A positive-q superdiagonal of F^dagger H F picks up exp(-i q t)
// under a subsequent active rotation about F z. A single resolved
// harmonic enumerates every possible angle. The full verification step
// checks the other harmonics, all other sites and the expansion split.
struct Harmonic {
    int q = 0;
    Real phase = 0;
};
Harmonic angular_constraint(const Onsites &onsites, const Tensor &initial, bool anti,
                            const Tensor &frame, Real tol) {
    Harmonic result;
    Real best = tol;
    for (auto [source, target] : onsites) {
        int t = int(source->rows()) - 1;
        auto f = spin_rotation(t, frame, false, tol);
        Matrix w = f.adjoint() * spin_rotation(t, initial, anti, tol);
        Matrix a = w * conjugate(*source, anti) * w.adjoint();
        Matrix b = f.adjoint() * *target * f;
        Real scale = std::max(a.norm(), b.norm());
        for (int q = 1; q <= t; ++q) {
            auto x = a.diagonal(q), y = b.diagonal(q);
            Real strength = std::min(x.norm(), y.norm()) / scale;
            if (strength > best) {
                Complex phase = x.dot(y);
                if (std::abs(phase) <= tol * x.norm() * y.norm())
                    continue;
                result = {q, std::arg(phase)};
                best = strength;
            }
        }
    }
    return result;
}
// For R n = z, parameterize each component of O(2) as A + B cos(t) + C sin(t).
// R J = J' R gives linear equations in the last two coefficients. Pivot on
// the longest row, then on the largest independent component, without
// forming normal equations or allocating a dense system per lattice map.
std::vector<Tensor> circle(Vec3 n, Vec3 z, bool anti, const Links &links, const Onsites &onsites,
                           Real tol, SymmetryInfo &info) {
    Vec3 x = n.unitOrthogonal(), y = n.cross(x);
    // Use a common transverse frame for the entire continuous stabilizer.
    Vec3 u = z.unitOrthogonal();
    if (n.cross(z).norm() <= tol)
        u = (x - z.dot(x) * z).normalized();
    Vec3 v = z.cross(u);
    Real sign = anti ? -1 : 1;
    Tensor a = z * n.transpose();
    Tensor b = u * x.transpose() + sign * v * y.transpose();
    Tensor c = v * x.transpose() - sign * u * y.transpose();
    auto rows = [&](auto visit) {
        for (auto [j, k] : links) {
            Real scale = std::max(j->norm(), k->norm());
            if (!scale)
                continue;
            Tensor p = b * *j - *k * b, q = c * *j - *k * c, d = *k * a - a * *j;
            for (int i = 0; i < 9; ++i)
                visit(Vec3(p(i), q(i), d(i)) / scale);
        }
    };
    Vec3 first = Vec3::Zero(), second = Vec3::Zero();
    rows([&](Vec3 row) {
        if (row.head<2>().squaredNorm() > first.head<2>().squaredNorm())
            first = row;
    });
    std::vector<Tensor> result;
    auto emit = [&](Real cosine, Real sine) {
        Real length = std::hypot(cosine, sine);
        if (!(length > 0) || !std::isfinite(length))
            return;
        Tensor r = a + (cosine * b + sine * c) / length;
        for (auto [j, k] : links)
            if ((r * *j - *k * r).norm() > tol * std::max(j->norm(), k->norm()))
                return;
        result.push_back(r);
    };
    Real length = first.head<2>().norm();
    if (length <= tol) {
        Tensor frame;
        frame.col(0) = u;
        frame.col(1) = v;
        frame.col(2) = z;
        auto harmonic = angular_constraint(onsites, a + b, anti, frame, tol);
        if (harmonic.q) {
            for (int k = 0; k < harmonic.q; ++k) {
                Real angle = (2 * std::numbers::pi_v<Real> * k - harmonic.phase) / harmonic.q;
                emit(std::cos(angle), std::sin(angle));
            }
            if (!result.empty())
                ++info.onsite_circles;
            return result;
        }
        emit(1, 0);
        emit(-1, 0);
        if (!result.empty())
            ++info.free_circles;
        return result;
    }
    first /= length;
    auto det = [&](Vec3 row) { return first.x() * row.y() - first.y() * row.x(); };
    rows([&](Vec3 row) {
        if (std::abs(det(row)) > std::abs(det(second)))
            second = row;
    });
    if (std::abs(det(second)) > tol) {
        Vec3 solution = first.cross(second);
        emit(-solution.x() / solution.z(), -solution.y() / solution.z());
    } else {
        // Intersect the single constraint with the unit circle.
        Real h = first.z();
        Real s = std::sqrt(std::max(Real(0), 1 - h * h));
        emit(h * first.x() - s * first.y(), h * first.y() + s * first.x());
        if (s > tol)
            emit(h * first.x() + s * first.y(), h * first.y() - s * first.x());
    }
    if (!result.empty())
        ++info.fixed_circles;
    return result;
}
Vec3 action(const Texture &data, const Link &k, bool field) {
    const auto &j = data.exchange.at(k);
    const auto &s = data.spins[k.b];
    if (j.isZero(0))
        return Vec3::Zero();
    return (j / j.norm()) * (field ? s.field : s.moment);
}
// For rank two or three the fit needs only one 3x3 SVD.
// U*V^T includes improper actions, with conjugation handled by the lift.
std::vector<Tensor> fits(const Vectors &from, const Vectors &to, const Span &span, Real tol,
                         const Links &links, const Onsites &onsites,
                         const std::optional<Axis> &axis, Vec3 target, bool antiunitary,
                         SymmetryInfo &info) {
    Tensor cross = Tensor::Zero();
    for (std::size_t i = 0; i < from.size(); ++i)
        cross.noalias() += to[i] * from[i].transpose();
    std::vector<Tensor> result;
    auto accept = [&](const Tensor &r) {
        for (std::size_t i = 0; i < from.size(); ++i)
            if ((r * from[i] - to[i]).norm() > tol * std::max(Real(1), from[i].norm()))
                return;
        result.push_back(r);
    };
    if (span.rank == 0 && !axis) {
        accept(Tensor::Identity());
        accept(-Tensor::Identity());
    } else if (span.rank < 2) {
        Vec3 n = axis ? axis->n : Vec3(span.basis.col(0));
        if (!axis)
            target = n;
        for (int sign : {1, -1}) {
            if (!axis && (n.dot(cross * n) < 0) != (sign < 0))
                continue;
            for (bool anti : {false, true}) {
                if (anti && !antiunitary)
                    continue;
                for (auto &r : circle(n, sign * target, anti, links, onsites, tol, info))
                    accept(r);
            }
        }
    } else {
        Eigen::JacobiSVD<Tensor> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
        if (svd.info() != Eigen::Success)
            return {};
        Tensor u = svd.matrixU(), v = svd.matrixV();
        accept(u * v.transpose());
        if (span.rank == 2) {
            u.col(2) *= -1;
            accept(u * v.transpose());
        }
    }
    return result;
}
} // namespace

std::vector<SymmetryGenerator> spin_space_candidates(const Input &in, const Model &m,
                                                     const Limits &l,
                                                     const std::vector<SymmetryGenerator> &sp,
                                                     SymmetryInfo &info) {
    const Real tol = l.symmetry_tensor_tolerance;
    auto data = in.local ? blocks(in, tol) : ordinary(in, tol);
    info.spatial_candidates = sp.size();
    std::size_t columns = 2 * (data.spins.size() + data.exchange.size());
    std::size_t bytes =
        2 * columns * sizeof(Vec3) + data.exchange.size() * sizeof(Links::value_type);
    std::size_t largest = 0;
    for (auto &s : data.spins)
        if (auto n = std::size_t(s.onsite.size())) {
            largest = std::max(largest, n);
            bytes += n * sizeof(Complex) + sizeof(Onsites::value_type) + sizeof(Links::value_type);
        }
    // Workspace for the spin lift, transformed operators and angular derivatives.
    bytes += 10 * largest * sizeof(Complex);
    if (bytes > l.symmetry->max_bytes)
        throw std::length_error("spin_space direction workspace exceeds max_bytes");
    // Fit one common rotation for each spatial map. The verification
    // lift takes it back to the actual axes at both ends of the map.
    const auto &frames = l.symmetry->axial_frames;
    if (!frames.empty()) {
        auto frame = [&](const Spin &s) -> const Tensor & {
            return frames.at(s.vertex).at(s.constituent);
        };
        for (auto &s : data.spins) {
            const auto &f = frame(s);
            s.field = f * s.field;
            s.moment = f * s.moment;
            if (s.onsite.size()) {
                auto u = spin_rotation(int(s.onsite.rows()) - 1, f, false, tol);
                s.onsite = u * s.onsite * u.adjoint();
            }
        }
        for (auto &[k, j] : data.exchange)
            j = frame(data.spins[k.a]) * j * frame(data.spins[k.b]).transpose();
    }
    Span span;
    Vectors from;
    from.reserve(columns);
    for (auto &s : data.spins) {
        from.push_back(s.moment);
        span.insert(s.moment, tol);
    }
    info.reference_rank = span.rank;
    for (auto &s : data.spins) {
        from.push_back(s.field);
        span.insert(s.field, tol);
    }
    for (auto &[k, j] : data.exchange)
        for (bool field : {false, true}) {
            from.push_back(action(data, k, field));
            span.insert(from.back(), tol);
        }
    info.vector_rank = span.rank;
    auto axis = span.rank == 0 ? anchor(data, tol) : std::nullopt;
    if (span.rank == 0 && !axis) {
        // A Cartesian onsite tensor obeys the very same intertwining equation
        // as a symmetric link. Same-spin self links are absent by construction.
        for (int i = 0; i < int(data.spins.size()); ++i) {
            auto &h = data.spins[i].onsite;
            if (!h.size())
                continue;
            Tensor q = onsite_line_tensor(h, tol);
            if (!q.isZero(0))
                data.exchange.emplace(Link{i, i, {}}, q);
        }
        axis = anchor(data, tol);
        info.onsite_axis = bool(axis);
    }
    info.axis_count = axis ? 1 : 0;
    std::vector<SymmetryGenerator> result;
    for (auto &g : sp)
        try {
            auto geometry = map_geometry(in, m, g, l);
            auto &op = geometry.op;
            auto map = [&](int i) {
                auto &s = data.spins[i];
                int k = in.local ? geometry.action.constituents[s.vertex][s.constituent] : 0;
                return data.start[op.basis_map[s.vertex]] + k;
            };
            auto image = [&](Link k) {
                auto d = rotate(op.rotation, k.delta) + op.basis_shift[data.spins[k.b].vertex] -
                         op.basis_shift[data.spins[k.a].vertex];
                Link target{map(k.a), map(k.b), d};
                require(data.exchange.contains(target), "spin_space_bond",
                        "missing mapped physical link");
                return target;
            };
            Vectors to;
            to.reserve(columns);
            for (int i = 0; i < int(data.spins.size()); ++i)
                to.push_back(data.spins[map(i)].moment);
            for (int i = 0; i < int(data.spins.size()); ++i)
                to.push_back(data.spins[map(i)].field);
            Links links;
            links.reserve(data.exchange.size());
            Onsites onsites;
            for (int i = 0; i < int(data.spins.size()); ++i) {
                auto &h = data.spins[i].onsite;
                auto &dest = data.spins[map(i)].onsite;
                if (h.size() && dest.size())
                    onsites.emplace_back(&h, &dest);
            }
            for (auto &[k, j] : data.exchange) {
                auto target = image(k);
                links.emplace_back(&j, &data.exchange.at(target));
                if (k.a == k.b && k.delta == Cell{})
                    continue; // Quadrupoles do not add directed vector columns.
                for (bool field : {false, true})
                    to.push_back(action(data, target, field));
            }
            Vec3 target = Vec3::Zero();
            if (axis)
                target = target_axis(*axis, data.exchange.at(image(axis->link)), tol);
            bool found = false;
            for (auto &r : fits(from, to, span, tol, links, onsites, axis, target,
                                l.symmetry->antiunitary, info)) {
                bool anti = r.determinant() < 0;
                if (anti && !l.symmetry->antiunitary)
                    continue;
                if (result.size() >= (l.symmetry->max_bytes - bytes) / sizeof(SymmetryGenerator))
                    throw std::length_error("spin_space candidates exceed max_bytes");
                auto &candidate = result.emplace_back(g);
                candidate.spin = r;
                candidate.antiunitary = anti;
                found = true;
            }
            require(found, "spin_space_fit", "no allowed orthogonal spin map for this placement");
        } catch (const Rejection &e) {
            ++info.rejected[e.reason];
            info.details.try_emplace(e.reason, e.detail);
        }
    // Prefer a unitary lift if both signs cover the same support.
    std::stable_partition(result.begin(), result.end(), [](auto &g) { return !g.antiunitary; });
    return result;
}
} // namespace glc::symmetry_detail
