#include "site_probe.hpp"
#include "exact_dyadic.hpp"
#include "finite_kernels.hpp"
#include "site_order.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace glc {
namespace {
using D = detail::ExactDyadic;
using Direction = std::array<D, 3>;

// Test proportionality on the stored operands, before either normalization
// or rotation. Even a one-ulp transverse component changes the path bound.
bool parallel(const Direction &v, const Vec3 &axis) {
    Eigen::Index pivot;
    axis.cwiseAbs().maxCoeff(&pivot);
    for (int k = 0; k < 3; ++k)
        if (!(v[k] * D(axis[pivot]) == v[pivot] * D(axis[k])))
            return false;
    return true;
}
Real projection(const Atom &site, int level) {
    return Real(site.twice_spin) / 2 - level;
}
int levels(const Atom &a, std::size_t order) {
    return site_level_cap(a.twice_spin, order, false) + 1;
}
} // namespace

bool use_site_probe(const Model &m, const Reference &ref, std::size_t order, const Limits &limits) {
    const bool forced = limits.site_level_bound;
    if (forced && (!limits.require_site_certificate || !limits.site_graphs ||
                   !limits.compact_states || !limits.reference_certificate))
        throw std::invalid_argument("site_level_bound needs require_site_certificate and "
                                    "compact site graphs with reference_certificate");
    if (!forced && (!limits.automatic_site_levels || !limits.site_graphs ||
                    !limits.compact_states || !limits.reference_certificate ||
                    std::none_of(m.atoms.begin(), m.atoms.end(), [order](const Atom &a) {
                        return site_level_cap(a.twice_spin, order, false) < a.twice_spin;
                    })))
        return false;
    if (!bounded_vacuum_supported(m, ref)) {
        if (forced)
            throw std::invalid_argument(
                "site_level_bound needs a supported bilinear Ising reference");
        return false;
    }
    if (order > max_induced_sites)
        throw std::invalid_argument("induced-site order limit is 23");
    return true;
}

bool SiteProbe::spin(const Model &m, const Reference &ref, std::size_t order, const Vec3 &direction,
                     const std::vector<Real> &weights, bool moment) {
    for (std::size_t a = 0; a < onsite.size(); ++a) {
        const auto &atom = m.atoms[a];
        const D w(weights.empty() ? Real(1) : weights.at(a));
        Direction v;
        for (int k = 0; k < 3; ++k) {
            if (moment) {
                for (int j = 0; j < 3; ++j)
                    v[k] += D(atom.g(j, k)) * D(direction[j]);
                v[k] = v[k] * D(m.mu_b);
            } else
                v[k] = D(direction[k]);
            v[k] = v[k] * w;
        }
        if (!parallel(v, ref.axes[a]))
            return false;
        const Vec3 axis = ref.axes[a].normalized();
        D component;
        for (int k = 0; k < 3; ++k)
            component += v[k] * D(axis[k]);
        for (int i = 0; i < levels(atom, order); ++i)
            onsite[a].push_back((component * D(projection(atom, i))).rounded());
    }
    return true;
}

bool SiteProbe::bond(const Model &m, const Reference &ref, std::size_t order, int id,
                     const Tensor &tensor) {
    if (id < 0 || std::size_t(id) >= m.bonds.size())
        throw std::invalid_argument("invalid observable bond index");
    const auto &b = m.bonds[id];
    const auto &a = m.atoms[b.a], &c = m.atoms[b.b];
    const auto &left = ref.axes[b.a], &right = ref.axes[b.b];
    // Each column must be parallel to the first axis and each row to
    // the second. Conserving total magnetization alone is insufficient.
    for (int i = 0; i < 3; ++i) {
        Direction row, column;
        for (int j = 0; j < 3; ++j) {
            row[j] = D(tensor(i, j));
            column[j] = D(tensor(j, i));
        }
        if (!parallel(row, right) || !parallel(column, left))
            return false;
    }
    const Vec3 u = left.normalized(), v = right.normalized();
    D coefficient;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            coefficient += D(u[i]) * D(tensor(i, j)) * D(v[j]);
    const int da = levels(a, order), dc = levels(c, order);
    auto &values = bonds[id];
    values.resize(da * dc);
    for (int j = 0; j < dc; ++j)
        for (int i = 0; i < da; ++i)
            values[i + da * j] +=
                (coefficient * D(projection(a, i)) * D(projection(c, j))).rounded();
    return true;
}

bool SiteProbe::matrix(const Model &m, const Reference &ref, std::size_t order, bool link, int id,
                       const Matrix &op) {
    // Explicit matrix inputs are in the laboratory S_z basis. A signed
    // z reference only permutes the levels. Inspect *all* rows first.
    for (Eigen::Index j = 0; j < op.cols(); ++j)
        for (Eigen::Index i = 0; i < op.rows(); ++i)
            if (i == j ? op(i, j).imag() != 0 : op(i, j) != Complex{})
                return false;
    const int a = link ? m.bonds.at(id).a : id;
    const int b = link ? m.bonds.at(id).b : a;
    const auto aligned = [&](int k) { return ref.axes[k][0] == 0 && ref.axes[k][1] == 0; };
    if (!aligned(a) || !aligned(b))
        return (op.diagonal().array() == Complex{}).all();
    const auto index = [&](int k, int i) {
        return ref.axes[k][2] < 0 ? m.atoms[k].twice_spin - i : i;
    };
    const int stride = m.atoms[a].twice_spin + 1;
    auto &values = link ? bonds.at(id) : onsite.at(id);
    for (int j = 0; j < (link ? levels(m.atoms[b], order) : 1); ++j)
        for (int i = 0; i < levels(m.atoms[a], order); ++i) {
            const int r = index(a, i) + (link ? stride * index(b, j) : 0);
            values.push_back(op(r, r).real());
        }
    return true;
}

void SiteProbe::apply(Prepared &p) const {
    p.has_observable = true;
    auto insert = [&](Matrix &q, const std::vector<Real> &values) {
        if (values.empty())
            return;
        if (values.size() != std::size_t(q.rows()))
            throw std::logic_error("inconsistent bounded probe dimension");
        for (std::size_t j = 0; j < values.size(); ++j) {
            if (!std::isfinite(values[j]))
                throw std::invalid_argument("nonfinite site observable");
            q(j, j) = values[j];
        }
        p.background_observable += values.front();
    };
    for (std::size_t a = 0; a < onsite.size(); ++a)
        insert(p.q_onsite.at(a), onsite[a]);
    for (std::size_t b = 0; b < bonds.size(); ++b) {
        insert(p.q_bonds.at(b), bonds[b]);
        if (std::any_of(bonds[b].begin(), bonds[b].end(), [](Real x) { return x != 0; }))
            p.diagonal_links[b] = true;
    }
}

// This is one shared preparation, before worker dispatch. Include copies of
// H, V and Q, spin and rotation matrices, and temporary products. In
// particular, the ordinary path allocates zero Q matrices on unused bonds.
void check_site_preparation(const Model &m, std::size_t order, bool bounded, std::size_t bytes) {
    if (!bounded)
        m.validate();
    auto dimension = [&](int a) -> std::size_t {
        const auto &atom = m.atoms[a];
        return bounded ? levels(atom, order) : atom.twice_spin + 1;
    };
    auto charge = [&](std::size_t d, std::size_t count) {
        if (bytes / sizeof(Complex) / count / d < d)
            throw std::length_error(
                "site observable preparation exceeds max_local_workspace_bytes");
        bytes -= sizeof(Complex) * count * d * d;
    };
    for (std::size_t a = 0; a < m.atoms.size(); ++a)
        charge(dimension(a), 16);
    for (const auto &b : m.bonds)
        charge(dimension(b.a) * dimension(b.b), 12);
}
} // namespace glc
