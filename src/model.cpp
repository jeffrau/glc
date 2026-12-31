#include "exact_zero.hpp"
#include "glc/clusters.hpp"
#include "ising_reference.hpp"
#include "particle_grading.hpp"
#include "reference_diagonal.hpp"
#include "support_workspace.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
namespace glc {
Cell operator+(Cell a, Cell b) {
    for (int k = 0; k < 3; ++k)
        a[k] += b[k];
    return a;
}
Cell operator-(Cell a, Cell b) {
    for (int k = 0; k < 3; ++k)
        a[k] -= b[k];
    return a;
}
Real checked_real(Complex z, const std::string &context) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag()) ||
        std::abs(z.imag()) > 1e-10L * (1 + std::abs(z.real())))
        throw std::runtime_error(context + ": expected a finite real value");
    return z.real();
}
static Matrix cleaned(Matrix m) {
    Real scale = m.cwiseAbs().maxCoeff();
    if (scale > 0)
        for (int i = 0; i < m.size(); ++i)
            if (std::abs(m.data()[i]) < 1e-16L * scale)
                m.data()[i] = 0;
    return m;
}
void Model::validate() const {
    validate_site_input();
    for (const auto &a : atoms)
        if (a.twice_spin > 100)
            throw std::invalid_argument(
                "spin above 50 requires certified compact site levels; "
                "this calculation would build full spin matrices");
}
void Model::validate_site_input() const {
    if (dimension < 1 || dimension > 3 || atoms.empty())
        throw std::invalid_argument("model needs dimension 1..3 and at least one basis site");
    if (!field.allFinite() || !lattice.allFinite() || !std::isfinite(mu_b))
        throw std::invalid_argument("nonfinite model data");
    for (const auto &a : atoms) {
        if (a.twice_spin < 1 || a.twice_spin == std::numeric_limits<int>::max())
            throw std::invalid_argument("twice_spin must be positive with 2S+1 in the index range");
        if (!a.g.allFinite() || !a.position.allFinite() || (a.field && !a.field->allFinite()))
            throw std::invalid_argument("nonfinite site data");
        int d = a.twice_spin + 1;
        if (a.onsite.size() &&
            (a.onsite.rows() != d || a.onsite.cols() != d || !a.onsite.allFinite() ||
             (a.onsite - a.onsite.adjoint()).norm() > 1e-12L * (1 + a.onsite.norm())))
            throw std::invalid_argument(
                "onsite operator must be a finite Hermitian (2S+1) square matrix");
    }
    std::set<std::tuple<int, int, Cell>> seen;
    for (const auto &b : bonds) {
        if (b.a < 0 || b.b < 0 || b.a >= int(atoms.size()) || b.b >= int(atoms.size()) ||
            !b.exchange.allFinite())
            throw std::invalid_argument("invalid exchange bond");
        for (int k = dimension; k < 3; ++k)
            if (b.displacement[k] != 0)
                throw std::invalid_argument("bond translation exceeds lattice dimension");
        if (b.a == b.b && b.displacement == Cell{})
            throw std::invalid_argument("same-site interactions belong in onsite");
        auto key = std::min(std::tuple{b.a, b.b, b.displacement},
                            std::tuple{b.b, b.a, Cell{} - b.displacement});
        if (!seen.insert(key).second)
            throw std::invalid_argument(
                "duplicate physical bond: combine its tensors and list one orientation only");
    }
}
std::array<Matrix, 3> spin_matrices(int twice_spin) {
    return spin_matrices(twice_spin, twice_spin);
}
std::array<Matrix, 3> spin_matrices(int twice_spin, int max_level) {
    if (max_level < 1 || max_level > twice_spin || twice_spin == std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid spin or maximum spin level");
    int d = max_level + 1;
    Real s = twice_spin / Real(2);
    Matrix plus = Matrix::Zero(d, d), z = Matrix::Zero(d, d);
    for (int k = 0; k < d; ++k) {
        Real m = s - k;
        z(k, k) = m;
        if (k > 0)
            plus(k - 1, k) = std::sqrt(Real(k) * (twice_spin - k + 1));
    }
    Matrix minus = plus.adjoint();
    return {Matrix((plus + minus) / Real(2)), Matrix((plus - minus) * Complex(0, -Real(0.5))), z};
}
Matrix onsite_hamiltonian(const Model &m, int a) {
    auto s = spin_matrices(m.atoms[a].twice_spin);
    int d = m.atoms[a].twice_spin + 1;
    Matrix h = Matrix::Zero(d, d);
    if (m.atoms[a].onsite.size())
        h = m.atoms[a].onsite;
    Vec3 effective = m.atoms[a].spin_field(m.field, m.mu_b);
    for (int k = 0; k < 3; ++k)
        h -= effective[k] * s[k];
    return h;
}
static Matrix tensor_product(const Matrix &a, const Matrix &b) {
    Matrix r(a.rows() * b.rows(), a.cols() * b.cols());
    for (int i = 0; i < b.rows(); ++i)
        for (int j = 0; j < b.cols(); ++j)
            r.block(i * a.rows(), j * a.cols(), a.rows(), a.cols()) = b(i, j) * a;
    return r; // First site's digit varies fastest.
}
Matrix exchange_matrix(const std::array<Matrix, 3> &a, const std::array<Matrix, 3> &b,
                       const Tensor &j) {
    int d = a[0].rows() * b[0].rows();
    Matrix r = Matrix::Zero(d, d);
    for (int u = 0; u < 3; ++u)
        for (int v = 0; v < 3; ++v)
            if (j(u, v) != 0)
                r += j(u, v) * tensor_product(a[u], b[v]);
    return r;
}
static Observable empty_observable(const Model &m) {
    Observable q;
    for (const auto &a : m.atoms)
        q.onsite.push_back(Matrix::Zero(a.twice_spin + 1, a.twice_spin + 1));
    for (const auto &b : m.bonds) {
        int d = (m.atoms[b.a].twice_spin + 1) * (m.atoms[b.b].twice_spin + 1);
        q.bonds.push_back(Matrix::Zero(d, d));
    }
    return q;
}
Observable spin_observable(const Model &m, Vec3 direction, const std::vector<Real> &weights,
                           bool moment) {
    m.validate();
    if (!direction.allFinite() || (!weights.empty() && weights.size() != m.atoms.size()))
        throw std::invalid_argument("invalid spin-observable direction/weights");
    auto q = empty_observable(m);
    q.enabled = true;
    q.name = moment ? "magnetic_moment" : "spin_projection";
    for (std::size_t a = 0; a < m.atoms.size(); ++a) {
        auto s = spin_matrices(m.atoms[a].twice_spin);
        Vec3 v = direction;
        if (moment)
            v = m.mu_b * m.atoms[a].g.transpose() * v;
        Real w = weights.empty() ? 1 : weights[a];
        for (int k = 0; k < 3; ++k)
            q.onsite[a] += w * v[k] * s[k];
    }
    return q;
}
Observable bond_observable(const Model &m, const std::vector<int> &ids, const Tensor &t) {
    m.validate();
    auto q = empty_observable(m);
    q.enabled = true;
    q.name = "bond_operator";
    for (int id : ids) {
        if (id < 0 || id >= int(m.bonds.size()))
            throw std::invalid_argument("invalid observable bond index");
        const auto &b = m.bonds[id];
        q.bonds[id] += exchange_matrix(spin_matrices(m.atoms[b.a].twice_spin),
                                       spin_matrices(m.atoms[b.b].twice_spin), t);
    }
    return q;
}
void Observable::validate(const Model &m) const {
    if (!enabled)
        return;
    if (onsite.size() != m.atoms.size() || bonds.size() != m.bonds.size())
        throw std::invalid_argument("observable dimensions do not match model");
    auto check = [](const Matrix &x, int d, const char *error) {
        if (x.rows() != d || x.cols() != d)
            throw std::invalid_argument(error);
        if (!x.allFinite() || (x - x.adjoint()).norm() > 1e-12L * (1 + x.norm()))
            throw std::invalid_argument("observable must be finite and Hermitian");
    };
    for (std::size_t i = 0; i < onsite.size(); ++i)
        check(onsite[i], m.atoms[i].twice_spin + 1, "observable onsite dimension mismatch");
    for (std::size_t i = 0; i < bonds.size(); ++i) {
        const auto &b = m.bonds[i];
        int d = (m.atoms.at(b.a).twice_spin + 1) * (m.atoms.at(b.b).twice_spin + 1);
        check(bonds[i], d, "observable bond dimension mismatch");
    }
}
static Observable complete_observable(const Model &m, const Observable &input) {
    input.validate(m);
    return input.enabled ? input : empty_observable(m);
}
Prepared prepare_high_temperature(const Model &m, const Observable &input) {
    m.validate();
    auto q = complete_observable(m, input);
    Prepared p;
    p.model = &m;
    p.has_observable = q.enabled;
    for (std::size_t a = 0; a < m.atoms.size(); ++a) {
        p.spins.push_back(spin_matrices(m.atoms[a].twice_spin));
        Matrix h = onsite_hamiltonian(m, a);
        p.onsite.push_back(h);
        p.q_onsite.push_back(q.onsite[a]);
        if (!exact_zero(h) || !exact_zero(q.onsite[a]))
            p.terms.push_back({-1, {{Cell{}, int(a)}}, h, q.onsite[a]});
    }
    for (std::size_t i = 0; i < m.bonds.size(); ++i) {
        const auto &b = m.bonds[i];
        Matrix h = exchange_matrix(p.spins[b.a], p.spins[b.b], b.exchange);
        p.bond_h.push_back(h);
        p.q_bonds.push_back(q.bonds[i]);
        if (!exact_zero(h) || !exact_zero(q.bonds[i]))
            p.terms.push_back({int(i), {{Cell{}, b.a}, {b.displacement, b.b}}, h, q.bonds[i]});
    }
    p.diagonal_links.resize(m.bonds.size(), false);
    return p;
}
Matrix Reference::high_field_onsite(const Model &m, int a) const {
    if (kind != Kind::HighField)
        throw std::invalid_argument("high-field reference required");
    if (fields.empty())
        return onsite_hamiltonian(m, a);
    if (fields.size() != m.atoms.size() || !axes.empty())
        throw std::invalid_argument("reference_fields needs one field per site and no reference_axes");
    const auto &field = fields.at(a);
    if (!field.allFinite() || field.isZero(0) || !std::isfinite(field.stableNorm()))
        throw std::invalid_argument("reference_fields needs finite nonzero spin fields");
    const auto spin = spin_matrices(m.atoms.at(a).twice_spin);
    return -(field[0] * spin[0] + field[1] * spin[1] + field[2] * spin[2]);
}

bool Reference::has_auxiliary_field() const {
    if (!auxiliary_field.empty() && auxiliary_field.size() != axes.size())
        throw std::invalid_argument("auxiliary_field needs one strength per reference axis");
    bool active = false;
    for (Real t : auxiliary_field) {
        if (!std::isfinite(t))
            throw std::invalid_argument("auxiliary_field strengths must be finite");
        active |= t != 0;
    }
    if (active && kind != Kind::Ising)
        throw std::invalid_argument("auxiliary_field requires Ising reference axes");
    return active;
}

Matrix Reference::split_ising_onsite(Matrix &h, std::size_t site, int twice_spin) const {
    // h is in descending local m order. Keep the physical off-diagonal
    // elements in h for symmetry checks. Only its diagonal contributes to H0.
    Matrix v = h;
    const Real t = auxiliary_field.empty() ? 0 : auxiliary_field.at(site);
    for (int level = 0; level < h.rows(); ++level) {
        // The index space can be truncated. Use the physical S even then.
        const Real counter = t * (Real(twice_spin) / 2 - level);
        h(level, level) -= counter;
        v(level, level) = counter;
    }
    return v;
}

Prepared prepare_zero_temperature(const Model &m, const Observable &input, const Reference &r) {
    return prepare_pair_operators(m, input, r, {});
}

Prepared prepare_pair_operators(const Model &m, const Observable &input, const Reference &r,
                                const std::vector<ParticleFrame> &grading) {
    m.validate();
    auto q = complete_observable(m, input);
    Prepared p;
    p.model = &m;
    p.ising = r.kind == Reference::Kind::Ising;
    r.has_auxiliary_field(); // Validate also for direct preparation and symmetry inspection.
    p.has_observable = q.enabled;
    if (!grading.empty() && (p.ising || grading.size() != m.atoms.size()))
        throw std::logic_error("inconsistent high-field particle frames");
    if (p.ising && !r.fields.empty())
        throw std::invalid_argument("reference_fields requires high_field");
    if (p.ising && r.axes.size() != m.atoms.size())
        throw std::invalid_argument("Ising reference needs one polarization axis per basis site");
    auto &u = p.frames;
    for (std::size_t a = 0; a < m.atoms.size(); ++a) {
        auto spin = spin_matrices(m.atoms[a].twice_spin);
        const Matrix onsite = p.ising ? onsite_hamiltonian(m, a) : r.high_field_onsite(m, a);
        Matrix diagonalized = onsite;
        if (p.ising) {
            Vec3 axis = r.axes[a];
            if (!axis.allFinite() || std::abs(axis.norm() - 1) > 1e-10L)
                throw std::invalid_argument("reference axes must be unit vectors");
            diagonalized.setZero();
            for (int k = 0; k < 3; ++k)
                diagonalized -= axis[k] * spin[k];
        }
        Matrix basis;
        if (!grading.empty()) {
            basis = grading[a].basis;
        } else {
            Eigen::SelfAdjointEigenSolver<Matrix> es(diagonalized);
            if (es.info() != Eigen::Success)
                throw std::runtime_error("onsite eigensolver failed");
            if (!p.ising && es.eigenvalues()[1] - es.eigenvalues()[0] <=
                                1e-14L * (es.eigenvalues().maxCoeff() - es.eigenvalues().minCoeff()))
                throw std::invalid_argument(
                    "strong-field reference has a degenerate local ground state");
            basis = es.eigenvectors();
        }
        u.push_back(basis);
        for (auto &s : spin) {
            s = cleaned(basis.adjoint() * s * basis);
        }
        p.spins.push_back(spin);
        Matrix h, v;
        if (grading.empty()) {
            h = cleaned(basis.adjoint() * onsite * basis);
            if (p.ising)
                v = r.split_ising_onsite(h, a, m.atoms[a].twice_spin);
            p.background_energy += checked_real(h(0, 0), "reference energy");
        } else {
            // Store the validated gaps directly. Rotating a large scalar offset
            // back into H0 loses precision in energy differences.
            const auto &frame = grading[a];
            h = Matrix::Zero(basis.rows(), basis.rows());
            for (int n = 0; n < h.rows(); ++n)
                h(n, n) = frame.gaps[n];
            p.background_energy += frame.vacuum_energy;
        }
        p.onsite.push_back(h);
        p.q_onsite.push_back(cleaned(basis.adjoint() * q.onsite[a] * basis));
        p.background_observable += checked_real(p.q_onsite.back()(0, 0), "reference observable");
        if (p.ising || !r.fields.empty()) {
            if (!p.ising) {
                // Keep the entire counterterm, including diagonal and scalar
                // pieces. Form the difference before changing the local frame.
                v = basis.adjoint() * (onsite_hamiltonian(m, a) - onsite) * basis;
                v = cleaned(std::move(v));
            }
            if (!exact_zero(v))
                p.terms.push_back({-1, {{Cell{}, int(a)}}, v, Matrix::Zero(v.rows(), v.cols())});
        }
    }
    for (std::size_t i = 0; i < m.bonds.size(); ++i) {
        const auto &b = m.bonds[i];
        Matrix h = cleaned(exchange_matrix(p.spins[b.a], p.spins[b.b], b.exchange));
        p.bond_h.push_back(h);
        Matrix ub = tensor_product(u[b.a], u[b.b]);
        p.q_bonds.push_back(cleaned(ub.adjoint() * q.bonds[i] * ub));
        p.background_observable += checked_real(p.q_bonds.back()(0, 0), "reference observable");
        Matrix v = h;
        if (p.ising) {
            p.background_energy += checked_real(h(0, 0), "reference energy");
            v.diagonal().setZero();
            v = cleaned(v);
        }
        bool link = p.ising && h.diagonal().norm() != 0;
        // An inserted bond observable can connect otherwise independent fluctuations.
        if (q.enabled && q.bonds[i].norm() != 0)
            link = true;
        p.diagonal_links.push_back(link);
        if (v.norm() != 0)
            p.terms.push_back({int(i),
                               {{Cell{}, b.a}, {b.displacement, b.b}},
                               v,
                               Matrix::Zero(v.rows(), v.cols())});
    }
    return p;
}
void check_ising_reference(const Model &m, const Reference &r) {
    // Only projections on the axes enter H0. Do not build spin matrices for
    // the couplings. Large spins have compact levels and no onsite matrix.
    const std::size_t n = m.atoms.size();
    if (r.kind != Reference::Kind::Ising || r.axes.size() != n)
        return;
    m.validate_site_input();
    r.has_auxiliary_field();
    auto axes = r.axes;
    for (auto &axis : axes) {
        if (!axis.allFinite() || std::abs(axis.norm() - 1) > 1e-10L)
            throw std::invalid_argument("reference axes must be unit vectors");
        axis.normalize();
    }
    std::vector<std::vector<Real>> spin(n), onsite(n);
    std::vector<int> levels;
    Real scale = 0;
    for (std::size_t a = 0; a < n; ++a) {
        const auto &atom = m.atoms[a];
        const Real S = Real(atom.twice_spin) / 2;
        Real field = atom.spin_field(m.field, m.mu_b).dot(axes[a]);
        if (!r.auxiliary_field.empty())
            field += r.auxiliary_field[a];
        if (!atom.onsite.size()) {
            // The energy is linear in this projection, so |m|=S is enough,
            // unless the site couples to its own copies. Then it is quadratic.
            const bool own = std::any_of(m.bonds.begin(), m.bonds.end(), [&](const Bond &b) {
                return b.a == int(a) && b.b == int(a);
            });
            if (own && atom.twice_spin < 65536)
                for (int k = 0; k <= atom.twice_spin; ++k)
                    spin[a].push_back(S - k);
            else if (own)
                spin[a] = {S, S - 1, -S};
            else
                spin[a] = {S, -S};
            for (Real x : spin[a])
                onsite[a].push_back(-field * x);
        } else {
            auto s = spin_matrices(atom.twice_spin);
            Matrix axis = -axes[a][0] * s[0] - axes[a][1] * s[1] - axes[a][2] * s[2];
            Eigen::SelfAdjointEigenSolver<Matrix> solver(axis);
            if (solver.info() != Eigen::Success)
                throw std::runtime_error("onsite eigensolver failed");
            const auto &u = solver.eigenvectors();
            Matrix h = u.adjoint() * atom.onsite * u;
            for (int k = 0; k < h.rows(); ++k) {
                spin[a].push_back(S - k);
                onsite[a].push_back(h(k, k).real() - field * (S - k));
            }
        }
        levels.push_back(int(spin[a].size()));
        Real center = onsite[a].front(), extent = 0;
        for (Real &e : onsite[a]) {
            e -= center;
            extent = std::max(extent, std::abs(e));
        }
        scale += extent;
    }
    std::vector<Real> j;
    for (auto &b : m.bonds) {
        j.push_back(axes.at(b.a).dot(b.exchange * axes.at(b.b)));
        scale += std::abs(j.back() * spin[b.a][0] * spin[b.b][0]);
    }
    check_ising_reference<Real>(
        levels, std::vector<int>(n),
        [&](const std::vector<int> &s) {
            Real e = 0;
            for (std::size_t a = 0; a < n; ++a)
                e += onsite[a][s[a]];
            for (std::size_t i = 0; i < j.size(); ++i) {
                const auto &b = m.bonds[i];
                e += j[i] * spin[b.a][s[b.a]] * spin[b.b][s[b.b]];
            }
            return e;
        },
        1e-12L * scale);
}
namespace {
template <class Layout>
void fill_layout(Layout &basis, const Model &m, std::optional<std::size_t> max_states) {
    auto &sites = basis.sites;
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    for (const auto &site : sites) {
        const int twice = m.atoms.at(site.basis).twice_spin;
        if (twice < 0 || twice == std::numeric_limits<int>::max())
            throw std::overflow_error("local dimension outside the state index range");
        const int d = twice + 1;
        // Compare before multiplying. In particular size_t can be narrower
        // than the address type on wasm32.
        if (max_states && std::uint64_t(basis.size) > *max_states / std::size_t(d))
            throw std::runtime_error("cluster Hilbert space exceeds max_states; lower order or "
                                     "increase the explicit limit");
        if (basis.size > std::numeric_limits<decltype(basis.size)>::max() / d)
            throw std::overflow_error("cluster Hilbert space exceeds the product-state index range");
        basis.strides.push_back(basis.size);
        basis.dims.push_back(d);
        basis.binary = basis.binary && d == 2;
        basis.size *= d;
    }
}
int site_index(const std::vector<Site> &sites, Site s) {
    auto i = std::lower_bound(sites.begin(), sites.end(), s);
    return i == sites.end() || *i != s ? -1 : int(i - sites.begin());
}
} // namespace
Basis::Basis(const Model &m, std::vector<Site> s, const Limits &limits)
    : Basis(m, std::move(s), limits.max_states) {
    support_bytes = limits.support_bytes_per_worker();
}
Basis::Basis(const Model &m, std::vector<Site> s, std::optional<std::size_t> max_states)
    : sites(std::move(s)) {
    fill_layout(*this, m, max_states);
}
int Basis::index(Site s) const { return site_index(sites, s); }

product_layout::product_layout(const Model &m, std::vector<Site> s, const Limits &limits)
    : sites(std::move(s)), support_bytes(limits.support_bytes_per_worker()) {
    fill_layout(*this, m, limits.max_states);
}
int product_layout::index(Site s) const { return site_index(sites, s); }
template <class Add>
static void embedded_entries(const Basis &basis, const std::vector<Site> &sites, const Matrix &op,
                             Add add) {
    std::vector<int> ids;
    int local_size = 1;
    for (auto s : sites) {
        int i = basis.index(s);
        if (i < 0)
            throw std::logic_error("operator site missing from cluster");
        ids.push_back(i);
        local_size *= basis.dims[i];
    }
    if (op.rows() != local_size || op.cols() != local_size)
        throw std::logic_error("operator embedding dimension mismatch");
    for (int ket = 0; ket < basis.size; ++ket) {
        int col = 0, stride = 1, base = ket;
        for (int i : ids) {
            int digit = basis.digit(ket, i);
            col += stride * digit;
            stride *= basis.dims[i];
            base -= digit * basis.strides[i];
        }
        for (int row = 0; row < local_size; ++row)
            if (op(row, col) != Complex{}) {
                int bra = base, rem = row;
                for (int i : ids) {
                    bra += (rem % basis.dims[i]) * basis.strides[i];
                    rem /= basis.dims[i];
                }
                add(bra, ket, op(row, col));
            }
    }
}
void add_embedded(Matrix &out, const Basis &basis, const std::vector<Site> &sites,
                  const Matrix &op) {
    if (out.rows() != basis.size || out.cols() != basis.size)
        throw std::logic_error("embedding destination dimension mismatch");
    embedded_entries(basis, sites, op,
                     [&](int row, int col, Complex value) { out(row, col) += value; });
}
void add_embedded(std::vector<Eigen::Triplet<Complex>> &entries, const Basis &basis,
                  const std::vector<Site> &sites, const Matrix &op) {
    embedded_entries(basis, sites, op, [&](int row, int col, Complex value) {
        detail::check_triplet_growth(entries, basis.support_bytes);
        entries.emplace_back(row, col, value);
    });
}
Matrix embed(const Basis &basis, const std::vector<Site> &sites, const Matrix &op) {
    Matrix out = Matrix::Zero(basis.size, basis.size);
    add_embedded(out, basis, sites, op);
    return out;
}
static std::set<std::pair<int, Cell>> touching_bonds(const Model &m,
                                                     const std::vector<Site> &sites) {
    std::set<std::pair<int, Cell>> out;
    for (const auto &s : sites)
        for (std::size_t i = 0; i < m.bonds.size(); ++i) {
            const auto &b = m.bonds[i];
            if (b.a == s.basis)
                out.emplace(i, s.cell);
            if (b.b == s.basis)
                out.emplace(i, s.cell - b.displacement);
        }
    return out;
}
template <class Output>
static void add_support(Output &out, const Prepared &p, const Basis &basis,
                        const std::vector<Matrix> &onsite, const std::vector<Matrix> &bonds,
                        bool diagonal_only, bool include_bonds, const Site *frozen = nullptr) {
    for (const auto &s : basis.sites) {
        Matrix x = onsite[s.basis];
        if (diagonal_only)
            x = Matrix(x.diagonal().asDiagonal());
        add_embedded(out, basis, {s}, x);
    }
    if (include_bonds)
        for (auto [id, origin] : touching_bonds(*p.model, basis.sites)) {
            const auto &b = p.model->bonds[id];
            Site a{origin, b.a}, s{origin + b.displacement, b.b};
            int ia = basis.index(a), ib = basis.index(s);
            Matrix x = bonds[id];
            if (diagonal_only)
                x = Matrix(x.diagonal().asDiagonal());
            if (ia >= 0 && ib >= 0)
                add_embedded(out, basis, {a, s}, x);
            else if (ia >= 0) {
                int d = p.model->atoms[b.a].twice_spin + 1, level = frozen && s == *frozen ? 1 : 0;
                add_embedded(out, basis, {a}, Matrix(x.block(d * level, d * level, d, d)));
            } else {
                int da = p.model->atoms[b.a].twice_spin + 1,
                    db = p.model->atoms[b.b].twice_spin + 1;
                Matrix local(db, db);
                for (int i = 0; i < db; ++i)
                    for (int j = 0; j < db; ++j)
                        local(i, j) = x((frozen && a == *frozen ? 1 : 0) + da * i,
                                        (frozen && a == *frozen ? 1 : 0) + da * j);
                add_embedded(out, basis, {s}, local);
            }
        }
}
Matrix support_observable(const Prepared &p, const Basis &basis) {
    Matrix out = Matrix::Zero(basis.size, basis.size);
    add_support(out, p, basis, p.q_onsite, p.q_bonds, false, true);
    return out;
}
Sparse sparse_support_observable(const Prepared &p, const Basis &basis) {
    std::vector<Eigen::Triplet<Complex>> entries;
    add_support(entries, p, basis, p.q_onsite, p.q_bonds, false, true);
    Sparse out(basis.size, basis.size);
    out.setFromTriplets(entries.begin(), entries.end());
    out.prune([](int, int, Complex value) { return value != Complex{}; });
    return out;
}
std::vector<Real> reference_energies(const Prepared &p, const Basis &basis, const Site *frozen,
                                     bool binary_fast) {
    detail::check_support(basis.size, sizeof(Real), basis.support_bytes);
    std::vector<Real> out(basis.size, 0);
    if (binary_fast && basis.binary) {
        // Every diagonal two-level Hamiltonian is a quadratic occupation form.
        // Add the lowest occupied bit to an already computed configuration:
        // E(n) = E(n without i) + Delta_i + sum_j Gamma_ij n_j.
        // This retains the complete reference spectrum and frozen boundary.
        std::vector<Real> local(basis.sites.size());
        std::vector<std::vector<std::pair<unsigned, Real>>> links(basis.sites.size());
        for (std::size_t i = 0; i < basis.sites.size(); ++i) {
            const Matrix &h = p.onsite[basis.sites[i].basis];
            local[i] = checked_real(h(1, 1) - h(0, 0), "binary onsite excitation energy");
        }
        if (p.ising)
            for (auto [id, origin] : touching_bonds(*p.model, basis.sites)) {
                const auto &bond = p.model->bonds[id];
                Site a{origin, bond.a}, b{origin + bond.displacement, bond.b};
                const int ia = basis.index(a), ib = basis.index(b);
                const Matrix &h = p.bond_h[id];
                if (ia >= 0 && ib >= 0) {
                    local[ia] += checked_real(h(1, 1) - h(0, 0), "binary bond endpoint energy");
                    local[ib] += checked_real(h(2, 2) - h(0, 0), "binary bond endpoint energy");
                    const Real interaction = checked_real(h(3, 3) - (h(1, 1) + h(2, 2)) + h(0, 0),
                                                          "binary bond interaction");
                    if (interaction != 0)
                        links[std::min(ia, ib)].emplace_back(1U << std::max(ia, ib), interaction);
                } else {
                    const int outside_a = frozen && a == *frozen ? 1 : 0;
                    const int outside_b = frozen && b == *frozen ? 1 : 0;
                    const int da = p.model->atoms[bond.a].twice_spin + 1;
                    const int ref = (ia < 0 ? outside_a : 0) + da * (ib < 0 ? outside_b : 0);
                    const int flip = ref + (ia >= 0 ? 1 : da);
                    local[ia >= 0 ? ia : ib] +=
                        checked_real(h(flip, flip) - h(ref, ref), "binary frozen-boundary energy");
                }
            }
        for (unsigned state = 1; state < unsigned(basis.size); ++state) {
            const int site = std::countr_zero(state);
            const unsigned previous = state & (state - 1);
            Real energy = out[previous] + local[site];
            for (auto [neighbor, interaction] : links[site])
                if (previous & neighbor)
                    energy += interaction;
            out[state] = energy;
        }
        return out;
    }
    for (std::size_t site = 0; site < basis.sites.size(); ++site) {
        const Matrix &h = p.onsite[basis.sites[site].basis];
        std::vector<Real> delta(basis.dims[site]);
        for (int level = 0; level < basis.dims[site]; ++level)
            delta[level] = checked_real(h(level, level) - h(0, 0), "onsite excitation energy");
        for (int state = 0; state < basis.size; ++state)
            out[state] += delta[basis.digit(state, site)];
    }
    if (p.ising)
        for (auto [id, origin] : touching_bonds(*p.model, basis.sites)) {
            const auto &bond = p.model->bonds[id];
            Site a{origin, bond.a}, b{origin + bond.displacement, bond.b};
            int ia = basis.index(a), ib = basis.index(b),
                da = p.model->atoms[bond.a].twice_spin + 1;
            int outside_a = frozen && a == *frozen ? 1 : 0,
                outside_b = frozen && b == *frozen ? 1 : 0;
            int ref = (ia < 0 ? outside_a : 0) + da * (ib < 0 ? outside_b : 0);
            const Matrix &h = p.bond_h[id];
            std::vector<Real> delta(h.rows());
            for (int level = 0; level < h.rows(); ++level)
                delta[level] =
                    checked_real(h(level, level) - h(ref, ref), "bond excitation energy");
            for (int state = 0; state < basis.size; ++state) {
                int left = ia >= 0 ? basis.digit(state, ia) : outside_a;
                int right = ib >= 0 ? basis.digit(state, ib) : outside_b;
                out[state] += delta[left + da * right];
            }
        }
    return out;
}

std::vector<ReferenceDiagonal::Term> reference_terms(const Prepared &p,
                                                     const std::vector<Site> &sites,
                                                     const std::vector<Site> &frozen) {
    std::vector<ReferenceDiagonal::Term> terms;
    auto index = [&](Site site) {
        auto it = std::lower_bound(sites.begin(), sites.end(), site);
        return it == sites.end() || *it != site ? -1 : int(it - sites.begin());
    };
    auto add = [&](int a, int b, int da, std::vector<Real> cost) {
        if (std::any_of(cost.begin(), cost.end(), [](Real x) { return x != 0; }))
            terms.push_back({a, b, da, std::move(cost)});
    };
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const Matrix &h = p.onsite[sites[i].basis];
        std::vector<Real> cost(h.rows());
        for (int level = 0; level < h.rows(); ++level)
            cost[level] = checked_real(h(level, level) - h(0, 0), "reference onsite cost");
        add(i, -1, h.rows(), std::move(cost));
    }
    if (p.ising)
        for (auto [id, origin] : touching_bonds(*p.model, sites)) {
            const auto &bond = p.model->bonds[id];
            const Site left{origin, bond.a}, right{origin + bond.displacement, bond.b};
            const int a = index(left), b = index(right);
            const int da = p.model->atoms[bond.a].twice_spin + 1;
            const Matrix &h = p.bond_h[id];
            if (a >= 0 && b >= 0) {
                std::vector<Real> cost(h.rows());
                for (int level = 0; level < h.rows(); ++level)
                    cost[level] = checked_real(h(level, level) - h(0, 0), "reference bond cost");
                add(a, b, da, std::move(cost));
            } else {
                const int site = a >= 0 ? a : b;
                const int dim = p.model->atoms[sites[site].basis].twice_spin + 1;
                const int fixed = std::count(frozen.begin(), frozen.end(), a < 0 ? left : right);
                const int ref = a < 0 ? fixed : da * fixed;
                std::vector<Real> cost(dim);
                for (int level = 0; level < dim; ++level) {
                    const int local = ref + (a >= 0 ? level : da * level);
                    cost[level] =
                        checked_real(h(local, local) - h(ref, ref), "reference boundary cost");
                }
                add(site, -1, dim, std::move(cost));
            }
        }
    return terms;
}

template <class Layout>
ReferenceDiagonal::ReferenceDiagonal(const Prepared &p, const Layout &basis)
    : terms(reference_terms(p, basis.sites)) {
    Real smallest = std::numeric_limits<Real>::infinity();
    for (const auto &term : terms) {
        Real maximum = 0;
        for (Real value : term.cost) {
            if (!std::isfinite(value) || value < 0)
                return;
            if (value > 0)
                smallest = std::min(smallest, value);
            maximum = std::max(maximum, value);
        }
        upper_bound += maximum;
    }
    if (!std::isfinite(smallest) || !std::isfinite(upper_bound) ||
        !(smallest > 1e-14L * upper_bound))
        return;
    std::vector<std::vector<bool>> domain;
    for (int dim : basis.dims)
        domain.emplace_back(dim, true);
    for (const auto &term : terms)
        if (term.b < 0)
            for (int level = 0; level < basis.dims[term.a]; ++level)
                domain[term.a][level] = domain[term.a][level] && term.cost[level] == 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &term : terms) {
            if (term.b < 0)
                continue;
            for (int side = 0; side < 2; ++side) {
                const int a = side ? term.b : term.a, b = side ? term.a : term.b;
                for (int x = 0; x < basis.dims[a]; ++x) {
                    if (!domain[a][x])
                        continue;
                    bool supported = false;
                    for (int y = 0; y < basis.dims[b] && !supported; ++y) {
                        const int local = side ? y + term.da * x : x + term.da * y;
                        supported = domain[b][y] && term.cost[local] == 0;
                    }
                    if (!supported) {
                        domain[a][x] = false;
                        changed = true;
                    }
                }
            }
        }
    }
    for (const auto &levels : domain) {
        if (!levels[0] || std::count(levels.begin(), levels.end(), true) != 1)
            return;
    }
    lower_bound = smallest;
    certified = true;
}
template <class Layout, class Id>
std::vector<Real> ReferenceDiagonal::values(const Layout &basis,
                                            const std::vector<Id> &states) const {
    std::vector<Real> out(states.size());
    if (basis.binary) {
        std::vector<Real> local(basis.sites.size());
        std::vector<std::vector<std::pair<std::uint64_t, Real>>> links(basis.sites.size());
        for (const auto &term : terms) {
            if (term.b < 0)
                local[term.a] += term.cost[1];
            else {
                local[term.a] += term.cost[1];
                local[term.b] += term.cost[2];
                const Real interaction = term.cost[3] - (term.cost[1] + term.cost[2]);
                if (interaction != 0)
                    links[std::min(term.a, term.b)].emplace_back(
                        std::uint64_t{1} << std::max(term.a, term.b), interaction);
            }
        }
        for (std::size_t i = 0; i < states.size(); ++i) {
            std::uint64_t remaining = states[i];
            Real energy = 0;
            while (remaining) {
                const int site = std::countr_zero(remaining);
                remaining &= remaining - 1;
                energy += local[site];
                for (auto [neighbor, interaction] : links[site])
                    if (remaining & neighbor)
                        energy += interaction;
            }
            out[i] = energy;
        }
    } else
        for (const auto &term : terms)
            for (std::size_t i = 0; i < states.size(); ++i) {
                const int a = basis.digit(states[i], term.a);
                const int b = term.b < 0 ? 0 : basis.digit(states[i], term.b);
                out[i] += term.cost[a + term.da * b];
            }
    return out;
}

template <class Layout>
bool ReferenceDiagonal::certifies_sites(const Layout &basis, bool excitations,
                                         int full_twice_spin) const {
    // Fix only the set of occupied sites. Minimizing each local term separately
    // can underestimate its energy (the minimizers can disagree), never raise it.
    // Keep negative costs, including those from frustrating or boundary bonds.
    struct Bound {
        unsigned left, right;
        Real minimum[4];
    };
    if (basis.sites.size() >= std::numeric_limits<unsigned>::digits)
        return false;
    std::vector<Bound> bounds;
    Real scale = 0;
    for (const auto &term : terms) {
        Bound bound{1U << term.a, term.b < 0 ? 0U : 1U << term.b, {}};
        std::fill_n(bound.minimum, 4, std::numeric_limits<Real>::infinity());
        Real maximum = 0;
        for (int i = 0; i < int(term.cost.size()); ++i) {
            const Real cost = term.cost[i];
            if (!std::isfinite(cost))
                return false;
            maximum = std::max(maximum, std::abs(cost));
            const int occupied = (i % term.da != 0) + 2 * (i / term.da != 0);
            bound.minimum[occupied] = std::min(bound.minimum[occupied], cost);
        }
        if (full_twice_spin) {
            // For -w Sz_i Sz_j (w >= 0), the cost is w[S(n_i+n_j)-n_i n_j].
            // With one end occupied the minimum is at n=1 and the maximum
            // is 2S times this cost. With both occupied the true minimum
            // is zero at (2S,2S), possibly outside the indexed levels.
            // Single-site energies are linear, so checking n=1 and (for
            // S>=1) n=2 covers all isolated levels above the magnon.
            if (term.b >= 0)
                bound.minimum[3] = std::min(bound.minimum[3], Real(0));
            maximum = std::max(maximum, full_twice_spin * term.cost[1]);
        }
        scale += maximum;
        bounds.push_back(bound);
    }
    if (!std::isnormal(scale))
        return false;
    // Use a global absolute-sum scale, including for cancellations. Leave room
    // for rounding in both diagonal summations and for the solver's relative
    // 1e-14 vacuum and 1e-13 one-particle resonance tests.
    const Real margin =
        scale * (2e-13L + 64 * (terms.size() + 1) * std::numeric_limits<Real>::epsilon());
    if (!std::isnormal(margin))
        return false;

    // A single occupied site can itself be a higher excitation. Evaluate every
    // such level exactly, including the frozen neighbors of a boundary site.
    std::vector<decltype(basis.size)> singles;
    for (std::size_t i = 0; i < basis.dims.size(); ++i)
        for (int level = 1; level < basis.dims[i]; ++level)
            singles.push_back(basis.strides[i] * level);
    const auto local = values(basis, singles);
    Real highest = 0, higher_levels = std::numeric_limits<Real>::infinity();
    std::size_t k = 0;
    for (int dim : basis.dims)
        for (int level = 1; level < dim; ++level) {
            const Real energy = local[k++];
            if (!std::isfinite(energy) || energy <= margin)
                return false;
            if (excitations && level == 1)
                highest = std::max(highest, energy);
            else
                higher_levels = std::min(higher_levels, energy);
        }
    if (higher_levels - highest <= margin)
        return false;
    // An additive reference has no internal interactions. Every occupied
    // subset costs at least the smallest single-site gap checked above.
    if (!excitations && std::none_of(terms.begin(), terms.end(),
                                     [](const Term &term) { return term.b >= 0; }))
        return true;
    const unsigned end = 1U << basis.sites.size();
    for (unsigned mask = 3; mask < end; ++mask) {
        if (std::has_single_bit(mask))
            continue;
        Real lower = 0;
        for (const auto &bound : bounds) {
            const int occupied = ((mask & bound.left) != 0) + 2 * ((mask & bound.right) != 0);
            lower += bound.minimum[occupied];
        }
        if (!std::isfinite(lower) || lower - highest <= margin)
            return false;
    }
    return true;
}

template ReferenceDiagonal::ReferenceDiagonal(const Prepared &, const Basis &);
template ReferenceDiagonal::ReferenceDiagonal(const Prepared &, const product_layout &);
template bool ReferenceDiagonal::certifies_sites(const Basis &, bool, int) const;
template bool ReferenceDiagonal::certifies_sites(const product_layout &, bool, int) const;
template std::vector<Real> ReferenceDiagonal::values(const Basis &, const std::vector<int> &) const;
template std::vector<Real> ReferenceDiagonal::values(const product_layout &,
                                                     const std::vector<int> &) const;
template std::vector<Real> ReferenceDiagonal::values(const product_layout &,
                                                     const std::vector<product_id> &) const;

} // namespace glc
