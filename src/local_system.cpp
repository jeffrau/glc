#include "exact_dyadic.hpp"
#include "internal_symmetry.hpp"
#include "local_symmetry.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>

namespace glc {
struct LocalMatrix::Storage {
    mutable Matrix m;
    Sparse s;
    mutable std::once_flag ready;
    explicit Storage(Matrix a) : m(std::move(a)) {}
    explicit Storage(Sparse a) : s(std::move(a)) {}
};
LocalMatrix::LocalMatrix(Matrix m) {
    if (!m.size() && !m.rows() && !m.cols())
        return;
    if (m.size() >= 256 && (m.array() != Complex{}).count() <= m.size() / 4) {
        // sparseView with a relative threshold can discard tiny real transitions.
        Sparse s(m.rows(), m.cols());
        for (int j = 0; j < m.cols(); ++j) {
            s.startVec(j);
            for (int i = 0; i < m.rows(); ++i)
                if (m(i, j) != Complex{})
                    s.insertBack(i, j) = m(i, j);
        }
        s.finalize();
        data_ = std::make_shared<Storage>(std::move(s));
    } else
        data_ = std::make_shared<Storage>(std::move(m));
}
LocalMatrix::LocalMatrix(Sparse s) {
    s.prune([](int, int, Complex z) { return z != Complex{}; });
    s.makeCompressed();
    data_ = std::make_shared<Storage>(std::move(s));
}
const Sparse *LocalMatrix::sparse() const {
    return data_ && data_->s.cols() ? &data_->s : nullptr;
}
int LocalMatrix::rows() const {
    return sparse() ? data_->s.rows() : dense().rows();
}
int LocalMatrix::cols() const {
    return sparse() ? data_->s.cols() : dense().cols();
}
Eigen::Index LocalMatrix::nonzeros() const {
    return sparse() ? data_->s.nonZeros() : (dense().array() != Complex{}).count();
}
bool LocalMatrix::allFinite() const {
    return sparse() ? data_->s.coeffs().allFinite() : dense().allFinite();
}
bool LocalMatrix::real() const {
    return sparse() ? (data_->s.coeffs().imag() == 0).all() : (dense().imag().array() == 0).all();
}
Complex LocalMatrix::operator()(int i, int j) const {
    return sparse() ? data_->s.coeff(i, j) : dense()(i, j);
}
const Matrix &LocalMatrix::dense() const {
    static const Matrix empty;
    if (!data_)
        return empty;
    if (sparse())
        std::call_once(data_->ready, [&] { data_->m = data_->s; });
    return data_->m;
}
LocalMatrix LocalMatrix::transpose(bool conjugate) const {
    if (auto *s = sparse())
        return LocalMatrix(conjugate ? Sparse(s->adjoint()) : Sparse(s->transpose()));
    return LocalMatrix(conjugate ? Matrix(dense().adjoint()) : Matrix(dense().transpose()));
}
LocalMatrix LocalSystem::named(const std::string &key) const {
    if (auto it = packed.find(key); it != packed.end())
        return it->second;
    return operators.at(key);
}
namespace {
void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::invalid_argument(why);
}
void hermitian(const Matrix &m, int d, const char *what) {
    require(m.rows() == d && m.cols() == d && m.allFinite() &&
                (m - m.adjoint()).norm() <= 1e-13L * m.norm(),
            std::string(what) + " must be a finite Hermitian matrix of local dimension");
}
} // namespace
// Never mix distinct connected components of the exact H0 support.
// An unconstrained eigensolver can mix degenerate states of different
// charges, turning forbidden matrix elements into tiny nonzero edges.
void local_detail::diagonalize(const Matrix &h, LocalFrame &frame) {
    const int d = int(h.rows());
    Matrix u = Matrix::Zero(d, d);
    std::vector<bool> visited(d);
    std::vector<std::pair<Real, int>> levels;
    for (int seed = 0; seed < d; ++seed) {
        if (visited[seed])
            continue;
        std::vector<int> component{seed};
        visited[seed] = true;
        for (std::size_t k = 0; k < component.size(); ++k) {
            const int i = component[k];
            for (int j = 0; j < d; ++j)
                if (!visited[j] && (h(i, j) != Complex{} || h(j, i) != Complex{})) {
                    visited[j] = true;
                    component.push_back(j);
                }
        }
        std::sort(component.begin(), component.end());
        if (component.size() == 1) {
            u(seed, levels.size()) = 1;
            levels.emplace_back(h(seed, seed).real(), int(levels.size()));
            continue;
        }
        Eigen::SelfAdjointEigenSolver<Matrix> es(h(component, component));
        require(es.info() == Eigen::Success, "local reference eigensolver failed");
        for (int i = 0; i < int(component.size()); ++i) {
            auto col = int(levels.size());
            for (int j = 0; j < int(component.size()); ++j)
                u(component[j], col) = es.eigenvectors()(j, i);
            levels.emplace_back(es.eigenvalues()[i], col);
        }
    }
    std::sort(levels.begin(), levels.end());
    frame.energies.resize(d);
    frame.rotation.resize(d, d);
    for (int i = 0; i < d; ++i) {
        frame.energies[i] = levels[i].first;
        frame.rotation.col(i) = u.col(levels[i].second);
    }
}
namespace {
// The local rule applies to equal spins with exactly J S1.S2, J>0.
// Check the input matrices as well as the constituent metadata: a caller
// may have changed either after building the block. No magnitude cutoff.
void identify_coupled_spins(const LocalSystem &s, LocalFrame &f) {
    if (s.spins.size() != 2)
        return;
    int t = s.spins[0].twice_spin;
    if (t <= 0 || t != s.spins[1].twice_spin ||
        (std::int64_t(t) + 1) * (std::int64_t(t) + 1) != s.dimension())
        return;
    Real spin = t / Real(2);
    Real j = s.h0(0, 0).real() / (spin * spin);
    if (!(j > 0) || !std::isfinite(j))
        return;
    Block standard;
    standard.spins.resize(2);
    for (auto &atom : standard.spins)
        atom.twice_spin = t;
    standard.internal_bonds.push_back({0, 1, {}, j * Tensor::Identity()});
    auto ref = standard.compile(Vec3::Zero(), 1, s.dimension());
    if (s.h0 != ref.h0)
        return;
    for (const auto &[name, q] : ref.operators)
        if (!s.operators.contains(name) || s.operators.at(name) != q)
            return;
    local_detail::diagonalize(s.h0, f);
    // The irreps occur once, in strictly increasing energy order.
    for (int l = 0; l <= t; ++l)
        for (int m = -l; m <= l; ++m) {
            f.energies[f.total_spin.size()] = j * (l * (l + Real(1)) / 2 - spin * (spin + 1));
            // diagonalize() leaves each column inside one fixed-M
            // component. Read M from its support, never from sort order.
            Eigen::Index row;
            f.rotation.col(f.total_spin.size()).cwiseAbs().maxCoeff(&row);
            int z = t - int(row / (t + 1)) - int(row % (t + 1));
            require(std::abs(z) <= l, "inconsistent coupled spin projection");
            f.magnetic_number.push_back(z);
            f.total_spin.push_back(l);
        }
}
// Clebsch-Gordan magnitudes of a single vector on two equal spins.
// Within an L irrep the constituent is half the total spin. Between
// L-1 and L the common reduced factor follows from S1^2 = S(S+1).
// The computed eigenvectors fix the phases, including the sign of Sy.
Real vector_magnitude(int t, int l, int m, int p, int q, int axis) {
    if (l < p) {
        std::swap(l, p);
        std::swap(m, q);
    }
    if (l - p > 1 || std::abs(m - q) != (axis == 2 ? 0 : 1))
        return 0;
    if (l == p) {
        if (axis == 2)
            return std::abs(m) / Real(2);
        return std::sqrt(l * (l + Real(1)) - Real(m) * q) / 4;
    }
    Real factor = ((t + Real(1)) * (t + Real(1)) - Real(l) * l) / (4 * (Real(4) * l * l - 1));
    if (axis == 2)
        return std::sqrt(factor * (Real(l) * l - Real(q) * q));
    Real k = l + (m - q) * q;
    return std::sqrt(factor * k * (k + 1)) / 2;
}
int dimension(const FactoredOperator &op) {
    int a = op.left_dimension(),
        b = op.sites.size() == 1 ? 1 : int(op.factors.front().right.rows());
    require(b > 0 && a <= std::numeric_limits<int>::max() / b, "local support dimension overflow");
    return a * b;
}
bool matches(const LocalMatrix &a, const LocalMatrix &b) {
    // The exact test handles typical adjoints without ever expanding the factors.
    if (a.sparse() && b.sparse() && a.rows() == b.cols() && a.cols() == b.rows() &&
        a.nonzeros() == b.nonzeros()) {
        bool equal = true;
        for (int j = 0; j < a.cols() && equal; ++j)
            a.column(j, [&](int i, Complex v) { equal &= v == std::conj(b(j, i)); });
        if (equal)
            return true;
    }
    const Matrix &x = a.dense(), &y = b.dense();
    return x.rows() == y.rows() && x.cols() == y.cols() &&
           (x - y.adjoint()).norm() <= 1e-15L * std::max(x.norm(), y.norm());
}
} // namespace
std::string LocalSystem::spin_name(int i, int a) {
    require(i >= 0 && a >= 0 && a < 3, "invalid spin component");
    return "S" + std::to_string(i) + "." + std::string(1, "xyz"[a]);
}
namespace {
void add_exchanges(Matrix &target, const Basis &basis, const std::vector<Atom> &spins,
                   const std::vector<Bond> &bonds) {
    for (const auto &b : bonds) {
        require(b.displacement == Cell{}, "internal block bonds cannot cross cells");
        add_embedded(target, basis, {basis.sites.at(b.a), basis.sites.at(b.b)},
                     exchange_matrix(spin_matrices(spins[b.a].twice_spin),
                                     spin_matrices(spins[b.b].twice_spin), b.exchange));
    }
}
Matrix reference_matrix(const Model &physical, const Basis &basis, const std::vector<Bond> &bonds) {
    Matrix h = Matrix::Zero(basis.size, basis.size);
    for (int i = 0; i < int(physical.atoms.size()); ++i)
        add_embedded(h, basis, {basis.sites[i]}, onsite_hamiltonian(physical, i));
    add_exchanges(h, basis, physical.atoms, bonds);
    return h;
}
} // namespace
bool local_detail::reference_matches(const LocalSystem &s) {
    Model m;
    m.atoms = s.spins;
    m.field = s.reference->field;
    m.mu_b = s.reference->mu_b;
    m.bonds = s.reference->bonds;
    m.validate();
    std::vector<Site> sites;
    for (int i = 0; i < int(m.atoms.size()); ++i)
        sites.push_back({{}, i});
    Basis basis(m, sites, s.dimension());
    return reference_matrix(m, basis, m.bonds) == s.h0;
}
LocalSystem Block::compile(const Vec3 &field, Real mu_b, std::size_t cap, bool compact) const {
    Model physical;
    physical.atoms = spins;
    physical.field = field;
    physical.mu_b = mu_b;
    physical.bonds = internal_bonds;
    physical.validate();
    physical.bonds = weak_bonds;
    physical.validate();
    std::vector<Site> sites;
    for (int i = 0; i < int(spins.size()); ++i)
        sites.push_back({{}, i});
    Basis basis(physical, sites, cap);
    LocalSystem result;
    result.physical_spins = int(spins.size());
    result.spins = spins;
    result.reference = BlockReference{field, mu_b, internal_bonds, weak_bonds};
    result.h0 = reference_matrix(physical, basis, internal_bonds);
    result.v = Matrix::Zero(basis.size, basis.size);
    for (int i = 0; i < int(spins.size()); ++i) {
        auto spin = spin_matrices(spins[i].twice_spin);
        for (int k = 0; k < 3; ++k) {
            auto key = LocalSystem::spin_name(i, k);
            if (compact && basis.size >= 16) {
                Sparse s(basis.size, basis.size);
                s.reserve(2 * basis.size);
                for (int col = 0; col < basis.size; ++col) {
                    s.startVec(col);
                    const int a = basis.digit(col, i);
                    for (int b = 0; b < spin[k].rows(); ++b)
                        if (spin[k](b, a) != Complex{})
                            s.insertBack(col + (b - a) * basis.strides[i], col) = spin[k](b, a);
                }
                s.finalize();
                result.packed.emplace(key, LocalMatrix(std::move(s)));
            } else
                result.operators[key] = embed(basis, {sites[i]}, spin[k]);
            result.offsets[key] = spins[i].position;
        }
    }
    add_exchanges(result.v, basis, spins, weak_bonds);
    return result;
}
void OperatorModel::exchange(int a, int l, int b, int r, Cell delta, const Tensor &j,
                             std::string id) {
    require(a >= 0 && a < int(sites.size()) && b >= 0 && b < int(sites.size()) && l >= 0 &&
                l < int(sites[a].spins.size()) && r >= 0 && r < int(sites[b].spins.size()),
            "invalid constituent for exchange");
    require(j.allFinite(), "invalid exchange tensor");
    require(a != b || delta != Cell{}, "use internal_bonds or weak_bonds within a block");
    for (int k = 0; k < 3; ++k)
        require((k < dimension || delta[k] == 0) &&
                    std::abs(int64_t(delta[k])) <= std::numeric_limits<int>::max() / 128,
                "invalid block translation");
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            if (j(i, k) != 0)
                products.push_back({a, b, delta, LocalSystem::spin_name(l, i),
                                    LocalSystem::spin_name(r, k), j(i, k), id});
}
OperatorModel OperatorModel::from_spins(const Model &m) {
    m.validate();
    OperatorModel op;
    op.dimension = m.dimension;
    op.lattice = m.lattice;
    for (auto a : m.atoms) {
        auto p = a.position;
        a.position.setZero();
        Block block;
        block.spins = {a};
        op.sites.push_back(block.compile(m.field, m.mu_b));
        op.sites.back().position = p;
    }
    for (std::size_t i = 0; i < m.bonds.size(); ++i) {
        const auto &b = m.bonds[i];
        op.exchange(b.a, 0, b.b, 0, b.displacement, b.exchange, std::to_string(i));
    }
    return op;
}
int FactoredOperator::left_dimension() const {
    require(!factors.empty() && factors.front().left.rows() > 0, "empty operator");
    return int(factors.front().left.rows());
}
namespace {
using detail::ExactElement;
struct ColumnEntry {
    const Factor *first = nullptr;
    std::optional<ExactElement> sum;
};
} // namespace
bool FactoredOperator::Filter::allows(int row, int col) const {
    const int d = int(left.size());
    int64_t change = int64_t(left[row % d]) - left[col % d];
    if (!right.empty())
        change += int64_t(right[row / d]) - right[col / d];
    return modulus ? change % modulus == 0 : change == 0;
}
std::vector<std::pair<int, Complex>> FactoredOperator::column(int input) const {
    const int d = left_dimension();
    require(input >= 0 && input < dimension(*this), "operator column out of range");
    const bool pair = sites.size() == 2;
    const int a = input % d, b = input / d;
    auto product = [&](const Factor &term, int row) {
        ExactElement value(term.c);
        value.multiply(term.left(row % d, a));
        if (pair)
            value.multiply(term.right(row / d, b));
        return value;
    };
    std::map<int, ColumnEntry> sums;
    auto add = [&](int row, const Factor &term) {
        auto &entry = sums[row];
        if (!entry.first) {
            entry.first = &term;
            return;
        }
        if (!entry.sum)
            entry.sum = product(*entry.first, row);
        entry.sum->add(product(term, row));
    };
    for (const auto &term : factors) {
        if (term.c == Complex{})
            continue;
        term.left.column(a, [&](int i, Complex) {
            if (!pair)
                add(i, term);
            else
                term.right.column(b, [&](int j, Complex) { add(i + d * j, term); });
        });
    }
    auto single = [&](const Factor &term, int row) {
        // One scalar multiply per component needs no accumulator. A product
        // with two mixed complex factors can cancel inside a single term.
        Complex x = term.c, y = term.left(row % d, a);
        if (pair) {
            if (x != Complex(1))
                return product(term, row).rounded();
            x = term.right(row / d, b);
        }
        if (x == Complex(1))
            return y;
        if (y == Complex(1))
            return x;
        const bool mixed_x = x.real() != 0 && x.imag() != 0;
        const bool mixed_y = y.real() != 0 && y.imag() != 0;
        if (!mixed_x || !mixed_y) {
            const Complex z = x * y;
            // One mixed factor requires *both* components to survive.
            const bool intact =
                mixed_x || mixed_y ? z.real() != 0 && z.imag() != 0 : z != Complex{};
            if (intact && std::isfinite(z.real()) && std::isfinite(z.imag()))
                return z;
        }
        return product(term, row).rounded();
    };
    std::vector<std::pair<int, Complex>> out;
    out.reserve(sums.size());
    for (const auto &[i, entry] : sums) {
        Complex v = entry.sum ? entry.sum->rounded() : single(*entry.first, i);
        if (v == Complex{})
            continue;
        if (std::any_of(filters.begin(), filters.end(),
                        [&](const auto &f) { return !f.allows(i, input); })) {
            if (!(std::abs(v) <= leakage_bound))
                throw std::runtime_error("internal symmetry leakage in rotated Hamiltonian column");
            continue;
        }
        out.emplace_back(i, v);
    }
    return out;
}
Matrix FactoredOperator::dense(std::size_t max_bytes) const {
    validate();
    int d = dimension(*this);
    if (std::size_t(d) > max_bytes / sizeof(Complex) / d)
        throw std::length_error("dense local operator exceeds byte limit");
    Matrix result = Matrix::Zero(d, d);
    for (int i = 0; i < d; ++i)
        for (auto [j, v] : column(i))
            result(j, i) = v;
    return result;
}
void FactoredOperator::validate() const {
    require(sites.size() == 1 || (sites.size() == 2 && sites.front() != sites.back()),
            "invalid operator support");
    int d = left_dimension(), b = sites.size() == 1 ? 0 : int(factors.front().right.rows());
    (void)dimension(*this);
    for (const auto &filter : filters)
        require(filter.modulus >= 0 && int(filter.left.size()) == d &&
                    int(filter.right.size()) == b && std::isfinite(leakage_bound) &&
                    leakage_bound >= 0,
                "invalid internal symmetry filter");
    std::vector<bool> used(factors.size());
    for (std::size_t i = 0; i < factors.size(); ++i) {
        const auto &t = factors[i];
        require(t.left.rows() == d && t.left.cols() == d && t.right.rows() == b &&
                    t.right.cols() == b && t.left.allFinite() && t.right.allFinite() &&
                    std::isfinite(t.c.real()) && std::isfinite(t.c.imag()),
                "invalid operator factor");
        if (used[i])
            continue;
        // Demand an explicit adjoint partner, allowing a Hermitian term to pair with itself.
        for (std::size_t j = i; j < factors.size(); ++j) {
            const auto &other = factors[j];
            if (!used[j] && other.c == std::conj(t.c) && matches(t.left, other.left) &&
                matches(t.right, other.right)) {
                used[j] = used[i] = true;
                break;
            }
        }
        require(used[i], "interaction has no matching Hermitian adjoint factor");
    }
}
Model CompiledModel::geometry() const {
    Model out;
    out.dimension = model.dimension;
    out.lattice = model.lattice;
    for (const auto &site : model.sites)
        out.atoms.emplace_back().position = site.position;
    return out;
}
LocalMatrix CompiledModel::rotate_factor(int site, const LocalMatrix &q) const {
    if (!thermal)
        return rotate(site, q.dense());
    int d = frames.at(site).rotation.rows();
    require(q.rows() == d && q.cols() == d && q.allFinite(), "invalid physical operator");
    return q;
}
Matrix CompiledModel::rotate(int site, const Matrix &q) const {
    const auto &u = frames.at(site).rotation;
    require(q.rows() == u.rows() && q.cols() == u.rows() && q.allFinite(),
            "invalid local operator dimensions or nonfinite entry");
    if (thermal)
        return q;
    const auto &l = frames[site].total_spin;
    if (!l.empty()) {
        const auto &ops = model.sites.at(site).operators;
        for (int a = 0; a < 2; ++a)
            for (int k = 0; k < 3; ++k) {
                const auto &spin = ops.at(LocalSystem::spin_name(a, k));
                if (q != spin && q != -spin)
                    continue;
                // A vector only connects |L'-L| <= 1, excluding 0 -> 0.
                // Swapping equal spins multiplies |LM> by (-1)^(2S-L).
                // Derive both endpoints from one rotated matrix so this
                // identity remains exact when several links are summed.
                Matrix result = u.adjoint() * ops.at(LocalSystem::spin_name(0, k)) * u;
                bool negate = q != spin;
                const auto &m = frames[site].magnetic_number;
                int t = model.sites[site].spins.front().twice_spin;
                for (int i = 0; i < result.rows(); ++i)
                    for (int j = 0; j < result.cols(); ++j) {
                        Real x = vector_magnitude(t, l[i], m[i], l[j], m[j], k);
                        Complex raw = result(i, j);
                        Complex entry = k == 1 ? Complex(0, std::copysign(x, raw.imag()))
                                               : Complex(std::copysign(x, raw.real()), 0);
                        require(std::abs(raw - entry) < 1e-13L * (1 + x),
                                "inconsistent spin vector frame");
                        result(i, j) = negate != (a == 1 && l[i] != l[j]) ? -entry : entry;
                    }
                return result;
            }
    }
    return local_detail::rotate_local(model.sites.at(site), frames[site], q);
}
enum class ReferenceMode { ground, infinite_temperature, thermal_product };
static CompiledModel compile_reference(OperatorModel input, const ExcitationSpace &selection, ReferenceMode mode,
                            bool selection_rules, const InternalSymmetry &internal, int sectors,
                            std::size_t verification_bytes) {
    CompiledModel c;
    const bool thermal = mode == ReferenceMode::infinite_temperature;
    c.thermal = thermal;
    c.model = std::move(input);
    auto &m = c.model;
    require(m.dimension >= 1 && m.dimension <= 3 && !m.sites.empty() && m.lattice.allFinite(),
            "invalid local model geometry");
    require(selection.levels.empty() || selection.levels.size() == m.sites.size(),
            "excitation_levels needs one list per block");
    c.physical_spins = 0;
    for (int a = 0; a < int(m.sites.size()); ++a) {
        auto &s = m.sites[a];
        int d = s.dimension();
        require(d >= 2 && s.position.allFinite(),
                "local block needs at least two states and a finite position");
        hermitian(s.h0, d, "h0");
        if (s.v.size())
            hermitian(s.v, d, "weak onsite term");
        for (const auto &[key, o] : s.operators)
            require(!key.empty() && o.rows() == d && o.cols() == d && o.allFinite(),
                    "invalid named operator " + key);
        for (const auto &[key, o] : s.packed)
            require(thermal && !key.empty() && !s.operators.contains(key) && o.rows() == d &&
                        o.cols() == d && o.allFinite(),
                    "invalid compact physical operator " + key);
        for (const auto &[key, p] : s.offsets)
            require((s.operators.contains(key) || s.packed.contains(key)) && p.allFinite(),
                    "invalid operator offset");
        if (!s.physical_spins)
            c.physical_spins.reset();
        else {
            require(*s.physical_spins > 0 &&
                        (s.spins.empty() || *s.physical_spins == int(s.spins.size())),
                    "invalid physical_spins");
            if (c.physical_spins) {
                require(*s.physical_spins <= std::numeric_limits<int>::max() - *c.physical_spins,
                        "physical spin count overflow");
                *c.physical_spins += *s.physical_spins;
            }
        }
        auto &frame = c.frames.emplace_back();
        if (thermal) {
            frame.energies = Vector::Zero(d);
            frame.rotation = Matrix::Identity(d, d);
        } else {
            if (selection_rules && s.spins.size() == 2)
                identify_coupled_spins(s, frame);
            if (frame.total_spin.empty()) {
                if (selection_rules && mode == ReferenceMode::ground)
                    local_detail::adapt_local_frame(s, frame);
                else
                    local_detail::diagonalize(s.h0, frame);
            }
            // A Gibbs reference sums every level, even a degenerate lowest multiplet.
            if (mode == ReferenceMode::thermal_product)
                continue;
            auto same = [&](int i, int j) {
                return std::abs(frame.energies[i] - frame.energies[j]) <=
                       1e-13L * (frame.energies[d - 1] - frame.energies[0]).real();
            };
            require(!same(0, 1), "degenerate local vacuum on block " + std::to_string(a));
            if (selection.levels.empty()) {
                for (int i = 1; i < d && same(1, i); ++i)
                    frame.retained.push_back(i);
            } else {
                frame.retained = selection.levels[a];
                auto &levels = frame.retained;
                std::sort(levels.begin(), levels.end());
                require(levels.empty() ||
                            (levels.front() > 0 && levels.back() < d &&
                             std::adjacent_find(levels.begin(), levels.end()) == levels.end()),
                        "invalid retained local levels");
                for (int i : levels)
                    for (int j = 1; j < d; ++j)
                        require(!same(i, j) || std::binary_search(levels.begin(), levels.end(), j),
                                "incomplete degenerate multiplet on block " + std::to_string(a));
            }
        }
    }
    const bool resolve = local_detail::needs_internal(c, internal, selection_rules, sectors);
    std::map<std::vector<Site>, FactoredOperator> grouped;
    std::vector<Matrix> original_v;
    if (resolve)
        for (const auto &s : m.sites)
            original_v.push_back(s.v);
    std::map<std::pair<int, std::string>, LocalMatrix> named;
    auto lookup = [&](int a, const std::string &key) -> const LocalMatrix & {
        auto [it, fresh] = named.try_emplace({a, key});
        if (fresh) {
            const auto &site = m.sites[a];
            require(site.operators.contains(key) || site.packed.contains(key),
                    "unknown named operator " + key);
            auto op = site.named(key);
            it->second = resolve ? op : c.rotate_factor(a, op);
        }
        return it->second;
    };
    for (const auto &p : m.products) {
        require(std::isfinite(p.coefficient.real()) && std::isfinite(p.coefficient.imag()),
                "invalid local product coefficient");
        require(p.a >= 0 && p.a < int(m.sites.size()) && p.b >= 0 && p.b < int(m.sites.size()),
                "invalid product endpoint");
        for (int k = 0; k < 3; ++k)
            require((k < m.dimension || !p.delta[k]) &&
                        std::abs(int64_t(p.delta[k])) <= std::numeric_limits<int>::max() / 128,
                    "invalid product translation");
        if (p.a == p.b && p.delta == Cell{}) {
            // Onsite products must be multiplied before any change of basis.
            auto l = m.sites[p.a].named(p.left), r = m.sites[p.a].named(p.right);
            auto &v = m.sites[p.a].v;
            if (!v.size())
                v = Matrix::Zero(l.rows(), l.rows());
            v.noalias() += p.coefficient * l.dense() * r.dense();
            continue;
        }
        Site a{{}, p.a}, b{p.delta, p.b};
        auto left = lookup(p.a, p.left), right = lookup(p.b, p.right);
        if (b < a) {
            std::swap(a, b);
            std::swap(left, right);
            b.cell = b.cell - a.cell;
            a.cell = {};
        }
        auto &op = grouped[{a, b}];
        op.sites = {a, b};
        op.factors.push_back({p.coefficient, std::move(left), std::move(right)});
        op.links.push_back(p.id);
    }
    if (resolve) {
        local_detail::resolve_internal(c, internal, grouped, original_v, verification_bytes);
        for (auto &[sites, op] : grouped)
            for (auto &f : op.factors) {
                f.left = c.rotate(sites[0].basis, f.left);
                f.right = c.rotate(sites[1].basis, f.right);
            }
    }
    for (int a = 0; a < int(m.sites.size()); ++a) {
        const auto &s = m.sites[a];
        Matrix v = s.v;
        if (!v.size())
            v = Matrix::Zero(s.dimension(), s.dimension());
        if (thermal)
            v += s.h0;
        hermitian(v, s.dimension(), "combined onsite term");
        if (!v.isZero(0))
            c.terms.push_back({{{{}, a}}, {{1, thermal ? std::move(v) : c.rotate(a, v), {}}}, {}});
    }
    for (auto &[key, op] : grouped) {
        op.validate();
        c.terms.push_back(std::move(op));
    }
    if (!c.internal_sectors.empty())
        for (auto &term : c.terms)
            local_detail::restrict_hamiltonian(c, term);
    return c;
}

CompiledModel compile_local(OperatorModel input, const ExcitationSpace &selection, bool thermal,
                            bool selection_rules, const InternalSymmetry &internal, int sectors,
                            std::size_t verification_bytes) {
    return compile_reference(std::move(input), selection,
                             thermal ? ReferenceMode::infinite_temperature : ReferenceMode::ground,
                             selection_rules, internal, sectors, verification_bytes);
}
#ifndef GLC_QUAD
CompiledModel compile_thermal_product(OperatorModel input, std::size_t budget) {
    return compile_reference(std::move(input), {}, ReferenceMode::thermal_product, true, {}, 0, budget);
}
#endif
} // namespace glc
