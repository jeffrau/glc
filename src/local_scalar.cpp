#include "local_scalar.hpp"
#include "exact_dyadic.hpp"
#include <cmath>
#include <string_view>
#include <tuple>

namespace glc::local_detail {
namespace {
// Combine only factors with the very same remote operator on the same
// translated support. Each such sum must commute separately. This admits
// (A+B) x C even when A and B alone change the local charge.
using Sum = std::vector<std::pair<Complex, LocalMatrix>>;
bool commutes(const Matrix &d, const Sum &terms, std::size_t &work) {
    const int n = d.rows();
    bool diagonal = true;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            if (d(i, j) != Complex{})
                diagonal = false;
    const std::size_t visits = std::size_t(n) * n * (diagonal ? 1 : n);
    if (terms.size() > work / visits)
        return false;
    work -= visits * terms.size();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (diagonal && d(i, i) == d(j, j))
                continue;
            // Sum products of the original binary operands. A commutator
            // formed by subtracting two rounded matrix products can miss
            // arbitrarily weak symmetry breaking.
            detail::ExactElement sum(0);
            auto add = [&](Complex c, Complex a, Complex b) {
                if (a == Complex{} || b == Complex{})
                    return;
                detail::ExactElement x(c);
                x.multiply(a);
                x.multiply(b);
                sum.add(x);
            };
            for (const auto &[c, op] : terms) {
                if (diagonal) {
                    add(c, d(i, i), op(i, j));
                    add(-c, op(i, j), d(j, j));
                } else {
                    for (int k = 0; k < n; ++k) {
                        add(c, d(i, k), op(k, j));
                        add(-c, op(i, k), d(k, j));
                    }
                }
            }
            if (sum.re.mantissa != 0 || sum.im.mantissa != 0)
                return false;
        }
    return true;
}

// For a compiled spin exchange also check the constituent inputs before
// additions into h0 can round away a difference. An isotropic pair commutes
// with the total pair spin, including for unequal spin lengths.
bool spin_reference(const LocalSystem &s) {
    if (!s.reference)
        return true;
    const auto &ref = *s.reference;
    if (ref.weak_bonds.size() != 1)
        return false;
    const auto &weak = ref.weak_bonds.front();
    int a = weak.a, b = weak.b;
    auto isotropic = [](const Tensor &j) { return j == j(0, 0) * Tensor::Identity(); };
    if (a < 0 || b < 0 || a >= int(s.spins.size()) || b >= int(s.spins.size()) || a == b ||
        !isotropic(weak.exchange))
        return false;
    const auto &x = s.spins[a], &y = s.spins[b];
    if (x.onsite.size() || y.onsite.size() || x.g != y.g ||
        x.field.value_or(ref.field) != y.field.value_or(ref.field))
        return false;
    auto from = [&](int i, int j) -> Tensor {
        for (const auto &edge : ref.bonds) {
            if (edge.a == i && edge.b == j)
                return edge.exchange;
            if (edge.a == j && edge.b == i)
                return edge.exchange.transpose();
        }
        return Tensor::Zero();
    };
    for (int k = 0; k < int(s.spins.size()); ++k)
        if (k != a && k != b && from(a, k) != from(b, k))
            return false;
    return isotropic(from(a, b));
}

bool conserved(const OperatorModel &model, int a, std::size_t &work, std::size_t budget) {
    const auto &s = model.sites[a];
    const auto &d = s.v;
    if (!d.size() || d != d.adjoint() || s.h0 != s.h0.adjoint() || !spin_reference(s) ||
        !commutes(d, {{1, s.h0}}, work))
        return false;
    // Orient every incident link away from the block under test. A bond
    // returning to a translated copy of a is checked at BOTH endpoints.
    if (model.products.size() > work)
        return false;
    work -= model.products.size();
    // Bound grouping storage, including copies of unpacked local matrices.
    // The remote names refer to the immutable input products.
    std::size_t remaining = budget / (sizeof(Complex) * d.size() + 512);
    std::map<std::tuple<int, Cell, std::string_view>, Sum> groups;
    for (const auto &p : model.products) {
        if (p.coefficient == Complex{} || (p.a != a && p.b != a))
            continue;
        if (p.a == p.b && p.delta == Cell{})
            return false; // products rounded into v have no separate certificate
        const std::size_t ends = (p.a == a) + (p.b == a);
        if (ends > remaining)
            return false;
        remaining -= ends;
        if (p.a == a)
            groups[{p.b, p.delta, p.right}].emplace_back(p.coefficient, s.named(p.left));
        if (p.b == a)
            groups[{p.a, Cell{} - p.delta, p.left}].emplace_back(p.coefficient,
                                                                 s.named(p.right));
    }
    for (const auto &[key, terms] : groups)
        if (!commutes(d, terms, work))
            return false;
    return true;
}
} // namespace

OnsiteReduction remove_conserved_onsite(CompiledModel &m, SymmetryInfo &symmetry, bool excitations,
                                        std::size_t budget) {
    OnsiteReduction out;
    // Only bound discovery. An inconclusive check leaves the original solve.
    std::size_t work = 4'000'000;
    for (const auto &term : m.terms) {
        if (term.sites.size() != 1)
            continue;
        const int a = term.sites.front().basis;
        const auto &d = m.model.sites[a].v;
        const auto &f = m.frames[a];
        const std::size_t bytes = 6 * sizeof(Complex) * d.size();
        if (d.rows() > 128 || bytes > budget || !conserved(m.model, a, work, budget - bytes))
            continue;
        // H0 has a unique vacuum. Commutation proves it is an eigenvector
        // of d without deciding anything from a small floating residual.
        const auto u = f.rotation.col(0);
        const Real value = u.dot(d * u).real() / u.squaredNorm();
        if (!std::isfinite(value))
            continue;
        if (excitations && !f.retained.empty()) {
            // A complete retained eigenspace is invariant, but d need not
            // be scalar in a degenerate multiplet. Restore the whole matrix
            // in the existing flavor basis, relative to the vacuum.
            Matrix relative = d;
            relative.diagonal().array() -= value;
            Matrix v = f.rotation(Eigen::placeholders::all, f.retained);
            Matrix projected = v.adjoint() * (relative * v);
            if (!projected.allFinite())
                continue;
            out.gaps.emplace(a, std::move(projected));
        }
        out.vacuum.emplace(a, value);
        budget -= bytes;
    }
    if (out.vacuum.empty())
        return out;

    // Symmetries have already been validated on the full physical model.
    // Preserve complete support orbits and renumber any probe markers too.
    const int count = int(m.terms.size());
    auto removed = [&](int i) {
        return i < count && m.terms[i].sites.size() == 1 &&
               out.vacuum.contains(m.terms[i].sites.front().basis);
    };
    for (const auto &op : symmetry.operations) {
        const int size = int(op.term_map.size());
        if (size < count || op.term_shift.size() != op.term_map.size())
            return {};
        for (int i = 0; i < size; ++i) {
            const int target = op.term_map[i];
            if (target < 0 || target >= size || removed(i) != removed(target))
                return {};
        }
    }
    for (auto &op : symmetry.operations) {
        std::vector<int> index(op.term_map.size(), -1);
        int next = 0;
        for (int i = 0; i < int(index.size()); ++i)
            if (!removed(i))
                index[i] = next++;
        for (int i = 0; i < int(index.size()); ++i)
            if (index[i] >= 0) {
                op.term_map[index[i]] = index.at(op.term_map[i]);
                op.term_shift[index[i]] = op.term_shift[i];
            }
        op.term_map.resize(next);
        op.term_shift.resize(next);
    }
    std::vector<FactoredOperator> kept;
    for (int i = 0; i < count; ++i)
        if (!removed(i))
            kept.push_back(m.terms[i]);
    out.original = std::move(m.terms);
    m.terms = std::move(kept);
    return out;
}
} // namespace glc::local_detail
