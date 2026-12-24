#include "exact_dyadic.hpp"
#include "internal_symmetry.hpp"
#include "local_bridge.hpp"
#include <limits>
#include <string_view>

namespace glc::local_detail {
namespace {
using Permutation = std::vector<int>;
using Groups = std::map<std::string_view, std::vector<std::pair<Complex, const Matrix *>>>;

// Verify the spin inputs too, before summation into h0. Parallel internal
// bonds with ambiguous matching simply forgo this certificate.
bool preserves_reference(const LocalSystem &s, const Permutation &p) {
    if (!s.reference)
        return true;
    const auto &ref = *s.reference;
    for (int i = 0; i < int(p.size()); ++i) {
        const auto &a = s.spins[i], &b = s.spins[p[i]];
        if (a.g != b.g || a.field.value_or(ref.field) != b.field.value_or(ref.field) ||
            a.onsite.rows() != b.onsite.rows() || a.onsite.cols() != b.onsite.cols() ||
            a.onsite != b.onsite)
            return false;
    }
    if (ref.bonds.size() > p.size() * (p.size() - 1) / 2)
        return false;
    for (const auto &e : ref.bonds) {
        if (e.a < 0 || e.b < 0 || e.a >= int(p.size()) || e.b >= int(p.size()) || e.a == e.b)
            return false;
        int a = p[e.a], b = p[e.b], matches = 0;
        for (const auto &f : ref.bonds) {
            if (a == f.a && b == f.b) {
                if (f.exchange != e.exchange)
                    return false;
                ++matches;
            } else if (a == f.b && b == f.a) {
                if (f.exchange != e.exchange.transpose())
                    return false;
                ++matches;
            }
        }
        if (matches != 1)
            return false;
    }
    return true;
}

// The symmetry test itself is exact. Only the identification of the two
// characters uses the computed eigenspaces. Require them to be isolated
// well beyond the residual of the entire diagonalization.
bool isolated(const LocalSystem &s, const LocalFrame &f) {
    const auto &u = f.rotation;
    const int d = s.dimension();
    if (s.h0 != s.h0.adjoint() || f.retained.empty() ||
        !((u.adjoint() * u - Matrix::Identity(d, d)).norm() < Real(0.01)))
        return false;
    Real error = (s.h0 * u - u * f.energies.asDiagonal()).norm() +
                 8 * d * std::numeric_limits<Real>::epsilon() * s.h0.norm();
    Real gap = (f.energies[1] - f.energies[0]).real();
    for (int i : f.retained)
        for (int j = 1; j < d; ++j)
            if (!std::binary_search(f.retained.begin(), f.retained.end(), j))
                gap = std::min(gap, std::abs(f.energies[i] - f.energies[j]));
    return gap > 32 * error;
}

// A wrong sign on even one direction in a complete degenerate multiplet
// contributes four to the squared residual, in any choice of basis.
bool opposite(const LocalFrame &f, const Permutation &p) {
    auto defect = [&](int col, Real sign) {
        Real sum = 0;
        for (int i = 0; i < int(p.size()); ++i)
            sum += std::norm(f.rotation(p[i], col) - sign * f.rotation(i, col));
        return sum;
    };
    Real sign = defect(0, 1) < 1 ? 1 : -1;
    Real error = defect(0, sign);
    for (int i : f.retained)
        error += defect(i, -sign);
    return error < Real(0.25);
}

// Different factors can combine to a conserved sum. Group only against
// identical remote operators on this particular oriented support. Compare
// the original binary products exactly, including arbitrarily small terms.
bool invariant(const Groups &groups, const Permutation &p, std::size_t &work) {
    if (groups.empty())
        return false;
    for (const auto &[name, terms] : groups) {
        const std::size_t area = p.size() * p.size();
        if (terms.size() > work / area)
            return false;
        work -= terms.size() * area;
        for (int i = 0; i < int(p.size()); ++i)
            for (int j = 0; j < int(p.size()); ++j) {
                detail::ExactElement sum(0);
                for (const auto &[c, op] : terms) {
                    Complex a = (*op)(i, j), b = (*op)(p[i], p[j]);
                    if (a == b)
                        continue;
                    if (terms.size() == 1)
                        return false;
                    detail::ExactElement x(c), y(-c);
                    x.multiply(a);
                    y.multiply(b);
                    sum.add(x);
                    sum.add(y);
                }
                if (sum.re.mantissa != 0 || sum.im.mantissa != 0)
                    return false;
            }
    }
    return true;
}

// Each trial acts on a single block. They need not commute with one
// another. Include simultaneous disjoint swaps, even when none of the
// individual transpositions preserves the reference Hamiltonian.
template <class Test> void discover(const LocalSystem &s, Test test) {
    const int d = s.dimension(), n = int(s.spins.size());
    Permutation rows(d);
    if (!n) {
        for (int i = 0; i < d; ++i)
            rows[i] = d - 1 - i;
        test(rows);
        return;
    }
    Permutation stride(n), p(n, -1);
    int states = 1;
    for (int i = 0; i < n; ++i) {
        int t = s.spins[i].twice_spin;
        if (t < 1 || t >= d || states > d / (t + 1))
            return;
        stride[i] = states;
        states *= t + 1;
    }
    if (states != d)
        return;
    auto search = [&](auto &self, int i, bool moved) -> bool {
        while (i < n && p[i] >= 0)
            ++i;
        if (i == n) {
            if (!moved || !preserves_reference(s, p))
                return true;
            for (int r = 0; r < d; ++r) {
                rows[r] = 0;
                for (int k = 0; k < n; ++k)
                    rows[r] += (r / stride[k] % (s.spins[k].twice_spin + 1)) * stride[p[k]];
            }
            return test(rows);
        }
        for (int j = i; j < n; ++j)
            if (p[j] < 0 && s.spins[i].twice_spin == s.spins[j].twice_spin) {
                p[i] = j;
                p[j] = i;
                if (!self(self, i + 1, moved || j != i))
                    return false;
                p[i] = p[j] = -1;
            }
        return true;
    };
    search(search, 0, false);
}
} // namespace

EndpointMasks endpoint_masks(const CompiledModel &m, std::size_t budget) {
    // Never bypass a finite-support resonance check. Require global
    // interval separation even if individual clusters could pass via
    // symmetry, discrete sums, or a connected-component calculation.
    if (overlapping_intervals(m, 1))
        return {};
    // Bound optional discovery. Missing a witness only loses pruning.
    std::size_t work = 8'000'000;
    if (m.model.products.size() > budget / 1024 || m.terms.size() > budget / 1024 ||
        m.model.products.size() > work)
        return {};
    using End = std::pair<std::size_t, int>;
    EndpointMasks masks(m.terms.size());
    bool any = false;
    for (int a = 0; a < int(m.frames.size()); ++a) {
        const auto &s = m.model.sites[a];
        std::size_t d = s.dimension();
        if (d > 128 || s.spins.size() == 1 || s.spins.size() > 7 ||
            d * d > budget / (16 * sizeof(Complex)))
            continue;
        std::size_t cost = d * d * d + m.terms.size() + m.model.products.size();
        if (cost > work)
            break;
        work -= cost;
        const auto &frame = m.frames[a];
        if (!isolated(s, frame))
            continue;
        std::map<Site, End> contacts;
        for (std::size_t t = 0; t < m.terms.size(); ++t) {
            const auto &op = m.terms[t];
            if (op.sites.size() != 2 || !op.filters.empty())
                return {};
            for (int j : {0, 1}) {
                auto here = op.sites[j], there = op.sites[1 - j];
                if (here.basis == a) {
                    there.cell = there.cell - here.cell;
                    if (!contacts.emplace(there, End{t, j}).second)
                        return {};
                }
            }
        }
        std::map<End, Groups> groups;
        for (const auto &v : m.model.products) {
            if (v.coefficient == Complex{} || (a != v.a && a != v.b))
                continue;
            if (v.a == v.b && v.delta == Cell{})
                return {};
            if (a == v.a)
                groups[contacts.at({v.delta, v.b})][v.right].emplace_back(v.coefficient,
                                                                          &s.operators.at(v.left));
            if (a == v.b)
                groups[contacts.at({Cell{} - v.delta, v.a})][v.left].emplace_back(
                    v.coefficient, &s.operators.at(v.right));
        }
        std::uint64_t bit = 1;
        discover(s, [&](const Permutation &p) {
            if (work < d * d + groups.size())
                return false;
            work -= d * d + groups.size();
            if (permutation_character(s.h0, p) != 1 || !opposite(frame, p))
                return true;
            for (const auto &[end, sums] : groups)
                if (invariant(sums, p, work)) {
                    masks[end.first][end.second] |= bit;
                    any = true;
                }
            bit <<= 1;
            return bit != 0;
        });
    }
    if (!any)
        return {};
    return masks;
}
} // namespace glc::local_detail
