#include "representations.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace glc::local_detail {
namespace {
using Kind = InternalAction::Kind;
using Mode = InternalSymmetry::Mode;

Labels identity(int d) {
    Labels a(d);
    std::iota(a.begin(), a.end(), 0);
    return a;
}

void check_permutation(const Labels &p, int d) {
    auto copy = p;
    std::sort(copy.begin(), copy.end());
    if (copy != identity(d))
        throw std::invalid_argument("expected a source-to-target permutation");
}

Labels lift(const LocalSystem &s, const Labels &map) {
    int n = int(s.spins.size()), d = s.dimension();
    if (!n)
        throw std::invalid_argument("constituent_map requires physical spins");
    check_permutation(map, n);
    Labels stride;
    int dim = 1;
    for (int i = 0; i < n; ++i) {
        int t = s.spins[i].twice_spin;
        if (t != s.spins[map[i]].twice_spin || t < 1 || t > 100 || dim > d / (t + 1))
            throw std::invalid_argument("incompatible constituent dimensions");
        stride.push_back(dim);
        dim *= t + 1;
    }
    if (dim != d)
        throw std::invalid_argument("invalid constituent product dimension");
    Labels perm(d);
    for (int x = 0; x < d; ++x)
        for (int i = 0; i < n; ++i)
            perm[x] += (x / stride[i] % (s.spins[i].twice_spin + 1)) * stride[map[i]];
    return perm;
}

int extend_order(int order, const Labels &p) {
    std::vector<bool> seen(p.size());
    for (int i = 0; i < int(p.size()); ++i)
        if (!seen[i]) {
            int length = 0;
            for (int j = i; !seen[j]; j = p[j]) {
                seen[j] = true;
                ++length;
            }
            auto next = std::lcm<int64_t>(order, length);
            if (next > std::numeric_limits<int>::max())
                throw std::invalid_argument("permutation order exceeds integer range");
            order = int(next);
        }
    return order;
}

VerifiedAction normalize(const OperatorModel &m, const InternalGenerator &g) {
    if (g.local.size() != m.sites.size() || g.name.empty())
        throw std::invalid_argument("each named generator needs one action per compiled block");
    bool perm = false, diag = false;
    for (const auto &a : g.local) {
        if (a.kind == Kind::unitary || a.unitary.size())
            throw std::invalid_argument("matrix generators require the intertwiner method");
        perm |= a.kind == Kind::constituents || a.kind == Kind::permutation;
        diag |= a.kind == Kind::charges;
    }
    if (perm == diag || g.modulus < 0 || g.modulus == 1 || (perm && g.modulus))
        throw std::invalid_argument(
            "use permutations or integer charges with an optional modulus >= 2");
    VerifiedAction out{g.name, perm ? 1 : g.modulus, perm, true, {}};
    for (size_t i = 0; i < m.sites.size(); ++i) {
        const auto &s = m.sites[i];
        auto &a = g.local[i];
        if (a.kind == Kind::permutation)
            out.physical = false;
        int d = s.dimension();
        Labels values = a.values;
        if (a.kind == Kind::identity) {
            if (!values.empty())
                throw std::invalid_argument("identity action takes no values");
            values = perm ? identity(d) : Labels(d, 0);
        }
        if (perm) {
            if (a.kind == Kind::constituents)
                values = lift(s, values);
            check_permutation(values, d);
            out.modulus = extend_order(out.modulus, values);
        } else {
            if (int(values.size()) != d)
                throw std::invalid_argument("expected one integer charge per physical basis state");
            if (out.modulus)
                for (int &x : values) {
                    x %= out.modulus;
                    if (x < 0)
                        x += out.modulus;
                }
        }
        out.local.push_back(std::move(values));
    }
    out.input = g.local;
    return out;
}

bool commute(const VerifiedAction &a, const VerifiedAction &b) {
    if (!a.permutes)
        return !b.permutes || commute(b, a);
    for (size_t s = 0; s < a.local.size(); ++s) {
        auto &p = a.local[s], &q = b.local[s];
        for (int i = 0; i < int(p.size()); ++i)
            if (q[p[i]] != (b.permutes ? p[q[i]] : q[i]))
                return false;
    }
    return true;
}

// Check the original matrices before any rotation of degenerate eigenvectors.
// Equal entries here mean equal stored numbers, even for very weak terms.
bool invariant(const Matrix &h, const VerifiedAction &g, int site) {
    auto &a = g.local[site];
    for (int j = 0; j < h.cols(); ++j)
        for (int i = 0; i < h.rows(); ++i)
            if (g.permutes ? h(i, j) != h(a[i], a[j]) : (a[i] != a[j] && h(i, j) != Complex{}))
                return false;
    return true;
}

// Generate only automorphisms of the labelled reference and weak graphs.
// These comparisons also protect against terms lost to rounding when
// assembling the full matrix. They are sufficient, not necessary.
Tensor link(const std::vector<Bond> &bonds, int a, int b) {
    for (const auto &bond : bonds) {
        if (bond.a == a && bond.b == b)
            return bond.exchange;
        if (bond.a == b && bond.b == a)
            return bond.exchange.transpose();
    }
    return Tensor::Zero();
}

bool compatible(const LocalSystem &s, const Labels &p, int a) {
    const auto &x = s.spins[a], &y = s.spins[p[a]];
    if (x.twice_spin != y.twice_spin)
        return false;
    if (!s.reference)
        return true;
    const auto &r = *s.reference;
    // Absent onsite terms are empty. Eigen 3.4 requires equal shapes
    // even for an exact comparison of two dynamic matrices.
    if (x.onsite.rows() != y.onsite.rows() || x.onsite.cols() != y.onsite.cols() ||
        x.onsite != y.onsite || x.spin_field(r.field, r.mu_b) != y.spin_field(r.field, r.mu_b))
        return false;
    for (int b = 0; b < a; ++b)
        if (link(r.bonds, a, b) != link(r.bonds, p[a], p[b]) ||
            link(r.weak_bonds, a, b) != link(r.weak_bonds, p[a], p[b]))
            return false;
    return true;
}

bool factor_match(const FactoredOperator &term, const Labels &x, const Labels &y) {
    std::vector<bool> used(term.factors.size());
    for (const auto &f : term.factors) {
        Matrix l = f.left.dense()(x, x), r = f.right.dense()(y, y);
        size_t i = 0;
        for (; i < used.size(); ++i) {
            const auto &other = term.factors[i];
            if (!used[i] && f.c == other.c && l == other.left.dense() && r == other.right.dense()) {
                used[i] = true;
                break;
            }
        }
        if (i == used.size())
            return false;
    }
    return true;
}

bool invariant(const FactoredOperator &term, const VerifiedAction &g) {
    auto &x = g.local[term.sites[0].basis], &y = g.local[term.sites[1].basis];
    const int64_t d = int64_t(x.size()) * y.size();
    if (d > std::numeric_limits<int>::max())
        throw std::length_error("internal symmetry support exceeds integer range");
    if (g.permutes) {
        if (factor_match(term, x, y))
            return true;
        // Test V - U* V U as ONE sum. FactoredOperator::column accumulates
        // cancelling products exactly, before rounding. Each factor alone
        // may transform into a different factor on the very same support.
        FactoredOperator difference = term;
        for (const auto &f : term.factors)
            difference.factors.push_back({-f.c, f.left.dense()(x, x), f.right.dense()(y, y)});
        for (int j = 0; j < d; ++j)
            if (!difference.column(j).empty())
                return false;
    } else {
        FactoredOperator::Filter filter{g.modulus, x, y};
        for (int j = 0; j < d; ++j)
            for (auto [i, z] : term.column(j))
                if (!filter.allows(i, j))
                    return false;
    }
    return true;
}

std::string verify(const CompiledModel &c, const Supports &terms,
                   const std::vector<Matrix> &original, const VerifiedAction &g) {
    for (int i = 0; i < int(c.model.sites.size()); ++i) {
        const auto &s = c.model.sites[i];
        const auto &raw = g.input[i];
        if (raw.kind == Kind::constituents)
            for (int a = 0; a < int(s.spins.size()); ++a)
                if (!compatible(s, raw.values, a))
                    return "constituent Hamiltonian on block " + std::to_string(i);
        if (!invariant(s.h0, g, i))
            return "H0 block " + std::to_string(i);
        if (!invariant(original[i], g, i) || !invariant(s.v, g, i))
            return "weak onsite block " + std::to_string(i);
    }
    // Same-block products are currently accumulated into v in floating point.
    // Require the unrounded factors to be invariant as well. Never rely on a
    // rounded cancellation in v as the sole evidence for this case.
    for (const auto &p : c.model.products)
        if (p.a == p.b && p.delta == Cell{} && p.coefficient != Complex{}) {
            const auto &ops = c.model.sites[p.a].operators;
            if (!invariant(ops.at(p.left), g, p.a) || !invariant(ops.at(p.right), g, p.a))
                return "unverified onsite product on block " + std::to_string(p.a);
        }
    for (const auto &[sites, op] : terms)
        if (!invariant(op, g)) {
            const auto &r = sites.back().cell;
            return "interaction " + std::to_string(sites.front().basis) + " -> " +
                   std::to_string(sites.back().basis) + " at [" + std::to_string(r[0]) + "," +
                   std::to_string(r[1]) + "," + std::to_string(r[2]) + "]";
        }
    return {};
}

// Bound discovery only. Explicit generators never depend on this search.
// Try high-order operations before reflections, since only a commuting
// subgroup can be used in a single character basis.
std::vector<Labels> candidates(const LocalSystem &s, bool &limited) {
    const int n = int(s.spins.size());
    std::vector<Labels> out;
    Labels p(n);
    std::vector<bool> used(n);
    int remaining = 4096;
    auto visit = [&](auto &&self, int a) -> void {
        if (remaining <= 0 || out.size() >= 128) {
            limited = true;
            return;
        }
        --remaining;
        if (a == n) {
            out.push_back(p);
            return;
        }
        for (int b = 0; b < n; ++b)
            if (!used[b]) {
                p[a] = b;
                if (!compatible(s, p, a))
                    continue;
                used[b] = true;
                self(self, a + 1);
                used[b] = false;
            }
    };
    visit(visit, 0);
    std::stable_sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return extend_order(1, a) > extend_order(1, b);
    });
    return out;
}

bool power_of(const VerifiedAction &a, const VerifiedAction &b) {
    if (!a.permutes || !b.permutes || b.modulus > 256 || b.modulus % a.modulus)
        return false;
    auto p = b.local;
    for (int n = 1; n < b.modulus; ++n) {
        if (p == a.local)
            return true;
        for (size_t s = 0; s < p.size(); ++s)
            for (int &x : p[s])
                x = b.local[s][x];
    }
    return false;
}

void discover(CompiledModel &c, const Supports &terms, const std::vector<Matrix> &original,
              std::vector<VerifiedAction> &actions) {
    const auto &sites = c.model.sites;
    bool limited = false;
    // Conservative bound on streamed two-block work. No tensor product
    // unitary or dense two-block matrix is materialized during verification.
    long double work = 0;
    for (auto &s : sites)
        work += s.h0.size();
    for (auto &[ends, op] : terms) {
        long double d = static_cast<long double>(sites[ends.front().basis].dimension()) *
                        sites[ends.back().basis].dimension();
        work += d * d * op.factors.size();
    }
    int trials = int(std::min(512.L, 268435456.L / std::max(1.L, work)));
    if (!trials || sites.size() > 128) {
        ++c.rejected_internal["search budget"];
        return;
    }
    auto consider = [&](const InternalGenerator &candidate) {
        if (trials <= 0 || actions.size() >= 12) {
            limited = true;
            return false;
        }
        auto v = normalize(c.model, candidate);
        if (v.modulus == 1)
            return false;
        for (const auto &a : actions) {
            if (power_of(v, a))
                return false;
            if (!commute(v, a)) {
                ++c.rejected_internal["noncommuting"];
                return false;
            }
        }
        --trials;
        auto why = verify(c, terms, original, v);
        if (!why.empty()) {
            ++c.rejected_internal[why];
            return false;
        }
        actions.push_back(std::move(v));
        return true;
    };
    InternalGenerator number{"level_number", 0, {}};
    for (const auto &s : sites) {
        Labels q(s.dimension());
        if (s.spins.empty())
            q = identity(s.dimension());
        else {
            int stride = 1;
            for (auto &a : s.spins) {
                int d = a.twice_spin + 1;
                if (d <= 1 || stride > s.dimension() / d)
                    return;
                for (int i = 0; i < s.dimension(); ++i)
                    q[i] += i / stride % d;
                stride *= d;
            }
            if (stride != s.dimension())
                return;
        }
        number.local.push_back({Kind::charges, std::move(q)});
    }
    if (!consider(number)) {
        number.modulus = 2;
        number.name = "parity";
        consider(number);
    }

    std::vector<std::vector<Labels>> choices;
    size_t count = 1, longest = 0;
    for (const auto &s : sites) {
        choices.push_back(candidates(s, limited));
        const auto n = choices.back().size();
        if (!n)
            throw std::logic_error("missing identity permutation");
        longest = std::max(longest, n);
        count = std::min<size_t>(513, count * n);
    }
    // Try equal-rank choices together first, even for a large unit cell.
    // Then allow independent actions in different local block orders.
    std::set<Labels> seen;
    auto attempt = [&](Labels which) {
        if (!seen.insert(which).second)
            return;
        InternalGenerator g{"permutation_" + std::to_string(actions.size()), 0, {}};
        bool nontrivial = false;
        for (size_t i = 0; i < sites.size(); ++i) {
            const auto &p = choices[i][which[i]];
            if (p == identity(int(p.size())))
                g.local.emplace_back();
            else {
                nontrivial = true;
                g.local.push_back({Kind::constituents, p});
            }
        }
        if (nontrivial)
            consider(g);
    };
    Labels index(sites.size());
    for (size_t n = 0; n < longest; ++n) {
        for (size_t i = 0; i < sites.size(); ++i)
            index[i] = std::min(n, choices[i].size() - 1);
        attempt(index);
    }
    for (size_t n = 0; n < std::min<size_t>(512, count); ++n) {
        size_t k = n;
        for (size_t i = 0; i < sites.size(); ++i) {
            index[i] = int(k % choices[i].size());
            k /= choices[i].size();
        }
        attempt(index);
    }
    if (limited || count > 512)
        ++c.rejected_internal["search budget"];
}
} // namespace

Labels physical_permutation(const LocalSystem &s, const InternalAction &a) {
    if (a.kind == Kind::identity)
        return identity(s.dimension());
    if (a.kind == Kind::permutation) {
        check_permutation(a.values, s.dimension());
        return a.values;
    }
    if (a.kind != Kind::constituents)
        throw std::invalid_argument("intertwiner requires U or a permutation");
    auto p = lift(s, a.values);
    for (int i = 0; i < int(s.spins.size()); ++i)
        if (!compatible(s, a.values, i))
            throw std::invalid_argument("constituent Hamiltonian is not invariant");
    return p;
}

bool needs_internal(const CompiledModel &c, const InternalSymmetry &settings, bool rules,
                    int sectors) {
    if (settings.mode == Mode::su2 || settings.mode == Mode::intertwiner ||
        settings.mode == Mode::characters) {
        if (c.thermal || !rules || (settings.mode == Mode::su2) != settings.generators.empty())
            throw std::invalid_argument(
                "invalid generators or disabled selection_rules for local_product representations");
        return true;
    }
    if (settings.mode != Mode::supplied && !settings.generators.empty())
        throw std::invalid_argument("internal_symmetry generators require supplied mode");
    if (settings.mode == Mode::supplied) {
        if (settings.generators.empty() || !rules || c.thermal)
            throw std::invalid_argument(
                "internal_symmetry requires generators, local_product and selection_rules");
        return true;
    }
    if (settings.mode == Mode::off || !rules || !sectors || c.thermal)
        return false;
    return overlapping_intervals(c, sectors);
}

bool overlapping_intervals(const CompiledModel &c, int sectors) {
    // If the interval proof works for the whole unit cell it also works
    // for every subset and every translated copy, at arbitrary order.
    Real low = std::numeric_limits<Real>::infinity(), other = low, high = 0;
    for (const auto &f : c.frames)
        for (int j = 1; j < f.energies.rows(); ++j) {
            Real gap = (f.energies[j] - f.energies[0]).real();
            if (std::binary_search(f.retained.begin(), f.retained.end(), j)) {
                low = std::min(low, gap);
                high = std::max(high, gap);
            } else
                other = std::min(other, gap);
        }
    return sectors * high >= (1 - 1e-11L) * std::min(other, (sectors + 1) * low);
}

void resolve_internal(CompiledModel &c, const InternalSymmetry &settings, const Supports &terms,
                      const std::vector<Matrix> &original, std::size_t budget) {
    if (settings.mode == Mode::intertwiner || settings.mode == Mode::su2 ||
        settings.mode == Mode::characters) {
        verify_representations(c, settings, terms, original, budget);
        return;
    }
    std::vector<VerifiedAction> actions;
    if (settings.mode == Mode::automatic)
        discover(c, terms, original, actions);
    std::set<std::string> names;
    for (const auto &g : settings.generators) {
        if (!names.insert(g.name).second)
            throw std::invalid_argument("duplicate internal_symmetry generator " + g.name);
        auto v = normalize(c.model, g);
        auto why = verify(c, terms, original, v);
        if (!why.empty())
            throw std::invalid_argument("internal_symmetry " + g.name + " failed on " + why);
        for (const auto &other : actions)
            if (!commute(v, other))
                throw std::invalid_argument("internal_symmetry requires commuting generators");
        actions.push_back(std::move(v));
    }
    if (!actions.empty()) {
        for (const auto &g : actions)
            c.internal_sectors.push_back(
                {g.name, g.modulus, std::vector<Labels>(c.frames.size()), g.input});
        for (int site = 0; site < int(c.frames.size()); ++site)
            resolve_frame(c.model.sites[site], c.frames[site], site, actions, c.internal_sectors);
    }

    // Prepare total spin once, in the final working frame. Individual
    // supports still try intervals, energy sums and charges first.
    if (settings.mode == Mode::automatic)
        verify_representations(c, settings, terms, original, budget);
}

void restrict_hamiltonian(const CompiledModel &m, FactoredOperator &op) {
    for (const auto &s : m.internal_sectors) {
        auto &left = s.charges[op.sites.front().basis];
        auto right = op.sites.size() == 1 ? Labels{} : s.charges[op.sites.back().basis];
        op.filters.push_back({s.modulus, left, std::move(right)});
    }
    // A diagnostic on already proven zeros. Never used to infer symmetry.
    Real scale = 0;
    for (const auto &f : op.factors)
        scale += std::abs(f.c) * f.left.dense().norm() * (f.right.size() ? f.right.dense().norm() : 1);
    op.leakage_bound = scale * 4096 * std::numeric_limits<Real>::epsilon() *
                       (op.left_dimension() + op.factors.front().right.rows());
    if (!std::isfinite(op.leakage_bound))
        throw std::overflow_error("internal symmetry leakage bound overflow");
}
} // namespace glc::local_detail
