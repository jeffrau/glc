#include "local_occupation.hpp"
#include "exact_dyadic.hpp"
#include <algorithm>
#include <array>

namespace glc::local_detail {
namespace {
using detail::ExactElement;
bool zero(const ExactElement &z) {
    return z.re.mantissa == 0 && z.im.mantissa == 0;
}

// Treat the computed vacuum as a candidate, never infer a zero from a
// small overlap. H v must be exactly parallel to v in the physical basis.
// The eigenvalue ordering and unique ground level are checked by compile_local.
bool vacuum(const Matrix &h, const Vector &v) {
    Eigen::Index pivot;
    if (v.cwiseAbs().maxCoeff(&pivot) == 0 || h != h.adjoint())
        return false;
    for (int i = 0; i < h.rows(); ++i) {
        ExactElement residual(0);
        for (int j = 0; j < h.cols(); ++j) {
            if (v[j] == Complex{})
                continue;
            ExactElement x(v[j]), y(-v[j]);
            x.multiply(h(i, j));
            x.multiply(v[pivot]);
            y.multiply(h(pivot, j));
            y.multiply(v[i]);
            residual.add(x);
            residual.add(y);
        }
        if (!zero(residual))
            return false;
    }
    return true;
}

struct Product {
    const Matrix *left, *right;
    Complex c;
};

// A link may have at most one vacuum among its four bra and ket indices.
// Contract any two indices against the local vacua, leaving the other
// two in the original basis. This includes partial vacuum expectations,
// double creation/annihilation AND exchange of an occupied and an empty site.
// Contracting just one index also tests whether that end can ever flip.
bool vanishes(const std::vector<Product> &products, const Vector &a, const Vector &b,
              unsigned mask) {
    const std::array<int, 4> dims{int(a.size()), int(b.size()), int(a.size()), int(b.size())};
    int free = 1, summed = 1;
    for (int k = 0; k < 4; ++k)
        ((mask >> k) & 1 ? summed : free) *= dims[k];
    for (int i = 0; i < free; ++i) {
        ExactElement sum(0);
        for (int j = 0; j < summed; ++j) {
            int row = i, contraction = j;
            std::array<int, 4> index;
            for (int k = 0; k < 4; ++k) {
                int &code = (mask >> k) & 1 ? contraction : row;
                index[k] = code % dims[k];
                code /= dims[k];
            }
            const auto [r, s, t, u] = index;
            if (((mask & 1) && a[r] == Complex{}) || ((mask & 2) && b[s] == Complex{}) ||
                ((mask & 4) && a[t] == Complex{}) || ((mask & 8) && b[u] == Complex{}))
                continue;
            for (auto &p : products) {
                Complex x = (*p.left)(r, t), y = (*p.right)(s, u);
                if (x == Complex{} || y == Complex{})
                    continue;
                ExactElement z(p.c);
                z.multiply(x);
                z.multiply(y);
                if (mask & 1)
                    z.multiply(std::conj(a[r]));
                if (mask & 2)
                    z.multiply(std::conj(b[s]));
                if (mask & 4)
                    z.multiply(a[t]);
                if (mask & 8)
                    z.multiply(b[u]);
                sum.add(z);
            }
        }
        if (!zero(sum))
            return false;
    }
    return true;
}
} // namespace

std::string OccupationRules::certify(const CompiledModel &m, std::size_t budget) {
    // This proof has its own bounded work. Never form a two-site dense matrix.
    constexpr auto large = "occupation proof exceeds its work or storage budget";
    std::size_t work = 8'000'000;
    changes.clear();
    if (m.model.products.size() > budget / 256)
        return large;
    std::map<std::array<Site, 2>, std::vector<Product>> grouped;
    for (auto &p : m.model.products) {
        Site a{{}, p.a}, b{p.delta, p.b};
        if (a == b)
            continue;
        Product term{&m.model.sites[p.a].operators.at(p.left),
                     &m.model.sites[p.b].operators.at(p.right), p.coefficient};
        if (b < a) {
            std::swap(a, b);
            std::swap(term.left, term.right);
            b.cell = b.cell - a.cell;
            a.cell = {};
        }
        grouped[{a, b}].push_back(term);
    }
    if (grouped.empty())
        return "no perturbing links";
    for (int i = 0; i < int(m.frames.size()); ++i) {
        const auto &s = m.model.sites[i];
        auto cost = std::size_t(s.dimension()) * s.dimension();
        if (cost > work)
            return large;
        work -= cost;
        if (!vacuum(s.h0, m.frames[i].rotation.col(0)))
            return "cannot certify the local vacuum exactly";
    }
    for (const auto &op : m.terms) {
        // A one-site term can flip at most its own site. Every vertex
        // of a connected multi-site weight must also touch a link.
        if (op.sites.size() == 1) {
            changes.push_back(1);
            continue;
        }
        const int d = op.left_dimension(), e = op.factors.front().right.rows();
        const auto count = std::size_t(d) * e;
        const auto &products = grouped.at({op.sites[0], op.sites[1]});
        if (count > 1024 || count > budget / 512 || products.size() > work / (12 * count * count))
            return large;
        work -= 12 * count * count * products.size();
        unsigned change = 0;
        // Also certify the actual arithmetic frame. Never use a symmetry
        // leakage tolerance to establish an exact support property.
        auto raw = op;
        raw.filters.clear();
        for (int i = 0; i < int(count); ++i)
            for (auto [j, z] : raw.column(i)) {
                const int left = (i % d == 0) + (j % d == 0);
                const int right = (i / d == 0) + (j / d == 0);
                if (left + right > 1)
                    return "link has a vacuum spectator or changes two occupations";
                change |= left | (right << 1);
            }
        const Vector a = m.frames[op.sites[0].basis].rotation.col(0);
        const Vector b = m.frames[op.sites[1].basis].rotation.col(0);
        for (unsigned mask : {3, 5, 6, 9, 10, 12})
            if (!vanishes(products, a, b, mask))
                return "physical link fails the exact vacuum contractions";
        for (unsigned side : {1, 2})
            if (!(change & side) &&
                (!vanishes(products, a, b, side) || !vanishes(products, a, b, side << 2)))
                change |= side;
        changes.push_back(change);
    }
    return {};
}

// Starting at an incoming occupied site, a link can activate the other
// end only along a certified direction. Even allowing every possible
// activation, the union from k seeds must cover a connected weight.
bool OccupationRules::reachable(const CompiledModel &m, const Cluster &c,
                                const std::vector<Site> &sites, int particles) const {
    const auto n = sites.size();
    if (n <= std::size_t(particles) || n > 31)
        return true;
    std::array<unsigned, 32> reach{};
    for (unsigned i = 0; i < n; ++i)
        reach[i] = 1u << i;
    unsigned onsite = 0;
    for (auto instance : c) {
        const auto &link = m.terms[instance.term].sites;
        auto position = [&](Site s) {
            s.cell = s.cell + instance.origin;
            auto it = std::lower_bound(sites.begin(), sites.end(), s);
            if (it == sites.end() || *it != s)
                throw std::logic_error("missing occupation endpoint");
            return int(it - sites.begin());
        };
        auto a = position(link[0]);
        if (link.size() == 1) {
            onsite |= 1u << a;
            continue;
        }
        auto b = position(link[1]);
        if (changes[instance.term] & 1)
            reach[b] |= 1u << a;
        if (changes[instance.term] & 2)
            reach[a] |= 1u << b;
    }
    // Allow any onsite insertion to seed its own site at no cost.
    for (unsigned i = 0; i < n; ++i)
        reach[i] |= onsite;
    for (unsigned k = 0; k < n; ++k)
        for (unsigned i = 0; i < n; ++i)
            if (reach[i] & (1u << k))
                reach[i] |= reach[k];
    const auto all = (1u << n) - 1;
    for (unsigned i = 0; i < n; ++i) {
        if (reach[i] == all)
            return true;
        if (particles == 2)
            for (unsigned j = 0; j < i; ++j)
                if ((reach[i] | reach[j]) == all)
                    return true;
    }
    return false;
}
} // namespace glc::local_detail
