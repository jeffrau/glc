#pragma once
#include "glc/symmetry.hpp"
#include "site_order.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

namespace glc::detail {
// A physical reversal at i costs D_i h_i with D_i=2S_i. An edge costs
// -2 Jzz S_i S_j if exactly one endpoint reverses. Count both incidences
// of a translated self-link, even though their basis labels coincide.
class IsingCorners {
    using Edge = std::tuple<int, int, Cell>;
    std::map<Edge, Real> correction_;
    Real scale_ = 0, residual_ = 0, symmetry_error_ = 0;
    std::size_t degree_ = 0;
    bool valid_ = true;

    Real interaction(const Site &a, const Site &b) const {
        auto it = correction_.find({a.basis, b.basis, b.cell - a.cell});
        return it == correction_.end() ? Real(0) : it->second;
    }

    // An orbit can be admitted with a tensor tolerance. Include the worst
    // change in the corner polynomial before sharing one proof with its images.
    void check_images(const Model &m, const SymmetryInfo &symmetry) {
        for (const auto &op : symmetry.operations) {
            Real vertex = 0, pair = 0;
            for (std::size_t i = 0; i < flip.size(); ++i) {
                int j = op.basis_map.at(i);
                if (twice[i] != twice[j])
                    valid_ = false;
                vertex = std::max(vertex, std::abs(flip[i] - flip[j]));
            }
            // Check both directions, including a mapped zero/missing link.
            for (const auto &b : m.bonds) {
                Site x{{}, b.a}, y{b.displacement, b.b};
                const Real value = interaction(x, y);
                auto compare = [&](Site u, Site v) {
                    pair = std::max(pair, std::abs(value - interaction(u, v)));
                };
                compare(transform_site(op, x), transform_site(op, y));
                compare(inverse_transform_site(op, x, {}), inverse_transform_site(op, y, {}));
            }
            symmetry_error_ = std::max(symmetry_error_, vertex + degree_ * pair);
        }
    }

  public:
    // Also part of the exact graph colors. Equal index dimensions need not
    // mean equal physical multiplets or equal costs outside the index.
    std::vector<int> twice;
    std::vector<Real> flip, pair;

    static bool needed(const Prepared &p) {
        if (!p.bounded_frames.empty()) {
            auto opposing = [](Real field) { return !(field >= 0); };
            auto frustrating = [](Real exchange) { return !(exchange <= 0); };
            return std::any_of(p.longitudinal_fields.begin(), p.longitudinal_fields.end(),
                               opposing) ||
                   std::any_of(p.longitudinal_exchange.begin(), p.longitudinal_exchange.end(),
                               frustrating);
        }
        const auto &atoms = p.model->atoms;
        if (std::any_of(atoms.begin(), atoms.end(), [](const Atom &a) { return a.onsite.size(); }))
            return false;
        auto negative = [](const Matrix &h) { return h(0, 0).real() > 0; };
        return std::any_of(p.onsite.begin(), p.onsite.end(), negative) ||
               std::any_of(p.bond_h.begin(), p.bond_h.end(), negative);
    }

    explicit IsingCorners(const Prepared &p, const SymmetryInfo &symmetry) {
        const auto &m = *p.model;
        const bool bounded = !p.bounded_frames.empty();
        std::vector<Real> scale, residual;
        std::vector<std::size_t> degree(m.atoms.size());
        for (std::size_t i = 0; i < m.atoms.size(); ++i) {
            const int d = bounded ? p.physical_twice_spin.at(i) : m.atoms[i].twice_spin;
            const auto &h = p.onsite[i];
            const Real w = bounded ? d * p.longitudinal_fields.at(i) : (h(d, d) - h(0, 0)).real();
            twice.push_back(d);
            flip.push_back(w);
            if (!std::isfinite(w))
                throw std::invalid_argument("nonfinite Ising field reversal");
            scale.push_back(std::abs(w));
            // A large auxiliary counterterm can almost cancel the field.
            // Bound the rounding of the two separate products in H0 even
            // at unindexed levels. |aux| <= |field| + |field + aux|.
            Real roundoff = 0;
            if (bounded) {
                const Vec3 hspin = m.atoms[i].spin_field(m.field, m.mu_b);
                roundoff = 16 * std::numeric_limits<Real>::epsilon() * d * hspin.cwiseAbs().sum();
            }
            residual.push_back(roundoff);
            for (int n = 0; n < h.rows(); ++n) {
                const Real err = std::abs((h(n, n) - h(0, 0)).real() - w * (Real(n) / d));
                valid_ &= std::isfinite(err);
                residual[i] = std::max(residual[i], err);
            }
        }
        for (std::size_t k = 0; k < m.bonds.size(); ++k) {
            const auto &b = m.bonds[k];
            const int i = b.a, j = b.b, stride = p.onsite[i].rows();
            const auto &h = p.bond_h[k];
            const Real w = bounded ? -Real(twice[i]) * twice[j] / 2 * p.longitudinal_exchange.at(k)
                                   : (h(twice[i], twice[i]) - h(0, 0)).real();
            if (!std::isfinite(2 * w))
                throw std::invalid_argument("nonfinite Ising bond reversal");
            // Bound any discrepancy between the assembled diagonal (including
            // cleanup in the full solver) and the exact multi-affine form.
            Real error = 0;
            for (int n = 0; n < h.rows(); ++n) {
                const Real x = Real(n % stride) / twice[i], y = Real(n / stride) / twice[j];
                const Real err = std::abs((h(n, n) - h(0, 0)).real() - w * (x + y - 2 * x * y));
                valid_ &= std::isfinite(err);
                error = std::max(error, err);
            }
            for (int a : {i, j}) {
                flip[a] += w;
                scale[a] += std::abs(w);
                residual[a] += error;
                ++degree[a];
            }
            // Undo the two one-end costs when both ends are inside and flip.
            pair.push_back(-2 * w);
            correction_[{i, j, b.displacement}] = -2 * w;
            correction_[{j, i, Cell{} - b.displacement}] = -2 * w;
        }
        for (std::size_t i = 0; i < flip.size(); ++i) {
            if (!std::isfinite(flip[i]))
                throw std::invalid_argument("nonfinite Ising reversal cost");
            valid_ &= std::isfinite(scale[i]) && std::isfinite(residual[i]);
            degree_ = std::max(degree_, degree[i]);
            scale_ = std::max(scale_, scale[i]);
            residual_ = std::max(residual_, residual[i]);
        }
        if (valid_)
            check_images(m, symmetry);
    }

    bool certifies(const std::vector<Site> &sites) const {
        const auto n = sites.size();
        if (!valid_ || !n || n > max_induced_sites)
            return false;
        // Cover the absolute physical scale even if the sum cancels. The
        // traversal has at most n additions of vertices and one correction
        // per internal edge on any path. No rounding drift over 2^n masks.
        const Real scale = n * scale_;
        const Real margin =
            scale * (2e-13L + 64 * (n * (degree_ + 1) + 1) * std::numeric_limits<Real>::epsilon()) +
            n * (residual_ + symmetry_error_);
        if (!std::isnormal(scale) || !std::isnormal(margin))
            return false;

        // The box excluding zero is the union of boxes with one n_i >= 1.
        // Each minimum occurs at a corner. A corner with n_i=1 and a second
        // site reversed interpolates between two nonempty full reversals.
        // Thus only isolated one-step flips and nonempty full corners matter.
        std::array<Real, max_induced_sites> linear;
        std::array<std::array<Real, max_induced_sites>, max_induced_sites> links;
        for (std::size_t i = 0; i < n; ++i) {
            int a = sites[i].basis;
            linear[i] = flip[a];
            if (!(linear[i] / twice[a] > margin))
                return false;
            for (std::size_t j = 0; j < i; ++j)
                links[i][j] = interaction(sites[j], sites[i]);
        }
        auto visit = [&](auto &&self, std::size_t start, unsigned mask, Real cost) -> bool {
            for (std::size_t i = start; i < n; ++i) {
                Real value = cost + linear[i];
                for (unsigned k = mask; k; k &= k - 1)
                    value += links[i][std::countr_zero(k)];
                if (!std::isfinite(value) || value <= margin ||
                    !self(self, i + 1, mask | (1u << i), value))
                    return false;
            }
            return true;
        };
        return visit(visit, 0, 0, 0);
    }
};
} // namespace glc::detail
