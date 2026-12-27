#pragma once
#include "strong_coupling.hpp"
#include <algorithm>

namespace glc::strong {
// m imaginary-time intervals on a circle, with one distinguished event.
// In the Laplace variable p, D_m = product_i 1/(p+E_i). The cyclic
// trace weight is (-1)^m beta D_m(beta). No time discretization.
// Multiplicities of the distinguished event are handled by the caller.
class Intervals {
    struct Term {
        Real e, c;
        int k;
    }; // c exp(-e beta) beta^k / k!
    std::vector<Term> terms;
    std::vector<Real> nodes;
    bool stable = true;

    // The same convolution evaluated as a confluent divided difference.
    // For close nodes expand about the largest energy. All terms of the
    // complete homogeneous polynomial series are then nonnegative.
    Jet confluent(Real t) const {
        const int m = nodes.size();
        Real d[16][16]{};
        for (int i = m - 1; i >= 0; --i) {
            d[i][i] = std::exp(-t * nodes[i]);
            for (int j = i + 1; j < m; ++j) {
                const Real gap = nodes[j] - nodes[i];
                if (t * gap > 1) {
                    d[i][j] = (d[i][j - 1] - d[i + 1][j]) / gap;
                } else {
                    // exp[-t E_i,...,-t E_j] times t^(j-i).
                    Real h[26] = {1};
                    Real leading = d[j][j];
                    for (int a = i; a < j; ++a) {
                        leading *= t / (a - i + 1);
                        const Real x = t * (nodes[j] - nodes[a]);
                        for (int k = 1; k <= 25; ++k)
                            h[k] += x * h[k - 1];
                    }
                    Real v = 0;
                    for (int k = 25; k > 0; --k)
                        v = (h[k] + v) / (j - i + k);
                    d[i][j] = leading * (1 + v);
                }
            }
        }
        // D'_m = D_(m-1) - E_first D_m. Drop the smallest energy first.
        Real v = d[0][m - 1], b = (m > 1 ? d[1][m - 1] : 0) - nodes[0] * v;
        Real bb = (m > 2 ? d[2][m - 1] : 0) - (m > 1 ? nodes[1] * d[1][m - 1] : 0) - nodes[0] * b;
        return {v, b, bb};
    }

  public:
    explicit Intervals(std::vector<Real> e) : nodes(std::move(e)) {
        if (nodes.empty() || nodes.size() > 16)
            throw std::invalid_argument("expected 1..16 imaginary-time intervals");
        std::sort(nodes.begin(), nodes.end());
        // Avoid building ill-conditioned partial fractions when the spread
        // dwarfs a nonzero gap. Never merge close but distinct energies.
        for (std::size_t i = 1; i < nodes.size(); ++i) {
            Real gap = nodes[i] - nodes[i - 1];
            if (gap > 0 && gap < 1e-4L * (nodes.back() - nodes.front())) {
                stable = false;
                return;
            }
        }
        terms.push_back({nodes[0], 1, 0});
        for (std::size_t i = 1; i < nodes.size(); ++i) {
            // Add 1/(p+x). Equal poles simply raise the degree. For
            // unequal poles peel powers off using partial fractions.
            const Real x = nodes[i];
            std::map<std::pair<Real, int>, Real> next;
            for (auto [a, c, k] : terms) {
                if (a == x)
                    next[{x, k + 1}] += c;
                else {
                    for (int j = k; j >= 0; --j) {
                        c /= x - a;
                        next[{a, j}] += c;
                        c = -c;
                    }
                    next[{x, 0}] += c;
                }
            }
            terms.clear();
            for (auto [key, c] : next) {
                if (!std::isfinite(c))
                    stable = false;
                terms.push_back({key.first, c, key.second});
            }
        }
    }
    Jet weight(Real t, bool open = false) const {
        Jet f;
        Real scale = 0;
        if (stable && t > 0) {
            Sum sum;
            for (auto [e, c, k] : terms) {
                Real x = c * std::exp(-t * e), y = 0, z = 0;
                for (int a = 1; a <= k; ++a) {
                    z = y;
                    y = x;
                    x *= t / a;
                }
                sum.add({x, y - e * x, z - 2 * e * y + e * e * x});
                scale += std::abs(x) + t * (std::abs(y) + e * std::abs(x)) +
                         t * t * (std::abs(z) + 2 * e * std::abs(y) + e * e * std::abs(x));
            }
            f = sum.get();
        }
        if (!stable || t == 0 || !(f.v > 0 && scale < 256 * f.v)) {
            f = confluent(t);
        }
        // One endpoint fixes the time origin of a bridge fragment.
        // Omit -beta analytically, including its two derivatives.
        if (open)
            return nodes.size() % 2 ? f : f * (-1);
        Jet w{t * f.v, f.v + t * f.b, 2 * f.b + t * f.bb};
        return nodes.size() % 2 ? w * (-1) : w;
    }
};
} // namespace glc::strong
