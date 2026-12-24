#pragma once
#include "renyi.hpp"
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace glc::experimental {
using Mask = std::uint64_t;
using CutWeights = std::map<Mask, Real>;

inline Model cut_model(const CompiledModel &m, const std::vector<Plane> &planes) {
    auto geometry = m.geometry();
    // A local change of basis is harmless only when every constituent
    // belongs to the same subsystem on every translated copy.
    for (std::size_t a = 0; a < m.model.sites.size(); ++a) {
        const auto &site = m.model.sites[a];
        if (site.spins.empty())
            continue;
        auto &pos = geometry.atoms[a].position;
        pos += site.spins.front().position;
        for (const auto &plane : planes) {
            auto layer = [&](const Vec3 &r) {
                Real x = plane.offset;
                for (int k = 0; k < geometry.dimension; ++k)
                    x -= plane.normal[k] * r[k];
                return std::ceil(x);
            };
            for (const auto &member : site.spins)
                if (layer(site.position + member.position) != layer(pos))
                    throw std::invalid_argument("translated Renyi cut splits a local block");
        }
    }
    return geometry;
}

// Translation t moves the p cut coordinates by N t. Count the image lattice,
// not independent integer shifts if the rows of N span a nonprimitive sublattice.
class CutGeometry {
    using Wide = boost::multiprecision::int256_t;
    using Column = std::array<std::int64_t, 3>;
    const Model &model;
    const std::vector<Plane> &planes;
    const int p;
    std::array<Column, 3> columns{};
    Wide index = 1;
    static Wide det(const Column &a, const Column &b, const Column &c) {
        return Wide(a[0]) * (Wide(b[1]) * c[2] - Wide(b[2]) * c[1]) +
               Wide(a[1]) * (Wide(b[2]) * c[0] - Wide(b[0]) * c[2]) +
               Wide(a[2]) * (Wide(b[0]) * c[1] - Wide(b[1]) * c[0]);
    }
    static Wide minor(const Column &a, const Column &b) {
        return Wide(a[0]) * b[1] - Wide(a[1]) * b[0];
    }
    bool allowed(const Column &shift) const {
        if (index == 1)
            return true;
        // Appending a column preserves the lattice iff all new maximal
        // minors remain divisible by the original index.
        for (int i = 0; i < model.dimension; ++i) {
            if (p == 2 && minor(columns[i], shift) % index != 0)
                return false;
            if (p == 3 && det(columns[i], columns[(i + 1) % 3], shift) % index != 0)
                return false;
        }
        return true;
    }

    // At fixed offsets, average over all orthants for each nonempty subset
    // of planes. Lower-dimensional faces cancel before summing placements.
    template <class T>
    void accumulate(std::map<Mask, T> &weights, Mask all, const std::array<Mask, 3> &side,
                    T count) const {
        const int end = 1 << p;
        for (int subset = 1; subset < end; ++subset) {
            T factor = (p - std::popcount(unsigned(subset))) % 2 ? -count : count;
            if constexpr (std::is_same_v<T, Real>)
                factor /= end;
            for (int signs = subset;; signs = (signs - 1) & subset) {
                Mask part = all;
                for (int j = 0; j < p; ++j)
                    if (subset & (1 << j))
                        part &= signs & (1 << j) ? side[j] : all ^ side[j];
                if (part && part != all)
                    weights[std::min(part, all ^ part)] += factor;
                if (!signs)
                    break;
            }
        }
    }

  public:
    CutGeometry(const Model &geometry, const std::vector<Plane> &cuts)
        : model(geometry), planes(cuts), p(int(cuts.size())) {
        if (p < 1 || p > model.dimension || model.dimension > 3)
            throw std::invalid_argument("expected one to dimension independent cut planes");
        for (int j = 0; j < p; ++j) {
            std::int64_t divisor = 0;
            for (int k = 0; k < 3; ++k) {
                auto x = columns[k][j] = planes[j].normal[k];
                if (k >= model.dimension && x)
                    throw std::invalid_argument("cut normal outside periodic dimensions");
                divisor = std::gcd(divisor, x);
            }
            if (divisor != 1 || !std::isfinite(planes[j].offset))
                throw std::invalid_argument(
                    "cut requires a primitive integer normal and finite offset");
        }
        if (p == 2) {
            index = 0;
            for (int k = 0; k < 3; ++k) {
                Wide x = abs(minor(columns[k], columns[(k + 1) % 3]));
                while (x != 0) {
                    Wide next = index % x;
                    index = x;
                    x = next;
                }
            }
        } else if (p == 3) {
            index = abs(det(columns[0], columns[1], columns[2]));
        }
        if (index == 0)
            throw std::invalid_argument("cut planes must be independent");
    }

    // Integral weights have a common denominator 2^p.
    template <class T = Real> std::map<Mask, T> weights(const std::vector<Site> &sites) const {
        if (sites.size() >= std::numeric_limits<Mask>::digits)
            throw std::length_error("cluster exceeds bipartition mask width");
        const Mask all = (Mask(1) << sites.size()) - 1;
        // A site belongs to the positive half-space from shift ceil(o-n.r)
        // onwards. Equal thresholds are one simultaneous change of mask.
        std::array<std::map<std::int64_t, Mask>, 3> layers;
        for (int j = 0; j < p; ++j) {
            for (std::size_t i = 0; i < sites.size(); ++i) {
                auto &s = sites[i];
                Real x = planes[j].offset;
                for (int k = 0; k < model.dimension; ++k)
                    x -= columns[k][j] * model.atoms[s.basis].position[k];
                if (!std::isfinite(x) || std::abs(x) >= std::ldexp(Real(1), 61))
                    throw std::overflow_error("cut coordinate exceeds integer range");
                Wide shift = std::int64_t(std::ceil(x));
                for (int k = 0; k < model.dimension; ++k)
                    shift -= Wide(columns[k][j]) * s.cell[k];
                if (abs(shift) >= (Wide(1) << 62))
                    throw std::overflow_error("cut shift exceeds integer range");
                layers[j][shift.convert_to<std::int64_t>()] |= Mask(1) << i;
            }
            if (layers[j].size() < 2)
                return {};
        }
        std::map<Mask, T> out;
        std::array<Mask, 3> side{};
        Column shift{};
        auto visit = [&](auto &self, int j, T count) -> void {
            if (j == p) {
                if (allowed(shift))
                    accumulate(out, all, side, count);
                return;
            }
            side[j] = 0;
            for (const auto &[lo, bits] : layers[j]) {
                side[j] |= bits;
                if (side[j] == all)
                    break;
                auto hi = layers[j].upper_bound(lo)->first;
                // Membership is periodic modulo the lattice index. In
                // particular every ordinary axis cut needs just one visit.
                auto period = std::min(index, Wide(hi - lo)).convert_to<std::int64_t>();
                for (auto t = lo; t < lo + period; ++t) {
                    shift[j] = t;
                    self(self, j + 1, count * (1 + (hi - 1 - t) / period));
                }
            }
        };
        visit(visit, 0, 1);
        std::erase_if(out, [](const auto &v) { return v.second == 0; });
        return out;
    }
};
} // namespace glc::experimental
