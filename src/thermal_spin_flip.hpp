#pragma once
#include "symmetry_internal.hpp"
#include <array>
#include <cmath>

namespace glc {
using symmetry_detail::TraceAction;
using symmetry_detail::TraceSigns;

// One small record per selected support. An invariant H term admits
// both source signs, a symmetry-breaking term admits neither.
struct ThermalParity {
    TraceSigns reversal, time;
    ThermalParity &operator&=(ThermalParity b) {
        reversal &= b.reversal;
        time &= b.time;
        return *this;
    }
    bool is_odd() const { return reversal.odd || time.odd; }
    bool odd_product(ThermalParity b) const {
        return reversal.odd_product(b.reversal) || time.odd_product(b.time);
    }
};

// Prepare both automatic actions once, independently of spatial orbits.
// Keeping the local signs also covers clusters that omit a symmetry-breaking
// term, or use just one component of a mixed source.
class ThermalReversal {
    std::optional<TraceAction> reverse_, time_;
    std::vector<ThermalParity> terms_;
    ThermalParity all_;

  public:
    ThermalReversal(const Prepared &p, bool enabled, bool scalar = false) {
        if (!enabled) {
            all_ = {{false, false}, {false, false}};
            return;
        }
        reverse_ = TraceAction::reversal(p, false);
        time_ = TraceAction::reversal(p, true);
        for (const auto &term : p.terms) {
            auto q = signs(term, term.h);
            q.reversal.odd = q.reversal.even;
            q.time.odd = q.time.even;
            if (scalar)
                q &= signs(term, term.q);
            terms_.push_back(q);
            all_ &= q;
        }
    }
    ThermalParity signs(const Term &term, const Matrix &q) const {
        if (!reverse_)
            return {{false, false}, {false, false}};
        return {reverse_->signs(term, q), time_->signs(term, q)};
    }
    ThermalParity all() const { return all_; }
    ThermalParity selected(const Cluster &c) const {
        if (terms_.empty() || (all_.reversal.even && all_.reversal.odd &&
                               all_.time.even && all_.time.odd))
            return all_;
        ThermalParity result;
        for (auto i : c)
            result &= terms_[i.term];
        return result;
    }
};

// Preconditions: a sorted invariant component is mapped to itself by the
// global reversal, and op commutes with that reversal exactly. Its local
// indices are also reversed. Pair states are (|i> +/- |Pi>)/sqrt(2);
// a fixed state occurs only in the plus block. Pair/pair entries use the
// algebraically simplified expression, avoiding unnecessary square roots.
inline std::array<Sparse, 2> thermal_reversal_blocks(const Sparse &op) {
    const int size = op.rows();
    std::array<Sparse, 2> blocks;
    const Real sqrt_two = std::sqrt(Real(2));
    for (int sign_index = 0; sign_index < 2; ++sign_index) {
        const Real sign = sign_index == 0 ? 1 : -1;
        const int reduced = (size + (sign_index == 0 ? 1 : 0)) / 2;
        std::vector<Eigen::Triplet<Complex>> entries;
        for (int col = 0; col < reduced; ++col) {
            const bool fixed_col = col == size - 1 - col;
            for (Sparse::InnerIterator entry(op, col); entry; ++entry) {
                const int row = entry.row();
                if (row >= reduced) continue;
                const bool fixed_row = row == size - 1 - row;
                const Real factor = fixed_row != fixed_col ? sqrt_two : 1;
                entries.emplace_back(row, col, factor * entry.value());
            }
            if (!fixed_col)
                for (Sparse::InnerIterator entry(op, size - 1 - col); entry; ++entry) {
                    const int row = entry.row();
                    if (row >= reduced || row == size - 1 - row) continue;
                    entries.emplace_back(row, col, sign * entry.value());
                }
        }
        blocks[sign_index].resize(reduced, reduced);
        blocks[sign_index].setFromTriplets(entries.begin(), entries.end());
        blocks[sign_index].prune([](int, int, Complex value) { return value != Complex{}; });
    }
    return blocks;
}
} // namespace glc
