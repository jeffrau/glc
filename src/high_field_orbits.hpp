#pragma once
#include "symmetry_internal.hpp"

namespace glc::detail {
// The representative of an image is found by the FIRST operation carrying
// that image onto it. Walk inverse maps in this same order when expanding the
// final answer. This also fixes the choice of spin lift at a stabilizer.
class HighFieldOrbits {
    std::vector<PermutationSymmetry> inverse;
    std::vector<bool> permutation_only;

    // The growth and final selection tests use exact spin-half flip masks.
    // A tensor match within tolerance need not preserve an exact zero.
    static bool preserves_masks(const Prepared &p, const PermutationSymmetry &op, int i) {
        const auto &a = p.terms[i], &b = p.terms[op.term_map[i]];
        for (auto s : a.sites)
            if (p.model->atoms[s.basis].twice_spin != 1)
                return true; // neither mask test prunes such a cluster
        Site first = transform_site(op, a.sites[0]);
        first.cell = first.cell - op.term_shift[i];
        bool swap = first != b.sites[0];
        auto masks = [](const Matrix &h, bool reverse) {
            unsigned set = 0;
            for (int col = 0; col < h.cols(); ++col)
                for (int row = 0; row < h.rows(); ++row)
                    if (h(row, col) != Complex{}) {
                        unsigned m = row ^ col;
                        if (reverse)
                            m = ((m & 1) << 1) | (m >> 1);
                        set |= 1u << m;
                    }
            return set;
        };
        return masks(a.h, swap) == masks(b.h, false);
    }
    // An exact identity action on the response permits a pure relabelling of
    // sites. For other lifts use the full inverse transformation, including
    // conjugation and all internal (possibly probe-completion) columns.
    static bool relabel(const PermutationSymmetry &op, std::size_t probes) {
        if (!op.action)
            return true;
        const auto &u = *op.action;
        if (u.anti)
            return false;
        for (auto &s : u.sector)
            if (s(0, 0) != Complex(1))
                return false;
        for (int i = 0; i < int(op.basis_map.size()); ++i)
            for (int j = 0; j < int(probes); ++j) {
                auto it = u.inverse_channels.find({j, i});
                if (it == u.inverse_channels.end())
                    return false;
                const auto &terms = it->second;
                if (terms.size() != 1 || terms[0].key.first != j || terms[0].factor != Complex(1))
                    return false;
            }
        return true;
    }

  public:
    // The combined spin/spatial planner checks closure. For the original
    // fixed-spin inference path also check the induced action on terms,
    // modulo a common translation, before reducing a growth frontier.
    static bool closed(const SymmetryInfo &group, int dim) {
        if (group.operations.front().action)
            return true;
        auto key = [&](const PermutationSymmetry &x, const PermutationSymmetry &y) {
            std::vector<int> k;
            for (int i = 0; i < dim; ++i) {
                Cell e{};
                e[i] = 1;
                auto d =
                    symmetry_detail::rotate(x.rotation, symmetry_detail::rotate(y.rotation, e));
                k.insert(k.end(), d.begin(), d.end());
            }
            Cell shift{};
            for (int i = 0; i < int(y.term_map.size()); ++i) {
                auto j = y.term_map[i];
                k.push_back(x.term_map[j]);
                auto s = symmetry_detail::rotate(x.rotation, y.term_shift[i]) + x.term_shift[j];
                if (!i)
                    shift = s;
                for (int v : s - shift)
                    k.push_back(v);
            }
            return k;
        };
        std::set<std::vector<int>> keys;
        for (auto &x : group.operations)
            keys.insert(key(x, group.operations.front()));
        for (auto &x : group.operations)
            for (auto &y : group.operations)
                if (!keys.contains(key(x, y)))
                    return false;
        return true;
    }

    static std::optional<HighFieldOrbits> plan(const Prepared &p, const SymmetryInfo &group,
                                               const Limits &limits, std::size_t probes) {
        if (!limits.high_field_orbits || p.ising || limits.site_clusters ||
            group.operations.size() < 2 || !closed(group, p.model->dimension))
            return {};
        HighFieldOrbits out;
        for (const auto &op : group.operations) {
            auto &back = out.inverse.emplace_back();
            back.rotation = op.inverse;
            back.term_map.resize(p.terms.size(), -1);
            back.term_shift.resize(p.terms.size());
            for (int i = 0; i < int(p.terms.size()); ++i) {
                int j = op.term_map.at(i);
                if (back.term_map.at(j) != -1 ||
                    (limits.selection_rules && !preserves_masks(p, op, i)))
                    return {};
                back.term_map[j] = i;
                back.term_shift[j] = symmetry_detail::rotate(op.inverse, Cell{} - op.term_shift[i]);
            }
            out.permutation_only.push_back(relabel(op, probes));
        }
        return out;
    }
    bool relabel(std::size_t i) const {
        return permutation_only[i];
    }

    // Only the current orbit needs an image set. A stabilizer may have as
    // many elements as the group (e.g. a single onsite insertion).
    template <class Visit>
    std::size_t images(const Prepared &p, const Cluster &c, Visit visit) const {
        std::set<Cluster> seen;
        for (std::size_t i = 0; i < inverse.size(); ++i) {
            auto image = canonicalize(p, transform_cluster(inverse[i], c));
            if (seen.insert(std::move(image.terms)).second)
                visit(i);
        }
        return seen.size();
    }
};
} // namespace glc::detail
