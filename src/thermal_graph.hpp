#pragma once
#include "abstract_sites.hpp"
#include "thermal_insertions.hpp"
#include <numeric>

namespace glc {
// A thermal interaction cluster contains selected onsite and bond terms.
// Colors retain every selected H and Q matrix, the onsite-term presence, local
// dimensions and directed endpoint order. Thus a graph isomorphism preserves
// the full family of subset Hamiltonians, not merely their summed operator.
// Its reduced log Z and source derivatives can be reused before assembly.
class ThermalGraphModel {
    const Prepared &p_;
    std::map<KernelKey, int> colors_;
    std::vector<int> bare_, onsite_, forward_, reverse_;
    int color(KernelKey key) {
        auto [it, added] = colors_.emplace(std::move(key), colors_.size() + 1);
        return it->second;
    }
    static Matrix reverse(const Matrix &a, int da, int db) {
        Matrix out(a.rows(), a.cols());
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                out(i / da + db * (i % da), j / da + db * (j % da)) = a(i, j);
        return out;
    }

  public:
    explicit ThermalGraphModel(const Prepared &p,
                               const std::vector<std::map<std::size_t, Matrix>> *channels = nullptr)
        : p_(p) {
        for (const auto &atom : p.model->atoms)
            bare_.push_back(color({0, Real(atom.twice_spin + 1)}));
        for (const auto &term : p.terms) {
            const int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
            auto append_sources = [&](KernelKey &key, int db = 0) {
                auto append = [&](const Matrix &q) {
                    if (db)
                        append_matrix(key, reverse(q, da, db));
                    else
                        append_matrix(key, q);
                };
                if (!channels)
                    return append(term.q);
                for (auto &[index, q] : channels->at(onsite_.size())) {
                    key.push_back(index);
                    append(q);
                }
            };
            if (term.sites.size() == 1) {
                KernelKey key{1, Real(da)};
                append_matrix(key, term.h);
                append_sources(key);
                onsite_.push_back(color(std::move(key)));
                forward_.push_back(0);
                reverse_.push_back(0);
            } else {
                const int db = p.model->atoms[term.sites[1].basis].twice_spin + 1;
                KernelKey key{2, Real(da), Real(db)}, reversed{2, Real(db), Real(da)};
                append_matrix(key, term.h);
                append_sources(key);
                append_matrix(reversed, reverse(term.h, da, db));
                append_sources(reversed, db);
                onsite_.push_back(0);
                forward_.push_back(color(std::move(key)));
                reverse_.push_back(color(std::move(reversed)));
            }
        }
    }
    // The induced graph includes every onsite term on a selected vertex and
    // every internal exchange. For spatial measurements preserve the basis
    // label as well, so that translated components have unambiguous anchors.
    topology::Lattice lattice(std::optional<std::size_t> markers = {}) const {
        const auto end = markers.value_or(p_.terms.size());
        topology::Lattice result(bare_);
        if (markers)
            std::iota(result.colors.begin(), result.colors.end(), 1);
        for (std::size_t i = 0; i < end; ++i) {
            const auto &s = p_.terms[i].sites;
            if (s.size() == 1) {
                if (!markers)
                    result.colors[s[0].basis] = onsite_[i];
            } else
                result.link(s[0].basis, s[1].basis, s[1].cell - s[0].cell,
                            forward_[i], reverse_[i]);
        }
        for (auto i = end; i < p_.terms.size(); ++i)
            result.mark(p_.terms[i].sites);
        return result;
    }
    KernelKey operator()(const Cluster &cluster, const std::vector<Site> &sites,
                         std::size_t markers = 0) const {
        auto key = thermal_detail::support_key(p_, cluster, sites, markers, bare_, onsite_,
                                               forward_, reverse_);
        return KernelKey(key.begin(), key.end());
    }
};
} // namespace glc
