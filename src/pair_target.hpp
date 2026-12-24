#pragma once
#include "finite_kernels.hpp"
#include "glc/isolated_pair.hpp"
#include <set>

namespace glc::pair_detail {
// Only bare projectors are selected. All other product states stay virtual.
struct Target {
    Real energy, separation = 0;
    std::string status;
    std::set<PairType> types;
    bool flip_support = false;
    std::size_t dense_budget = Limits::default_workspace_bytes;
    void select(PairResult &, const std::vector<Real> &gaps, const Prepared &, const Limits &);
    enum class Support { Prefix, Hamiltonian, DiagonalProbe };
    bool possible(const Prepared &, const Cluster &, std::size_t order, Support) const;
    bool contains(Site a, Site b) const {
        if (b < a)
            std::swap(a, b);
        return types.contains({a.basis, b.basis, b.cell - a.cell});
    }
    bool matches(Real e) const;
    FinitePair active(const PairBasis &, const std::vector<Real> &, const Sparse &, std::size_t,
                      const std::vector<Sparse> &, PairInteraction &) const;
    FinitePair exterior(int count, const std::vector<int> &selected, const std::vector<Real> &,
                        const Sparse &, std::size_t, const std::vector<int> *partners) const;
    FinitePair active(const Basis &, const std::vector<Real> &, const Sparse &, std::size_t,
                      const std::vector<Sparse> &, PairInteraction &) const;
    FinitePair exterior(const Basis &, const std::vector<Real> &, const Sparse &, std::size_t,
                        const std::vector<int> *partners) const;
};

PairResult expand(const Model &, const Observable &, const Reference &, std::size_t, Limits,
                  Progress, const std::vector<Observable> &, const ParticleNumbers &, Target *,
                  bool coupled = false);
std::vector<Matrix> project(SectorFrame &, const std::vector<Matrix> &, int, bool reduce = false);
std::vector<PairPole> resolve_poles(std::vector<Matrix>, const std::vector<Matrix> &);
} // namespace glc::pair_detail
