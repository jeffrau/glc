#pragma once
#include "glc/local_system.hpp"

namespace glc::local_detail {
using Supports = std::map<std::vector<Site>, FactoredOperator>;
using Labels = std::vector<int>;
struct VerifiedAction {
    std::string name;
    int modulus = 0;
    bool permutes = false;
    bool physical = true;
    // All local maps of one operation are permutations or all are diagonal.
    std::vector<Labels> local;
    std::vector<InternalAction> input{};
};
bool overlapping_intervals(const CompiledModel &, int sectors);
bool needs_internal(const CompiledModel &, const InternalSymmetry &, bool rules, int sectors);
void resolve_internal(CompiledModel &, const InternalSymmetry &, const Supports &,
                      const std::vector<Matrix> &, std::size_t);
void resolve_frame(const LocalSystem &, LocalFrame &, int block,
                   const std::vector<VerifiedAction> &, std::vector<InternalSector> &);
void restrict_hamiltonian(const CompiledModel &, FactoredOperator &);
} // namespace glc::local_detail
