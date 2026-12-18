#pragma once
#include "local_space.hpp"
#include "workspace.hpp"

namespace glc::local_detail {
// An automatic request may decline the sparse path before solving.
// A forced request either returns a completed result or throws.
std::optional<FinitePair> sparse_local_waves(Space &, const std::vector<Action> &bonds,
                                             const std::vector<Action> &probes, int order,
                                             std::size_t budget, std::size_t &peak, Workspace &,
                                             std::optional<Workspace::Lease> &, bool automatic,
                                             bool &workspace_switch);
} // namespace glc::local_detail
