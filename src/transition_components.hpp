#pragma once
#include <vector>

namespace glc::detail {
// Both streaming construction and the fallback sparse scan visit columns
// in order. Only entries surviving exact duplicate reduction join states.
inline int component_root(std::vector<int> &parents, int i) {
    while (parents[i] != i) {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    return i;
}
inline void join_transition(std::vector<int> &parents, int row, int col) {
    parents[component_root(parents, row)] = component_root(parents, col);
}
} // namespace glc::detail
