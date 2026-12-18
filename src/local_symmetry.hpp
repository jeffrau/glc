#pragma once
#include "glc/local_system.hpp"
namespace glc::local_detail {
// The zero operator is compatible with either character.
template <class Transform> int exact_character(const Matrix &a, Transform transformed) {
    int sign = 0;
    for (int i = 0; i < a.rows(); ++i)
        for (int j = 0; j < a.cols(); ++j) {
            Complex x = a(i, j), y = transformed(i, j);
            if (x == Complex{} && y == Complex{})
                continue;
            int s = y == x ? 1 : y == -x ? -1 : 0;
            if (!s || (sign && sign != s))
                return 0;
            sign = s;
        }
    return sign ? sign : 1;
}
inline int permutation_character(const Matrix &a, const std::vector<int> &permutation) {
    return exact_character(a, [&](int i, int j) { return a(permutation[i], permutation[j]); });
}
void diagonalize(const Matrix &, LocalFrame &);
bool reference_matches(const LocalSystem &);
bool tilted_frame(const LocalSystem &, const std::vector<int> &, LocalFrame &);
void adapt_local_frame(const LocalSystem &, LocalFrame &);
Matrix rotate_local(const LocalSystem &, const LocalFrame &, const Matrix &);
} // namespace glc::local_detail
