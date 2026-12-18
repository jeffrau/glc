#pragma once
#ifdef GLC_QUAD
#include <charconv>
#include <ostream>
#include <stdexcept>
#include <stdfloat>
#endif

namespace glc {
#ifdef GLC_QUAD
using Real = std::float128_t;
// Diagnostic streams have no binary128 overload in libstdc++. Use a
// round-tripping representation even for messages about tiny denominators.
inline std::ostream &operator<<(std::ostream &out, Real x) {
    char text[96];
    const auto [end, ec] = std::to_chars(text, text + sizeof text, x);
    if (ec != std::errc{})
        throw std::runtime_error("cannot format binary128 number");
    return out.write(text, end - text);
}
#else
using Real = long double;
#endif
} // namespace glc
