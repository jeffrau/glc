#pragma once
#include <array>

// Coefficients for the two insertions in the SLD quantum Fisher matrix.
// W[n][r] = scale n! [x^r y^(n-r)] 2(exp(x)-exp(y))^2/(exp(x)+exp(y)).
// Multiply through by the denominator to get the triangular recurrence.
// The common factor 8 clears all denominators through n=32. Compile-time
// evaluation checks exact division and signed integer range at every step.
namespace glc::fisher {
constexpr int scale = 8;
constexpr int maximum = 32;
inline constexpr auto weights = [] {
    using Int = __int128_t;
    std::array<std::array<Int, maximum + 1>, maximum + 1> w{};
    for (int n = 0; n <= maximum; ++n) {
        Int binomial = 1;
        for (int r = 0; r <= n; ++r) {
            Int a = scale * ((Int(2) << n) * ((r == 0) + (r == n)) - 4 * binomial);
            Int choose = 1;
            for (int k = 1; k <= n; ++k) {
                choose = choose * (n - k + 1) / k;
                if (r >= k)
                    a -= choose * w[n - k][r - k];
                if (n - r >= k)
                    a -= choose * w[n - k][r];
            }
            if (a % 2)
                throw "nonintegral Fisher weight";
            w[n][r] = a / 2;
            binomial = binomial * (n - r) / (r + 1);
        }
        Int sum = 0;
        for (int r = 0; r <= n; ++r)
            sum += w[n][r];
        if (sum)
            throw "nonzero Fisher weight on commuting probes";
    }
    return w;
}();
} // namespace glc::fisher
