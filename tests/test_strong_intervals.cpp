#include "strong_intervals.hpp"
#include <iostream>
#include <stdexcept>

using glc::Real;
using glc::strong::Intervals;
using glc::strong::Jet;

// Reference triples from the upper-right element of t exp(t A), where
// A has diagonal -E and superdiagonal 1, and its first two derivatives.
// Form the entire matrix exponential independently at 85 decimal digits.
static void check(std::vector<Real> e, Real t, Jet expected) {
    for (int perm = 0; perm < 2; ++perm) {
        auto got = Intervals(e).weight(t);
        for (auto k : {&Jet::v, &Jet::b, &Jet::bb})
            if (!(std::abs(got.*k - expected.*k) <= 2e-12L * std::abs(expected.*k))) {
                std::cerr << "t=" << t << " observed " << got.*k << " expected " << expected.*k
                          << "\n";
                throw std::runtime_error("imaginary-time trace mismatch");
            }
        std::reverse(e.begin(), e.end());
    }
}
int main() {
    check({.3L}, 0, {0, -1, .6L});
    check({.3L, .3L}, 0, {0, 0, 2});
    check({0, 0, 1e-14L, 2, 2, 7}, .43L,
          {.0000257462590091358960311999L, .000320249693450059277718158L,
           .00316401338517135976522933L});
    check(
        {0, .7L, 1, 1 + 1e-12L, 1.7L, 3.9L}, .9L,
        {.00138046673410957203830643L, .00752500988571290883672691L, .0310143488791896255755935L});
    check({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, .1L,
          {1.45202023103899065526367e-20L, 1.66389396130114418355123e-18L,
           1.73257417528079668685027e-16L});
    check({0, .2L, 2, 3.1L, 4, 6.4L, 12}, 100,
          {-0.26251680036511476445613L, -.00262516814568195819419554L,
           2.55655458989341639879123e-11L});
    check({0, 0, 0, 1, 1, 1, 2, 2}, 20,
          {648.749990807254844184244L, 112.437507867423376351183L, 12.9999933301068787362099L});
    check({0, 0, 1.1L, 1.2L, 2.6L, 2.9L, 3.1L}, .001L,
          {-1.38672800289327633039321e-24L, -9.70493694559993163500546e-21L,
           -5.82123526969128391414164e-17L});
    for (int n = 1; n <= 12; ++n) {
        Real t = 3.5L, e = .83L;
        Real f = std::pow(-t, n) * std::exp(-e * t) / std::tgamma(Real(n));
        check(std::vector<Real>(n, e), t,
              {f, f * (n / t - e), f * ((n / t - e) * (n / t - e) - n / t / t)});
    }
}
