// Exercise the recovery policy deterministically even on CPU-only builds.
#include "nlce_eigenpairs.hpp"
#include <limits>
#include <stdexcept>
#include <type_traits>

using glc::experimental::nlce_detail::verify_reorder;

void expect(bool ok) {
    if (!ok)
        throw std::runtime_error("eigenpair recovery");
}

template <class T> void exercise(T phase) {
    for (double scale : {1e-200, 1., 1e200}) {
        double upper = std::nextafter(scale, 2 * scale);
        for (int fault = 0; fault < 6; ++fault) {
            // H = diag(-scale, scale, scale, upper). The middle pair is
            // degenerate, and the raw last eigenvector precedes both.
            double e[] = {-scale, upper, scale, scale};
            T v[16]{};
            v[0] = 1;
            v[7] = phase;
            v[9] = v[10] = v[13] = std::sqrt(.5);
            v[14] = -v[9];
            if (fault == 1)
                std::swap(v[0], v[4]); // wrong assignment
            if (fault == 2)
                v[14] = v[9]; // duplicate: residual alone passes
            if (fault == 3)
                e[1] = 1.1 * scale;
            if (fault == 4)
                e[1] = std::numeric_limits<double>::quiet_NaN();
            int products = 0;
            auto multiply = [&](bool gram, const T *q, T *out) {
                expect(gram == (products++ == 1));
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        T &x = out[i + 4 * j];
                        if (!gram)
                            x = (i == 0 ? -scale : i == 3 ? upper : scale) * q[i + 4 * j];
                        else {
                            x = 0;
                            for (int k = 0; k < 4; ++k) {
                                T a = q[k + 4 * i];
                                if constexpr (!std::is_same_v<T, double>)
                                    a = std::conj(a);
                                x += a * q[k + 4 * j];
                            }
                        }
                    }
                if (fault == 5 && gram)
                    out[15] = std::numeric_limits<double>::infinity();
            };
            expect(verify_reorder(4, e, v, multiply) == (fault == 0));
            if (!fault) {
                expect(products == 2 && std::is_sorted(e, e + 4));
                expect(e[3] == upper && v[15] == phase && std::real(v[6]) > 0);
            }
            if (fault == 3 || fault == 4)
                expect(products == 0);
        }
    }
}

int main() {
    exercise(-1.);
    exercise(std::complex<double>(0, 1));
    double e[] = {1., 1. - 7e-13, 1. - 14e-13}, v[9]{};
    auto fail = [](bool, const double *, double *) { expect(false); };
    expect(!verify_reorder(3, e, v, fail));
    expect(!verify_reorder(3, e, static_cast<double *>(nullptr), fail));
}
