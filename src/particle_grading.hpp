#pragma once
#include "glc/particle_grading.hpp"

namespace glc {
// Call only with frames produced by resolve_particle_grading for this model.
// All Hamiltonian and probe operators use exactly the same local phases.
Prepared prepare_pair_operators(const Model &, const Observable &, const Reference &,
                                const std::vector<ParticleFrame> &);

// In a prepared onsite or bond term the first site's level varies fastest.
// Check each term separately. Cancellations between terms need not hold on
// every subcluster, and an arbitrarily small nonzero transition counts.
struct ParticleConservation {
    bool number = true, parity = true;
};
inline ParticleConservation particle_conservation(const Prepared &p, const Term &term) {
    const int da = p.model->atoms[term.sites.front().basis].twice_spin + 1;
    auto grade = [da](int k) { return k % da + k / da; };
    ParticleConservation result;
    for (int j = 0; j < term.h.cols(); ++j)
        for (int i = 0; i < term.h.rows(); ++i)
            if (term.h(i, j) != Complex{}) {
                const int delta = grade(i) - grade(j);
                if (delta % 2 != 0)
                    return {false, false};
                result.number &= delta == 0;
            }
    return result;
}
} // namespace glc
