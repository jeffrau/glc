#pragma once
#include "nlce_space.hpp"

namespace glc::experimental::nlce_detail {
using Energies = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
struct Ensemble {
    Energies weights;
    Real beta, partition;
};

Size estimate_negativity(Job &, const NLCERequest &, Size fixed);

// Each component includes all irreducible sectors, lifted into the local
// product basis. Columns refer to the common, globally normalized Gibbs grid.
template <class Scalar> struct Negativity {
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    struct Component {
        int first;
        std::vector<int> states;
        Dense vectors, density;
    };
    std::vector<Component> components;
    void capture(const Matrix &, int, const std::vector<int> &);
    void measure(const Space &, Job &, const std::vector<Ensemble> &, bool pair,
                 const std::function<Energies(Dense &)> &);
};
} // namespace glc::experimental::nlce_detail
