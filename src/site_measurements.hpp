#pragma once
#include "glc/expansions.hpp"
#include <stdexcept>
namespace glc {
struct SiteCertificateFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Internal, optional measurements on induced Ising graphs. Ordinary hopping and
// covariance share endpoint transport only. They use separate finite kernels.
struct SiteMeasurements {
    bool curvature = false;
    std::size_t workspace_bytes = 0;
    Series second;
    std::vector<std::vector<Complex>> means;
    std::map<HoppingKey, std::vector<Complex>> covariance;
    std::size_t largest_workspace = 0;
};
void finite_curvature(const std::vector<Real> &, const Sparse &, const Sparse &, Series &energy,
                      Series &first, Series &second);
std::vector<Matrix> finite_diagonal_covariance(const Prepared &, const Basis &,
                                               const std::vector<int> &, const std::vector<Real> &,
                                               const Sparse &, std::size_t, std::vector<Vector> &);
std::vector<Matrix> finite_onsite_covariance(const Prepared &, const Basis &,
                                             const std::vector<int> &, const std::vector<Real> &,
                                             const Sparse &, std::size_t, std::vector<Vector> &);
// Returns the first-order vacuum constant removed from the active terms.
Real center_site_perturbation(Prepared &);
Prepared site_inventory(const Prepared &);
} // namespace glc
