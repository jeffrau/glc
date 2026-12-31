#pragma once
#include "glc/expansions.hpp"
#include "product_layout.hpp"
#include <stdexcept>
#include <unordered_map>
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
// Product addresses identify configurations, compact rows index all
// matrices. A full solve uses the identity map. Only the off-diagonal
// covariance needs the reverse lookup after assembly.
struct site_rows {
    std::vector<product_id> labels;
    std::unordered_map<product_id, int> sparse;
    std::vector<int> dense;

    product_id label(int row) const { return labels.empty() ? row : labels[row]; }
    int find(product_id state) const {
        if (labels.empty())
            return int(state); // exhaustive Basis checked at construction
        if (!dense.empty())
            return dense[state];
        auto it = sparse.find(state);
        return it == sparse.end() ? -1 : it->second;
    }
};
std::vector<Matrix> finite_diagonal_covariance(const Prepared &, const product_layout &,
                                               const site_rows &, const std::vector<Real> &,
                                               const Sparse &, std::size_t, std::vector<Vector> &);
std::vector<Matrix> finite_onsite_covariance(const Prepared &, const product_layout &,
                                             const site_rows &, const std::vector<Real> &,
                                             const Sparse &, std::size_t, std::vector<Vector> &);
// Returns the first-order vacuum constant removed from the active terms.
Real center_site_perturbation(Prepared &);
Prepared site_inventory(const Prepared &);
} // namespace glc
