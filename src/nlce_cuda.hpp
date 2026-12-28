#pragma once
#include "nlce_detail.hpp"
#include <memory>

namespace glc::experimental::nlce_detail {
inline Size cuda_threshold(const NLCERequest &r, bool vectors) {
    return r.cuda_min_dimension ? r.cuda_min_dimension : (vectors ? 1024 : 1536);
}
inline bool cuda_selected(const NLCERequest &r, Size n, bool vectors) {
    return r.double_precision && has_nlce_cuda() &&
           (r.dense_solver == NLCEDenseSolver::cuda ||
            (r.dense_solver == NLCEDenseSolver::automatic && n >= cuda_threshold(r, vectors)));
}
// One lease owns the device from the solve to the last product that
// reuses its vectors. Never retain a lease across two diagonalizations.
class CudaBlock {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    CudaBlock();
    ~CudaBlock();
    bool solve(const NLCERequest &, Job &, int n, bool complex, const void *matrix, double *levels,
               void *vectors, bool keep);
    bool density(const Real *weights, void *output);
    void prepare(const NLCERequest &, Job &, const Matrix &basis);
    bool transform(Matrix &columns);
};
void cuda_plan(const NLCERequest &, Job &);
} // namespace glc::experimental::nlce_detail
