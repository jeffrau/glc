#include "nlce_cuda.hpp"
#ifdef GLC_HAVE_CUDA
#include "nlce_eigenpairs.hpp"
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <dlfcn.h>
#include <mutex>
#endif

namespace glc::experimental {
bool has_nlce_cuda() noexcept {
#ifdef GLC_HAVE_CUDA
    return true;
#else
    return false;
#endif
}

namespace nlce_detail {
#ifdef GLC_HAVE_CUDA
namespace {
using Z = std::complex<double>;
static_assert(sizeof(Z) == sizeof(cuDoubleComplex));
struct Failure {
    std::string reason;
};
void require(bool ok, const char *reason) {
    if (!ok)
        throw Failure{reason};
}
void status(int code, const char *name) {
    if (code)
        throw Failure{std::string(name) + " error " + std::to_string(code)};
}

// Do not bind the extension to the runtime at import. Keep the libraries
// loaded for the process lifetime, including destruction of cached handles.
struct Library {
    void *handle;
    explicit Library(const char *soname) : handle(dlopen(soname, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle)
            throw Failure{std::string("cannot load ") + soname};
    }
    template <class T> T get(const char *name) {
        auto fn = reinterpret_cast<T>(dlsym(handle, name));
        if (!fn)
            throw Failure{std::string("missing ") + name};
        return fn;
    }
};

struct Api {
    Library rt{GLC_cudart}, solver{GLC_cusolver}, blas{GLC_cublas};
#define GLC_SYMBOL(lib, f) decltype(&::f) fn_##f = lib.get<decltype(&::f)>(#f)
    GLC_SYMBOL(rt, cudaGetDeviceCount);
    GLC_SYMBOL(rt, cudaGetDevice);
    GLC_SYMBOL(rt, cudaStreamCreateWithFlags);
    GLC_SYMBOL(rt, cudaStreamSynchronize);
    GLC_SYMBOL(rt, cudaStreamDestroy);
    GLC_SYMBOL(rt, cudaMalloc);
    GLC_SYMBOL(rt, cudaFree);
    GLC_SYMBOL(rt, cudaMemGetInfo);
    GLC_SYMBOL(rt, cudaMemcpyAsync);
    GLC_SYMBOL(solver, cusolverDnCreate);
    GLC_SYMBOL(solver, cusolverDnDestroy);
    GLC_SYMBOL(solver, cusolverDnSetStream);
    GLC_SYMBOL(solver, cusolverDnCreateParams);
    GLC_SYMBOL(solver, cusolverDnDestroyParams);
    GLC_SYMBOL(solver, cusolverDnXsyevd_bufferSize);
    GLC_SYMBOL(solver, cusolverDnXsyevd);
    GLC_SYMBOL(blas, cublasCreate_v2);
    GLC_SYMBOL(blas, cublasDestroy_v2);
    GLC_SYMBOL(blas, cublasSetStream_v2);
    GLC_SYMBOL(blas, cublasDdgmm);
    GLC_SYMBOL(blas, cublasZdgmm);
    GLC_SYMBOL(blas, cublasDgemm_v2);
    GLC_SYMBOL(blas, cublasZgemm_v2);
#undef GLC_SYMBOL
};
const Api &api() {
    static const Api table;
    return table;
}

struct Handles {
    const Api &f = api();
    cudaStream_t stream{};
    cusolverDnHandle_t solver{};
    cusolverDnParams_t params{};
    cublasHandle_t blas{};
    void init() {
        status(f.fn_cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "CUDA stream");
        status(f.fn_cusolverDnCreate(&solver), "cuSOLVER create");
        status(f.fn_cusolverDnCreateParams(&params), "cuSOLVER parameters");
        status(f.fn_cusolverDnSetStream(solver, stream), "cuSOLVER stream");
        status(f.fn_cublasCreate_v2(&blas), "cuBLAS create");
        status(f.fn_cublasSetStream_v2(blas, stream), "cuBLAS stream");
    }
    ~Handles() {
        if (blas)
            f.fn_cublasDestroy_v2(blas);
        if (params)
            f.fn_cusolverDnDestroyParams(params);
        if (solver)
            f.fn_cusolverDnDestroy(solver);
        if (stream)
            f.fn_cudaStreamDestroy(stream);
    }
    void sync() const {
        status(f.fn_cudaStreamSynchronize(stream), "CUDA synchronize");
    }
    void copy(void *out, const void *in, Size bytes, cudaMemcpyKind kind) const {
        status(f.fn_cudaMemcpyAsync(out, in, bytes, kind, stream), "CUDA copy");
        sync(); // callers may immediately reuse the host staging storage
    }
};

// Each worker uses its current logical device. Only one job owns workspace
// at once, even when multiple GLC calls or OpenMP workers share a process.
std::mutex device_mutex;
Handles &handles() {
    static std::map<int, std::unique_ptr<Handles>> table;
    int device = -1;
    status(api().fn_cudaGetDevice(&device), "CUDA device");
    auto &entry = table[device];
    if (!entry) {
        auto h = std::make_unique<Handles>();
        h->init();
        entry = std::move(h);
    }
    return *entry;
}

struct Buffer {
    void *ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    void alloc(Size bytes) {
        if (bytes)
            status(api().fn_cudaMalloc(&ptr, bytes), "CUDA allocation");
    }
    ~Buffer() {
        if (ptr)
            api().fn_cudaFree(ptr);
    }
};

struct Layout {
    int n;
    bool complex;
    cusolverEigMode_t mode;
    cudaDataType type;
    Size matrix, levels, scratch = 0, host = 0;
    Layout(const Handles &h, int n, bool complex, bool vectors)
        : n(n), complex(complex),
          mode(vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR),
          type(complex ? CUDA_C_64F : CUDA_R_64F),
          matrix(product(product(n, n), complex ? sizeof(Z) : sizeof(double))),
          levels(product(n, sizeof(double))) {
        status(h.f.fn_cusolverDnXsyevd_bufferSize(h.solver, h.params, mode, CUBLAS_FILL_MODE_LOWER,
                                                  n, type, nullptr, n, CUDA_R_64F, nullptr, type,
                                                  &scratch, &host),
               "cuSOLVER workspace");
        // Original H and host V occupy two of the five reserved matrices.
        require(host <= product(matrix, 3), "cuSOLVER host workspace");
    }
    Size bytes(bool density) const {
        Size extra = plus(scratch, plus(levels, sizeof(int)));
        // Validation of unordered eigenpairs reuses the two Gibbs buffers.
        if (mode == CUSOLVER_EIG_MODE_VECTOR)
            extra = std::max(
                extra, plus(product(matrix, 2), density ? product(levels, complex ? 2 : 1) : 0));
        return plus(matrix, extra);
    }
};

void admit(const NLCERequest &r, Job &job, Size bytes, bool allocate) {
    job.cuda_workspace = std::max(job.cuda_workspace, bytes);
    require(bytes <= r.max_device_workspace_bytes, "exceeds max_device_workspace_bytes");
    if (allocate) {
        Size free, total;
        status(api().fn_cudaMemGetInfo(&free, &total), "CUDA memory query");
        // Leave headroom for context, other users and library allocations.
        require(free >= bytes && free - bytes >= std::max(total / 16, Size(256) << 20),
                "insufficient free device memory");
    }
}
void fallback(const NLCERequest &r, Job &job, const Failure &error) {
    check(r.dense_solver != NLCEDenseSolver::cuda, "dense_solver=cuda " + error.reason);
    ++job.cuda_fallbacks[error.reason];
}
template <class T> void finite(const T *v, Size count) {
    for (Size i = 0; i < count; ++i)
        require(std::isfinite(std::real(v[i])) && std::isfinite(std::imag(v[i])),
                "nonfinite device result");
}
} // namespace

void cuda_plan(const NLCERequest &r, Job &job) {
    const bool vectors = job.width && !job.labels;
    if (!cuda_selected(r, job.planned_blocks.rbegin()->first, vectors))
        return;
    try {
        std::lock_guard lock(device_mutex);
        bool real = r.limits.thermal_real_arithmetic;
        for (const auto &v : job.h.terms)
            real &= v.op->real;
        for (auto [n, count] : job.planned_blocks)
            if (cuda_selected(r, n, vectors)) {
                Layout plan(handles(), int(n), !real, vectors);
                admit(r, job, plan.bytes(job.sector_density), false);
            }
    } catch (const Failure &e) {
        fallback(r, job, e);
    }
}

struct CudaBlock::Impl {
    std::unique_lock<std::mutex> lease{device_mutex};
    Handles &h = handles();
    const NLCERequest &r;
    Job &job;
    int n;
    bool complex;
    Buffer basis, input, output, weight;
    Impl(const NLCERequest &r, Job &job, int n, bool complex)
        : r(r), job(job), n(n), complex(complex) {}

    template <class T>
    void reorder(const Layout &plan, const void *matrix, double *levels, T *vectors) {
        auto multiply = [&](bool gram, const T *v, T *result) {
            if (!gram) {
                h.copy(basis.ptr, v, plan.matrix, cudaMemcpyHostToDevice);
                h.copy(input.ptr, matrix, plan.matrix, cudaMemcpyHostToDevice);
            }
            const void *left = gram ? basis.ptr : input.ptr;
            if constexpr (std::is_same_v<T, double>) {
                double one = 1, zero = 0;
                status(h.f.fn_cublasDgemm_v2(h.blas, gram ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                                             n, n, n, &one, static_cast<const double *>(left), n,
                                             static_cast<const double *>(basis.ptr), n, &zero,
                                             static_cast<double *>(output.ptr), n),
                       "cuBLAS eigenpair check");
            } else {
                cuDoubleComplex one{1, 0}, zero{0, 0};
                status(h.f.fn_cublasZgemm_v2(h.blas, gram ? CUBLAS_OP_C : CUBLAS_OP_N, CUBLAS_OP_N,
                                             n, n, n, &one,
                                             static_cast<const cuDoubleComplex *>(left), n,
                                             static_cast<const cuDoubleComplex *>(basis.ptr), n,
                                             &zero, static_cast<cuDoubleComplex *>(output.ptr), n),
                       "cuBLAS eigenpair check");
            }
            h.copy(result, output.ptr, plan.matrix, cudaMemcpyDeviceToHost);
        };
        require(verify_reorder(n, levels, vectors, multiply), "unverified device eigenpairs");
        ++job.cuda_routines["verified_reorders"];
    }

    void diagonalize(const void *matrix, double *levels, void *vectors, bool keep) {
        Layout plan(h, n, complex, vectors);
        admit(r, job, plan.bytes(keep), true);
        basis.alloc(plan.matrix);
        {
            Buffer energies, work, info;
            energies.alloc(plan.levels);
            work.alloc(plan.scratch);
            info.alloc(sizeof(int));
            std::vector<unsigned char> host(plan.host);
            h.copy(basis.ptr, matrix, plan.matrix, cudaMemcpyHostToDevice);
            status(h.f.fn_cusolverDnXsyevd(h.solver, h.params, plan.mode, CUBLAS_FILL_MODE_LOWER, n,
                                           plan.type, basis.ptr, n, CUDA_R_64F, energies.ptr,
                                           plan.type, work.ptr, plan.scratch, host.data(),
                                           plan.host, static_cast<int *>(info.ptr)),
                   "cuSOLVER solve");
            int code = -1;
            h.copy(&code, info.ptr, sizeof(code), cudaMemcpyDeviceToHost);
            status(code, "cuSOLVER convergence");
            h.copy(levels, energies.ptr, plan.levels, cudaMemcpyDeviceToHost);
            finite(levels, n);
            if (vectors) {
                // Also retain a host copy for a possible CPU retry of any beta.
                h.copy(vectors, basis.ptr, plan.matrix, cudaMemcpyDeviceToHost);
                finite(static_cast<double *>(vectors), plan.matrix / sizeof(double));
            }
        }
        const bool unordered = !std::is_sorted(levels, levels + n);
        require(!unordered || vectors, "unordered device spectrum");
        if (keep || unordered) {
            input.alloc(plan.matrix);
            output.alloc(plan.matrix);
        }
        if (unordered) {
            if (complex)
                reorder(plan, matrix, levels, static_cast<Z *>(vectors));
            else
                reorder(plan, matrix, levels, static_cast<double *>(vectors));
        }
        if (keep)
            weight.alloc(plan.levels * (complex ? 2 : 1));
        ++job.cuda_blocks[n];
        ++job.cuda_routines[complex ? (vectors ? "zheevd_V" : "zheevd_N")
                                    : (vectors ? "dsyevd_V" : "dsyevd_N")];
    }

    template <class T> void gibbs(const Real *weights, void *rho) {
        std::vector<T> w(n);
        for (int i = 0; i < n; ++i)
            w[i] = double(weights[i]);
        h.copy(weight.ptr, w.data(), n * sizeof(T), cudaMemcpyHostToDevice);
        if constexpr (std::is_same_v<T, double>) {
            double one = 1, zero = 0;
            auto *v = static_cast<double *>(basis.ptr);
            auto *a = static_cast<double *>(input.ptr);
            status(h.f.fn_cublasDdgmm(h.blas, CUBLAS_SIDE_RIGHT, n, n, v, n,
                                      static_cast<double *>(weight.ptr), 1, a, n),
                   "cuBLAS weights");
            status(h.f.fn_cublasDgemm_v2(h.blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, a, n, v,
                                         n, &zero, static_cast<double *>(output.ptr), n),
                   "cuBLAS density");
        } else {
            cuDoubleComplex one{1, 0}, zero{0, 0};
            auto *v = static_cast<cuDoubleComplex *>(basis.ptr);
            auto *a = static_cast<cuDoubleComplex *>(input.ptr);
            status(h.f.fn_cublasZdgmm(h.blas, CUBLAS_SIDE_RIGHT, n, n, v, n,
                                      static_cast<cuDoubleComplex *>(weight.ptr), 1, a, n),
                   "cuBLAS weights");
            status(h.f.fn_cublasZgemm_v2(h.blas, CUBLAS_OP_N, CUBLAS_OP_C, n, n, n, &one, a, n, v,
                                         n, &zero, static_cast<cuDoubleComplex *>(output.ptr), n),
                   "cuBLAS density");
        }
        h.copy(rho, output.ptr, Size(n) * n * sizeof(T), cudaMemcpyDeviceToHost);
        finite(static_cast<T *>(rho), Size(n) * n);
        ++job.cuda_routines[complex ? "zgemm_density" : "dgemm_density"];
    }

    // Upload a complete basis in bounded tiles. One packed binary64 batch
    // fits in the existing extended-precision product scratch reservation.
    void upload(const Matrix &u) {
        int width = int(std::min(Size(n), job.batch_columns));
        check(width > 0 && u.rows() == u.cols(), "invalid CUDA transition basis");
        Size batch = product(product(n, width), sizeof(Z));
        Size bytes = product(product(n, n), sizeof(Z));
        admit(r, job, plus(bytes, product(batch, 2)), true);
        basis.alloc(bytes);
        input.alloc(batch);
        output.alloc(batch);
        for (int i = 0; i < n; i += width) {
            auto part = u.middleCols(i, std::min(width, n - i)).cast<Z>().eval();
            finite(part.data(), part.size());
            h.copy(static_cast<Z *>(basis.ptr) + Size(i) * n, part.data(), part.size() * sizeof(Z),
                   cudaMemcpyHostToDevice);
        }
    }

    void transform(Matrix &v) {
        check(v.rows() == n && v.cols() <= n && Size(v.cols()) <= job.batch_columns,
              "invalid CUDA transition batch");
        auto packed = v.cast<Z>().eval();
        finite(packed.data(), packed.size());
        const Size bytes = packed.size() * sizeof(Z);
        h.copy(input.ptr, packed.data(), bytes, cudaMemcpyHostToDevice);
        cuDoubleComplex one{1, 0}, zero{0, 0};
        status(h.f.fn_cublasZgemm_v2(h.blas, CUBLAS_OP_C, CUBLAS_OP_N, n, int(v.cols()), n, &one,
                                     static_cast<cuDoubleComplex *>(basis.ptr), n,
                                     static_cast<cuDoubleComplex *>(input.ptr), n, &zero,
                                     static_cast<cuDoubleComplex *>(output.ptr), n),
               "cuBLAS transitions");
        h.copy(packed.data(), output.ptr, bytes, cudaMemcpyDeviceToHost);
        finite(packed.data(), packed.size());
        v = packed.cast<Complex>();
        ++job.cuda_routines["zgemm_transitions"];
    }
};

bool CudaBlock::solve(const NLCERequest &r, Job &job, int n, bool complex, const void *matrix,
                      double *levels, void *vectors, bool keep) {
    try {
        auto block = std::make_unique<Impl>(r, job, n, complex);
        block->diagonalize(matrix, levels, vectors, keep);
        if (keep)
            impl = std::move(block);
        return true;
    } catch (const Failure &e) {
        fallback(r, job, e);
        return false;
    }
}
bool CudaBlock::density(const Real *weights, void *output) {
    if (!impl)
        return false;
    try {
        if (impl->complex)
            impl->gibbs<Z>(weights, output);
        else
            impl->gibbs<double>(weights, output);
        return true;
    } catch (const Failure &e) {
        fallback(impl->r, impl->job, e);
        impl.reset();
        return false;
    }
}
void CudaBlock::prepare(const NLCERequest &r, Job &job, const Matrix &basis) {
    if (!cuda_selected(r, basis.rows(), true))
        return;
    try {
        auto block = std::make_unique<Impl>(r, job, int(basis.rows()), true);
        block->upload(basis);
        impl = std::move(block);
    } catch (const Failure &e) {
        fallback(r, job, e);
    }
}
bool CudaBlock::transform(Matrix &columns) {
    if (!impl)
        return false;
    try {
        impl->transform(columns);
        return true;
    } catch (const Failure &e) {
        fallback(impl->r, impl->job, e);
        impl.reset();
        return false;
    }
}
#else
struct CudaBlock::Impl {};
void cuda_plan(const NLCERequest &, Job &) {}
bool CudaBlock::solve(const NLCERequest &, Job &, int, bool, const void *, double *, void *, bool) {
    check(false, "CUDA support is disabled");
    return false;
}
bool CudaBlock::density(const Real *, void *) {
    return false;
}
void CudaBlock::prepare(const NLCERequest &, Job &, const Matrix &) {}
bool CudaBlock::transform(Matrix &) {
    return false;
}
#endif
CudaBlock::CudaBlock() = default;
CudaBlock::~CudaBlock() = default;
} // namespace nlce_detail

bool nlce_cuda_available() noexcept {
#ifdef GLC_HAVE_CUDA
    try {
        int count = 0;
        return nlce_detail::api().fn_cudaGetDeviceCount(&count) == 0 && count > 0;
    } catch (...) {
        return false;
    }
#else
    return false;
#endif
}
} // namespace glc::experimental
