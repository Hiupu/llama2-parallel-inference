/*
 * CUDA backend for 64-bit Windows. The NVIDIA driver JIT-compiles the
 * embedded PTX. Model weights stay on the device across forward passes.
 */
#include "backend.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;

#define CUDA_FUNCTIONS(X) \
    X(Init, "cuInit", (unsigned int)) \
    X(GetErrorString, "cuGetErrorString", (CUresult, const char**)) \
    X(DeviceGet, "cuDeviceGet", (CUdevice*, int)) \
    X(DeviceGetName, "cuDeviceGetName", (char*, int, CUdevice)) \
    X(CtxCreate, "cuCtxCreate_v2", (CUcontext*, unsigned int, CUdevice)) \
    X(CtxDestroy, "cuCtxDestroy_v2", (CUcontext)) \
    X(ModuleLoadDataEx, "cuModuleLoadDataEx", (CUmodule*, const void*, unsigned int, int*, void**)) \
    X(ModuleGetFunction, "cuModuleGetFunction", (CUfunction*, CUmodule, const char*)) \
    X(MemAlloc, "cuMemAlloc_v2", (CUdeviceptr*, size_t)) \
    X(MemAllocHost, "cuMemAllocHost_v2", (void**, size_t)) \
    X(MemFreeHost, "cuMemFreeHost", (void*)) \
    X(MemcpyHtoD, "cuMemcpyHtoD_v2", (CUdeviceptr, const void*, size_t)) \
    X(MemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", (CUdeviceptr, const void*, size_t, CUstream)) \
    X(MemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", (void*, CUdeviceptr, size_t, CUstream)) \
    X(StreamCreate, "cuStreamCreate", (CUstream*, unsigned int)) \
    X(StreamSynchronize, "cuStreamSynchronize", (CUstream)) \
    X(LaunchKernel, "cuLaunchKernel", (CUfunction, unsigned int, unsigned int, unsigned int, \
                                   unsigned int, unsigned int, unsigned int, unsigned int, \
                                   CUstream, void**, void**))

static struct {
#define DECLARE(name, symbol, args) CUresult (WINAPI *name) args;
    CUDA_FUNCTIONS(DECLARE)
#undef DECLARE
} api;

enum {
    WARP_SIZE = 32,
    WARPS_PER_BLOCK = 4,
    BLOCK_SIZE = WARP_SIZE * WARPS_PER_BLOCK,
    MAX_PROJECTIONS = 3,
    CU_CTX_SCHED_BLOCKING_SYNC = 4,
    CU_JIT_ERROR_LOG_BUFFER = 5,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
};

__asm__(".section .rdata,\"dr\"\n"
        "llama_cuda_matvec_ptx:\n"
        ".incbin \"cuda_matvec.ptx\"\n"
        ".byte 0\n"
        ".text\n");
extern const char llama_cuda_matvec_ptx[];

static struct {
    HMODULE driver;
    CUcontext context;
    CUstream stream;
    CUfunction matvec;
    uintptr_t host_weights;
    size_t weight_bytes;
    size_t max_columns;
    size_t max_rows;
    CUdeviceptr weights;
    CUdeviceptr input;
    CUdeviceptr output;
    void* host_input;
    void* host_output;
} gpu;

static void cuda_check(CUresult result, const char* operation) {
    if (result == 0) return;
    const char* message = NULL;
    api.GetErrorString(result, &message);
    fprintf(stderr, "[cuda] %s failed (%d): %s\n", operation, result,
            message ? message : "unknown driver error");
    exit(EXIT_FAILURE);
}

#define CUDA(call) cuda_check(api.call, #call)

const char* backend_name(void) { return "cuda"; }
int backend_nthreads(void) { return 1; } // host thread, distinct from the GPU launch size
const char* backend_schedule(void) { return "warp-per-row"; }

void backend_init(int nthreads) {
    (void)nthreads;
    gpu.driver = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!gpu.driver) {
        fprintf(stderr, "[cuda] NVIDIA driver nvcuda.dll unavailable (Win32 error %lu)\n",
                (unsigned long)GetLastError());
        exit(EXIT_FAILURE);
    }
#define LOAD(name, symbol, args) do {                                           \
    FARPROC entry = GetProcAddress(gpu.driver, symbol);                          \
    if (!entry) {                                                               \
        fprintf(stderr, "[cuda] missing driver entry point %s\n", symbol);       \
        exit(EXIT_FAILURE);                                                     \
    }                                                                           \
    _Static_assert(sizeof(api.name) == sizeof(entry), "driver ABI");             \
    memcpy(&api.name, &entry, sizeof(entry));                                    \
} while (0);
    CUDA_FUNCTIONS(LOAD)
#undef LOAD

    CUDA(Init(0));
    CUdevice device;
    char device_name[128];
    CUDA(DeviceGet(&device, 0));
    CUDA(DeviceGetName(device_name, sizeof(device_name), device));
    CUDA(CtxCreate(&gpu.context, CU_CTX_SCHED_BLOCKING_SYNC, device));

    CUmodule module;
    char log[2048] = {0};
    int options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* values[] = {log, (void*)(uintptr_t)sizeof(log)};
    CUresult status = api.ModuleLoadDataEx(&module, llama_cuda_matvec_ptx, 2, options, values);
    if (status && log[0]) fprintf(stderr, "[cuda] PTX JIT: %.*s\n", (int)sizeof(log), log);
    cuda_check(status, "cuModuleLoadDataEx");
    CUDA(ModuleGetFunction(&gpu.matvec, module, "matvec"));
    CUDA(StreamCreate(&gpu.stream, 0));
    fprintf(stderr, "[cuda] Device 0: %s\n", device_name);
}

void backend_load_weights(const float* weights, size_t bytes,
                          size_t max_columns, size_t max_rows) {
    if (!bytes || !max_columns || !max_rows ||
        max_rows > UINT32_MAX / WARP_SIZE || max_columns > INT32_MAX) {
        fprintf(stderr, "[cuda] unsupported checkpoint dimensions\n");
        exit(EXIT_FAILURE);
    }
    gpu.host_weights = (uintptr_t)weights;
    gpu.weight_bytes = bytes;
    gpu.max_columns = max_columns;
    gpu.max_rows = max_rows;
    CUDA(MemAlloc(&gpu.weights, bytes));
    CUDA(MemAlloc(&gpu.input, max_columns * sizeof(float)));
    CUDA(MemAlloc(&gpu.output, max_rows * sizeof(float)));
    CUDA(MemAllocHost(&gpu.host_input, max_columns * sizeof(float)));
    CUDA(MemAllocHost(&gpu.host_output, max_rows * sizeof(float)));
    CUDA(MemcpyHtoD(gpu.weights, weights, bytes));
}

void backend_free(void) {
    api.MemFreeHost(gpu.host_input);
    api.MemFreeHost(gpu.host_output);
    // The context owns the stream, module and device allocations.
    api.CtxDestroy(gpu.context);
    FreeLibrary(gpu.driver);
}

void backend_matmul_batch(const float* x, int columns,
                          const MatmulProjection* projections, int count) {
    if (count == 0) return;
    if (count < 0 || count > MAX_PROJECTIONS || columns <= 0 ||
        (size_t)columns > gpu.max_columns) {
        fprintf(stderr, "[cuda] invalid projection batch\n");
        exit(EXIT_FAILURE);
    }

    CUdeviceptr weights[MAX_PROJECTIONS] = {0};
    uint32_t rows[MAX_PROJECTIONS] = {0};
    size_t total_rows = 0;
    const size_t input_bytes = (size_t)columns * sizeof(float);
    for (int i = 0; i < count; ++i) {
        const MatmulProjection* p = &projections[i];
        const uintptr_t address = (uintptr_t)p->weights;
        const size_t offset = address - gpu.host_weights;
        if (p->rows <= 0 || address < gpu.host_weights || offset >= gpu.weight_bytes ||
            (size_t)p->rows > (gpu.weight_bytes - offset) / input_bytes ||
            (size_t)p->rows > gpu.max_rows - total_rows) {
            fprintf(stderr, "[cuda] projection outside the uploaded model or buffer\n");
            exit(EXIT_FAILURE);
        }
        weights[i] = gpu.weights + offset;
        rows[i] = (uint32_t)p->rows;
        total_rows += rows[i];
    }

    uint32_t n = (uint32_t)columns;
    uint32_t d = (uint32_t)total_rows;
    void* params[] = {&gpu.input, &gpu.output, &weights[0], &weights[1], &weights[2],
                      &n, &rows[0], &rows[1], &d};
    const unsigned int blocks = (d + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    memcpy(gpu.host_input, x, input_bytes);
    CUDA(MemcpyHtoDAsync(gpu.input, gpu.host_input, input_bytes, gpu.stream));
    CUDA(LaunchKernel(gpu.matvec, blocks, 1, 1, BLOCK_SIZE, 1, 1, 0, gpu.stream, params, NULL));
    CUDA(MemcpyDtoHAsync(gpu.host_output, gpu.output, total_rows * sizeof(float), gpu.stream));
    CUDA(StreamSynchronize(gpu.stream));

    const float* output = gpu.host_output;
    for (int i = 0; i < count; ++i) {
        memcpy(projections[i].xout, output, (size_t)rows[i] * sizeof(float));
        output += rows[i];
    }
}

void backend_matmul(float* xout, const float* x, const float* w, int n, int d) {
    const MatmulProjection projection = {xout, w, d};
    backend_matmul_batch(x, n, &projection, 1);
}

void backend_attention(const AttnArgs* a) {
    for (int h = 0; h < a->n_heads; ++h) {
        attention_head(a, h);
    }
}
