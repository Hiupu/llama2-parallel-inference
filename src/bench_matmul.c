/* Measure the existing Pthreads matrix-vector multiply in isolation. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "backend.h"

static int read_int(const char* text, int min, int max) {
    char* end;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < min || value > max) {
        fprintf(stderr, "Expected an integer in [%d, %d], got '%s'.\n", min, max, text);
        exit(EXIT_FAILURE);
    }
    return (int)value;
}

static DWORD_PTR first_cpu(DWORD_PTR mask) {
    return mask & (0 - mask);
}

static DWORD_PTR select_cpus(int threads, int* cores) {
    HANDLE process = GetCurrentProcess();
    DWORD_PTR process_mask, system_mask;
    if (!GetProcessAffinityMask(process, &process_mask, &system_mask)) return 0;

    DWORD bytes = 0;
    if (GetLogicalProcessorInformation(NULL, &bytes) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) return 0;
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION* info = malloc(bytes);
    if (info == NULL) return 0;
    if (!GetLogicalProcessorInformation(info, &bytes)) {
        free(info);
        return 0;
    }

    DWORD_PTR primary = 0;
    size_t entries = bytes / sizeof(*info);
    for (size_t i = 0; i < entries; i++) {
        if (info[i].Relationship == RelationProcessorCore) {
            primary |= first_cpu(info[i].ProcessorMask & process_mask);
        }
    }
    free(info);

    /* Fill distinct physical cores first, then add sibling logical CPUs. */
    DWORD_PTR selected = 0;
    DWORD_PTR siblings = process_mask & ~primary;
    *cores = 0;
    for (int i = 0; i < threads; i++) {
        DWORD_PTR cpu;
        if (primary) {
            cpu = first_cpu(primary);
            primary &= ~cpu;
            (*cores)++;
        } else {
            cpu = first_cpu(siblings);
            siblings &= ~cpu;
        }
        if (!cpu) return 0;
        selected |= cpu;
    }
    return SetProcessAffinityMask(process, selected) ? selected : 0;
}

static double measure_calls(const MatmulProjection* projection, const float* x,
                            int columns, int calls, double ticks_per_us) {
    LARGE_INTEGER start, end;
    QueryPerformanceCounter(&start);
    for (int i = 0; i < calls; i++) {
        backend_matmul(projection->xout, x, projection->weights, columns, projection->rows);
    }
    QueryPerformanceCounter(&end);
    return (end.QuadPart - start.QuadPart) / ticks_per_us;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: bench_matmul ROWS COLUMNS THREADS SAMPLE_MS\n");
        return EXIT_FAILURE;
    }
    int rows = read_int(argv[1], 1, 262144);
    int columns = read_int(argv[2], 1, 8192);
    int threads = read_int(argv[3], 1, 64);
    int sample_ms = read_int(argv[4], 30, 2000);
    size_t elements = (size_t)rows * columns;
    if (rows < threads || elements > 64u * 1024 * 1024) {
        fprintf(stderr, "Need at least one row per thread and at most 256 MiB of weights.\n");
        return EXIT_FAILURE;
    }

    int cores;
    DWORD_PTR affinity = select_cpus(threads, &cores);
    LARGE_INTEGER frequency;
    if (!affinity || !QueryPerformanceFrequency(&frequency)) {
        fprintf(stderr, "Could not set CPU affinity or start the performance counter.\n");
        return EXIT_FAILURE;
    }
    double ticks_per_us = frequency.QuadPart / 1000000.0;

    float* weights = malloc(elements * sizeof(*weights));
    float* x = malloc((size_t)columns * sizeof(*x));
    float* result = malloc((size_t)rows * sizeof(*result));
    float* reference = malloc((size_t)rows * sizeof(*reference));
    if (!weights || !x || !result || !reference) {
        fprintf(stderr, "Could not allocate matmul buffers.\n");
        free(reference);
        free(result);
        free(x);
        free(weights);
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < elements; i++) {
        weights[i] = ((int)((i * 13 + 7) % 127) - 63) / 64.0f;
    }
    for (int i = 0; i < columns; i++) {
        x[i] = ((i * 17 + 3) % 61 - 30) / 32.0f;
    }
    backend_init(1);
    backend_matmul(reference, x, weights, columns, rows);
    backend_free();
    backend_init(threads);

    const MatmulProjection projection = {result, weights, rows};
    int warm_calls = 1;
    double warm_us = measure_calls(&projection, x, columns, warm_calls, ticks_per_us);
    while (warm_us < 25000 && warm_calls < 1048576) {
        warm_calls *= 2;
        warm_us = measure_calls(&projection, x, columns, warm_calls, ticks_per_us);
    }
    double estimated_calls = sample_ms * 1000.0 * warm_calls / fmax(warm_us, 1);
    int calls = (int)fmin(fmax(ceil(estimated_calls), 1), 2097152);
    double elapsed_us = measure_calls(&projection, x, columns, calls, ticks_per_us);
    backend_free();

    int matches = memcmp(reference, result, (size_t)rows * sizeof(*result)) == 0;
    if (matches && elapsed_us > 0) {
        printf("%d,%.3f,%.6f,0x%" PRIxPTR ",%d,true\n",
               calls, elapsed_us, elapsed_us / calls, (uintptr_t)affinity, cores);
    } else {
        fprintf(stderr, "Invalid timing or output differs from the single-thread result.\n");
    }
    free(reference);
    free(result);
    free(x);
    free(weights);
    return matches && elapsed_us > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
