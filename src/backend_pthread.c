/*
 * Pthreads worker pool. One publication releases all workers and the caller
 * waits for completion only after processing its share of the work.
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sched.h>
#endif
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include "backend.h"

#define SPIN_COUNT 128
#define MIN_ATTENTION_WORK_PER_THREAD 16384

#ifdef _WIN32
_Static_assert(sizeof(atomic_uint) == sizeof(unsigned int), "WaitOnAddress size");
#endif

// Spurious wakeups are allowed. Acquire the published state before using it.
static unsigned int wait_for_change(atomic_uint* address, unsigned int previous) {
    unsigned int observed;
    unsigned int spins = 0;
    while ((observed = atomic_load_explicit(address, memory_order_acquire)) == previous) {
        if (spins < SPIN_COUNT) {
            ++spins;
            __builtin_ia32_pause();
        } else {
#ifdef _WIN32
            WaitOnAddress(address, &previous, sizeof(previous), INFINITE);
#else
            sched_yield();
#endif
        }
    }
    return observed;
}

typedef enum { JOB_MATMUL, JOB_ATTENTION, JOB_QUIT } JobType;

typedef struct {
    JobType type;
    const float* x;
    int columns;
    const MatmulProjection* projections;
    int projection_count;
    size_t total_rows;
    const AttnArgs* attn;
} Job;

typedef struct {
    int id;
    pthread_t thread;
} Worker;

static int g_nthreads = 1;
static Worker* g_workers;
static Job g_job;
static atomic_uint g_generation;
static atomic_uint g_pending;

static void split_range(int total, int id, int* lo, int* hi) {
    *lo = (int)((long long)total * id / g_nthreads);
    *hi = (int)((long long)total * (id + 1) / g_nthreads);
}

static void do_job(int id) {
    int lo, hi;
    if (g_job.type == JOB_MATMUL) {
        // Divide the concatenated output rows without copying weight matrices.
        size_t first = g_job.total_rows * (size_t)id / (size_t)g_nthreads;
        size_t last = g_job.total_rows * (size_t)(id + 1) / (size_t)g_nthreads;
        size_t offset = 0;
        for (int i = 0; i < g_job.projection_count && offset < last; i++) {
            const MatmulProjection* part = &g_job.projections[i];
            size_t end = offset + (size_t)part->rows;
            if (first < end) {
                int lo_row = first > offset ? (int)(first - offset) : 0;
                int hi_row = last < end ? (int)(last - offset) : part->rows;
                matmul_rows(part->xout, g_job.x, part->weights, g_job.columns, lo_row, hi_row);
            }
            offset = end;
        }
    } else {
        split_range(g_job.attn->n_heads, id, &lo, &hi);
        for (int h = lo; h < hi; h++) {
            attention_head(g_job.attn, h);
        }
    }
}

static void* worker_main(void* arg) {
    const Worker* worker = arg;
    unsigned int generation = 0;
    for (;;) {
        generation = wait_for_change(&g_generation, generation);
        if (g_job.type == JOB_QUIT) break;
        do_job(worker->id);

        // The last completion publishes output from all workers to the caller.
        if (atomic_fetch_sub_explicit(&g_pending, 1, memory_order_acq_rel) == 1) {
#ifdef _WIN32
            WakeByAddressSingle(&g_pending);
#endif
        }
    }
    return NULL;
}

static void publish_job(void) {
    // Only the caller publishes work. Each job finishes before the next one.
    unsigned int generation = atomic_load_explicit(&g_generation, memory_order_relaxed);
    atomic_store_explicit(&g_generation, generation + 1, memory_order_release);
#ifdef _WIN32
    WakeByAddressAll(&g_generation);
#endif
}

static void run_job(void) {
    atomic_store_explicit(&g_pending, (unsigned int)(g_nthreads - 1), memory_order_relaxed);
    publish_job();
    do_job(0);
    unsigned int pending = atomic_load_explicit(&g_pending, memory_order_acquire);
    while (pending) {
        pending = wait_for_change(&g_pending, pending);
    }
}

const char* backend_name(void) { return "pthread"; }

void backend_init(int nthreads) {
    g_nthreads = nthreads > 0 ? nthreads : 1;
    if (g_nthreads == 1) return;

    atomic_init(&g_generation, 0);
    atomic_init(&g_pending, 0);
    g_workers = calloc((size_t)(g_nthreads - 1), sizeof(*g_workers));
    if (g_workers == NULL) {
        fprintf(stderr, "Worker allocation failed\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < g_nthreads - 1; i++) {
        g_workers[i].id = i + 1;
        if (pthread_create(&g_workers[i].thread, NULL, worker_main, &g_workers[i]) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            exit(EXIT_FAILURE);
        }
    }
}

void backend_free(void) {
    if (g_workers == NULL) return;
    g_job.type = JOB_QUIT;
    publish_job();
    for (int i = 0; i < g_nthreads - 1; i++) {
        pthread_join(g_workers[i].thread, NULL);
    }
    free(g_workers);
    g_workers = NULL;
}

int backend_nthreads(void) { return g_nthreads; }

const char* backend_schedule(void) { return "static"; }

void backend_matmul_batch(const float* x, int columns,
                          const MatmulProjection* projections, int count) {
    size_t total_rows = 0;
    for (int i = 0; i < count; i++) {
        total_rows += (size_t)projections[i].rows;
    }
    if (g_nthreads == 1 || total_rows < (size_t)g_nthreads) {
        for (int i = 0; i < count; i++) {
            const MatmulProjection* part = &projections[i];
            matmul_rows(part->xout, x, part->weights, columns, 0, part->rows);
        }
        return;
    }

    g_job = (Job){
        .type = JOB_MATMUL, .x = x, .columns = columns,
        .projections = projections, .projection_count = count, .total_rows = total_rows,
    };
    run_job();
}

void backend_matmul(float* xout, const float* x, const float* w, int n, int d) {
    const MatmulProjection projection = {xout, w, d};
    backend_matmul_batch(x, n, &projection, 1);
}

void backend_attention(const AttnArgs* a) {
    // The score and value loops each do roughly this much work per head.
    size_t work = 2 * (size_t)a->n_heads * a->head_size * ((size_t)a->pos + 1);
    if (g_nthreads == 1 ||
        work / (size_t)g_nthreads < MIN_ATTENTION_WORK_PER_THREAD) {
        for (int h = 0; h < a->n_heads; h++) {
            attention_head(a, h);
        }
        return;
    }

    g_job = (Job){.type = JOB_ATTENTION, .attn = a};
    run_job();
}
