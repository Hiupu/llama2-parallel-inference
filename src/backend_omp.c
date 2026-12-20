/*
 * backend_omp.c - song song hóa bằng OpenMP
 *
 * - matmul: chia các hàng của ma trận cho các luồng, cách chia lấy từ biến môi trường
 *   OMP_SCHEDULE (vd: static | dynamic,16 | guided). Không đặt -> static.
 * - attention: chia các head cho các luồng, luôn static (số head ít: 6/8/12).
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "backend.h"

static int g_nthreads = 1;
static char g_schedule[32] = "static";

const char* backend_name(void) { return "omp"; }

void backend_init(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    g_nthreads = nthreads;
    omp_set_num_threads(nthreads);

    // libgomp mặc định là dynamic,1 nếu không đặt OMP_SCHEDULE -> ép về static cho giống bản Pthreads
    const char* env = getenv("OMP_SCHEDULE");
    if (env == NULL || env[0] == '\0') {
        omp_set_schedule(omp_sched_static, 0);
    }
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    const char* name;
    switch ((int)kind & 0x7fffffff) { // bỏ cờ monotonic
        case omp_sched_static:  name = "static";  break;
        case omp_sched_dynamic: name = "dynamic"; break;
        case omp_sched_guided:  name = "guided";  break;
        default:                name = "auto";    break;
    }
    // dùng ':' thay ',' để không phá cột CSV
    if (chunk > 0) snprintf(g_schedule, sizeof(g_schedule), "%s:%d", name, chunk);
    else snprintf(g_schedule, sizeof(g_schedule), "%s", name);

    // khởi tạo sẵn nhóm luồng để không tính thời gian tạo luồng vào phần đo
    #pragma omp parallel
    { }
}

void backend_free(void) {}

int backend_nthreads(void) { return g_nthreads; }

const char* backend_schedule(void) { return g_schedule; }

void backend_matmul(float* xout, const float* x, const float* w, int n, int d) {
    int i;
    #pragma omp parallel for schedule(runtime)
    for (i = 0; i < d; i++) {
        xout[i] = dot_row(w + (size_t)i * n, x, n);
    }
}

void backend_matmul_batch(const float* x, int columns,
                          const MatmulProjection* projections, int count) {
    for (int i = 0; i < count; i++) {
        const MatmulProjection* projection = &projections[i];
        backend_matmul(projection->xout, x, projection->weights, columns, projection->rows);
    }
}

void backend_attention(const AttnArgs* a) {
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < a->n_heads; h++) {
        attention_head(a, h);
    }
}
