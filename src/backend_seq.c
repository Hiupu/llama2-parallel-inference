/*
 * backend_seq.c - phiên bản tuần tự (mốc để tính Speedup)
 */
#include "backend.h"

const char* backend_name(void) { return "seq"; }

void backend_init(int nthreads) { (void)nthreads; }

void backend_free(void) {}

int backend_nthreads(void) { return 1; }

const char* backend_schedule(void) { return "-"; }

void backend_matmul(float* xout, const float* x, const float* w, int n, int d) {
    matmul_rows(xout, x, w, n, 0, d);
}

void backend_matmul_batch(const float* x, int columns,
                          const MatmulProjection* projections, int count) {
    for (int i = 0; i < count; i++) {
        const MatmulProjection* projection = &projections[i];
        backend_matmul(projection->xout, x, projection->weights, columns, projection->rows);
    }
}

void backend_attention(const AttnArgs* a) {
    for (int h = 0; h < a->n_heads; h++) {
        attention_head(a, h);
    }
}
