/*
 * backend.h - giao diện chung cho các bản suy luận CPU và CUDA
 *
 * Hai phần tốn thời gian nhất của forward() được tách ra cho backend:
 *   - matmul (chiếm phần lớn thời gian)
 *   - multi-head attention
 * Các bản CPU dùng chung dot_row và attention_head. CUDA dùng tích vô hướng
 * FP32 trên GPU với phép cộng theo warp và giữ attention trên CPU.
 *
 * Code tính toán lấy từ run.c của llama2.c (Andrej Karpathy, MIT License).
 */
#ifndef BACKEND_H
#define BACKEND_H

#include <math.h>
#include <string.h>
#include <stddef.h>

typedef struct {
    float* xout;
    const float* weights;
    int rows;
} MatmulProjection;

typedef struct {
    float* xb;                // output (dim,)
    const float* q;           // query (dim,)
    const float* key_cache;   // key cache của layer hiện tại (seq_len, kv_dim)
    const float* value_cache; // value cache của layer hiện tại (seq_len, kv_dim)
    float* att;               // buffer điểm attention (n_heads, seq_len)
    int pos;
    int n_heads;
    int head_size;
    int kv_dim;
    int kv_mul;
    int seq_len;
} AttnArgs;

// ---------------------------------------------------------------------------
// Kernel dùng chung

static inline void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

static inline float dot_row(const float* w_row, const float* x, int n) {
    float val = 0.0f;
    for (int j = 0; j < n; j++) {
        val += w_row[j] * x[j];
    }
    return val;
}

// W (d,n) @ x (n,) -> xout (d,), chỉ tính các hàng [i0, i1)
static inline void matmul_rows(float* xout, const float* x, const float* w, int n, int i0, int i1) {
    for (int i = i0; i < i1; i++) {
        xout[i] = dot_row(w + (size_t)i * n, x, n);
    }
}

// attention cho 1 head h
static inline void attention_head(const AttnArgs* a, int h) {
    int head_size = a->head_size;
    int kv_off = (h / a->kv_mul) * head_size;
    // get the query vector for this head
    const float* q = a->q + h * head_size;
    // attention scores for this head
    float* att = a->att + (size_t)h * a->seq_len;
    // iterate over all timesteps, including the current one
    for (int t = 0; t <= a->pos; t++) {
        // get the key vector for this head and at this timestep
        const float* k = a->key_cache + (size_t)t * a->kv_dim + kv_off;
        // calculate the attention score as the dot product of q and k
        float score = 0.0f;
        for (int i = 0; i < head_size; i++) {
            score += q[i] * k[i];
        }
        score /= sqrtf(head_size);
        // save the score to the attention buffer
        att[t] = score;
    }

    // softmax the scores to get attention weights, from 0..pos inclusively
    softmax(att, a->pos + 1);

    // weighted sum of the values, store back into xb
    float* xb = a->xb + h * head_size;
    memset(xb, 0, head_size * sizeof(float));
    for (int t = 0; t <= a->pos; t++) {
        // get the value vector for this head and at this timestep
        const float* v = a->value_cache + (size_t)t * a->kv_dim + kv_off;
        // get the attention weight for this timestep
        float w = att[t];
        // accumulate the weighted value into xb
        for (int i = 0; i < head_size; i++) {
            xb[i] += w * v[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Mỗi backend cài đặt các hàm sau

const char* backend_name(void);       // "seq" | "omp" | "pthread" | "cuda"
void backend_init(int nthreads);      // khởi tạo trước khi nạp mô hình
void backend_free(void);
int backend_nthreads(void);
const char* backend_schedule(void);   // cách chia việc, ghi vào CSV
void backend_matmul(float* xout, const float* x, const float* w, int n, int d);
// Các phép chiếu dùng chung x và ghi vào các vùng đích độc lập.
void backend_matmul_batch(const float* x, int columns,
                          const MatmulProjection* projections, int count);
void backend_attention(const AttnArgs* a);

#ifdef LLAMA_CUDA
void backend_load_weights(const float* weights, size_t bytes,
                          size_t max_columns, size_t max_rows);
#endif

#endif
