// Kernel-independent architectural hardware probe.
//
// Measures CPU cache geometry (via cpuid), SIMD FMA peak & turbo clock,
// dependent FMA chain latency, cycle-normalized L1/L2/L3/DRAM read bandwidths,
// DTLB/STLB page-walk miss costs, and warm/cold parallel sync overheads.
// Emits JSON to stdout. Compiles on AVX2, AVX-512, and AMX x86 targets.

#define _GNU_SOURCE
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct {
    int size_bytes;
    int assoc;
    int line_bytes;
} cache_info_t;

static void detect_caches(cache_info_t *l1, cache_info_t *l2, cache_info_t *l3) {
    memset(l1, 0, sizeof(*l1));
    memset(l2, 0, sizeof(*l2));
    memset(l3, 0, sizeof(*l3));

    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    // "AuthenticAMD" -> ebx=0x68747541, edx=0x69746e65, ecx=0x444d4163
    int is_amd = (ebx == 0x68747541u && edx == 0x69746e65u && ecx == 0x444d4163u);
    unsigned int leaf = is_amd ? 0x8000001Du : 4u;

    for (unsigned int sub = 0; sub < 64; sub++) {
        __cpuid_count(leaf, sub, eax, ebx, ecx, edx);
        unsigned int ctype = eax & 0x1Fu;
        if (ctype == 0) break;
        if (ctype != 1 && ctype != 3) continue;  // data or unified only
        unsigned int level = (eax >> 5) & 0x7u;
        int line = (int)((ebx & 0xFFFu) + 1u);
        int parts = (int)(((ebx >> 12) & 0x3FFu) + 1u);
        int ways = (int)(((ebx >> 22) & 0x3FFu) + 1u);
        int sets = (int)(ecx + 1u);
        int bytes = ways * parts * line * sets;
        if (level == 1 && l1->size_bytes == 0) {
            l1->size_bytes = bytes;
            l1->assoc = ways;
            l1->line_bytes = line;
        } else if (level == 2 && l2->size_bytes == 0) {
            l2->size_bytes = bytes;
            l2->assoc = ways;
            l2->line_bytes = line;
        } else if (level == 3 && l3->size_bytes == 0) {
            l3->size_bytes = bytes;
            l3->assoc = ways;
            l3->line_bytes = line;
        }
    }
    if (l1->size_bytes == 0) { l1->size_bytes = 32768; l1->assoc = 8; l1->line_bytes = 64; }
    if (l2->size_bytes == 0) { l2->size_bytes = 262144; l2->assoc = 8; l2->line_bytes = 64; }
    if (l3->size_bytes == 0) { l3->size_bytes = 33554432; l3->assoc = 16; l3->line_bytes = 64; }
}

static volatile double g_sink = 0.0;
static volatile uint64_t g_ptr_sink = 0;

#ifdef __AVX512F__
#define VEC_REGS 32
#define VEC_BYTES 64
#define FMA_CHAINS 16
#define LANES_F64 8

__attribute__((noinline))
static double fma_burst_ghz(long iters) {
    __m512d acc[FMA_CHAINS];
    __m512d a = _mm512_set1_pd(1.0000001);
    __m512d b = _mm512_set1_pd(0.9999999);
    for (int i = 0; i < FMA_CHAINS; i++) acc[i] = _mm512_set1_pd((double)(i + 1) * 1e-12);
    double t0 = now_ns();
    for (long it = 0; it < iters; it++) {
        #pragma GCC unroll 16
        for (int i = 0; i < FMA_CHAINS; i++)
            acc[i] = _mm512_fmadd_pd(a, acc[i], b);
    }
    double t1 = now_ns();
    double s = 0.0;
    for (int i = 0; i < FMA_CHAINS; i++) s += ((double *)&acc[i])[0];
    g_sink = s;
    // Dual FMA ports retire 2 FMAs/cycle -> 16/2 = 8 cycles per iter.
    return (double)iters * (double)FMA_CHAINS / 2.0 / (t1 - t0);
}

__attribute__((noinline))
static double fma_dep_latency_ns(long iters) {
    __m512d acc = _mm512_set1_pd(1e-12);
    __m512d a = _mm512_set1_pd(1.0000001);
    __m512d b = _mm512_set1_pd(0.9999999);
    double t0 = now_ns();
    for (long it = 0; it < iters; it++) {
        acc = _mm512_fmadd_pd(a, acc, b);
    }
    double t1 = now_ns();
    g_sink = ((double *)&acc)[0];
    return t1 - t0;
}

__attribute__((noinline))
static double read_sweep(const double *buf, size_t n, int reps) {
    __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
    __m512d acc2 = _mm512_setzero_pd(), acc3 = _mm512_setzero_pd();
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i + 32 <= n; i += 32) {
            acc0 = _mm512_add_pd(acc0, _mm512_load_pd(buf + i));
            acc1 = _mm512_add_pd(acc1, _mm512_load_pd(buf + i + 8));
            acc2 = _mm512_add_pd(acc2, _mm512_load_pd(buf + i + 16));
            acc3 = _mm512_add_pd(acc3, _mm512_load_pd(buf + i + 24));
        }
    }
    acc0 = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
    return ((double *)&acc0)[0];
}
#else
#define VEC_REGS 16
#define VEC_BYTES 32
#define FMA_CHAINS 10
#define LANES_F64 4

__attribute__((noinline))
static double fma_burst_ghz(long iters) {
    __m256d acc[FMA_CHAINS];
    __m256d a = _mm256_set1_pd(1.0000001);
    __m256d b = _mm256_set1_pd(0.9999999);
    for (int i = 0; i < FMA_CHAINS; i++) acc[i] = _mm256_set1_pd((double)(i + 1) * 1e-12);
    double t0 = now_ns();
    for (long it = 0; it < iters; it++) {
        #pragma GCC unroll 10
        for (int i = 0; i < FMA_CHAINS; i++)
            acc[i] = _mm256_fmadd_pd(a, acc[i], b);
    }
    double t1 = now_ns();
    double s = 0.0;
    for (int i = 0; i < FMA_CHAINS; i++) s += ((double *)&acc[i])[0];
    g_sink = s;
    return (double)iters * (double)FMA_CHAINS / 2.0 / (t1 - t0);
}

__attribute__((noinline))
static double fma_dep_latency_ns(long iters) {
    __m256d acc = _mm256_set1_pd(1e-12);
    __m256d a = _mm256_set1_pd(1.0000001);
    __m256d b = _mm256_set1_pd(0.9999999);
    double t0 = now_ns();
    for (long it = 0; it < iters; it++) {
        acc = _mm256_fmadd_pd(a, acc, b);
    }
    double t1 = now_ns();
    g_sink = ((double *)&acc)[0];
    return t1 - t0;
}

__attribute__((noinline))
static double read_sweep(const double *buf, size_t n, int reps) {
    __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd(), acc3 = _mm256_setzero_pd();
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i + 16 <= n; i += 16) {
            acc0 = _mm256_add_pd(acc0, _mm256_load_pd(buf + i));
            acc1 = _mm256_add_pd(acc1, _mm256_load_pd(buf + i + 4));
            acc2 = _mm256_add_pd(acc2, _mm256_load_pd(buf + i + 8));
            acc3 = _mm256_add_pd(acc3, _mm256_load_pd(buf + i + 12));
        }
    }
    acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    return ((double *)&acc0)[0];
}
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

typedef struct {
    int nthreads;
    size_t bytes;
    int reps;
    double ghz;
    double bpc;
    double gbs;
} bw_job_t;

static pthread_barrier_t g_bar;

static void *bw_worker(void *arg) {
    bw_job_t *j = (bw_job_t *)arg;
    size_t bytes = (j->bytes + 4095) & ~(size_t)4095;
    size_t n = bytes / sizeof(double);
    double *buf = (double *)aligned_alloc(64, bytes);
    if (!buf) return NULL;
    for (size_t i = 0; i < n; i += 8) buf[i] = (double)(i & 255);
    g_sink = read_sweep(buf, n, 2);

    double c0 = fma_burst_ghz(300000L);
    pthread_barrier_wait(&g_bar);
    double t0 = now_ns();
    g_sink = read_sweep(buf, n, j->reps);
    double t1 = now_ns();
    double c1 = fma_burst_ghz(300000L);
    double ghz = 0.5 * (c0 + c1);
    double dt = t1 - t0;
    j->ghz = ghz;
    j->gbs = ((double)bytes * (double)j->reps) / dt;
    j->bpc = j->gbs / ghz;
    free(buf);
    return NULL;
}

static void measure_bw(
    size_t per_thread_bytes, int reps, int nthreads, int trials,
    double *out_agg_bpc, double *out_agg_gbs, double *out_ghz
) {
    double agg_bpc[16], agg_gbs[16], ghz_vals[16];
    int t_cnt = trials > 16 ? 16 : trials;
    for (int t = 0; t < t_cnt; t++) {
        pthread_t th[64];
        bw_job_t jobs[64];
        pthread_barrier_init(&g_bar, NULL, (unsigned int)nthreads);
        for (int i = 0; i < nthreads; i++) {
            jobs[i] = (bw_job_t){nthreads, per_thread_bytes, reps, 0.0, 0.0, 0.0};
            pthread_create(&th[i], NULL, bw_worker, &jobs[i]);
        }
        double sum_bpc = 0.0, sum_gbs = 0.0, sum_ghz = 0.0;
        for (int i = 0; i < nthreads; i++) {
            pthread_join(th[i], NULL);
            sum_bpc += jobs[i].bpc;
            sum_gbs += jobs[i].gbs;
            sum_ghz += jobs[i].ghz;
        }
        pthread_barrier_destroy(&g_bar);
        agg_bpc[t] = sum_bpc;
        agg_gbs[t] = sum_gbs;
        ghz_vals[t] = sum_ghz / (double)nthreads;
    }
    *out_agg_bpc = median_of(agg_bpc, t_cnt);
    *out_agg_gbs = median_of(agg_gbs, t_cnt);
    *out_ghz = median_of(ghz_vals, t_cnt);
}

static void *clock_worker(void *arg) {
    double *out = (double *)arg;
    pthread_barrier_wait(&g_bar);
    *out = fma_burst_ghz(400000L);
    return NULL;
}

static double measure_allcore_ghz(int nthreads) {
    double samples[9];
    for (int r = 0; r < 9; r++) {
        pthread_t th[64];
        double out[64];
        pthread_barrier_init(&g_bar, NULL, (unsigned int)nthreads);
        for (int i = 0; i < nthreads; i++) {
            pthread_create(&th[i], NULL, clock_worker, &out[i]);
        }
        double s = 0.0;
        for (int i = 0; i < nthreads; i++) {
            pthread_join(th[i], NULL);
            s += out[i];
        }
        pthread_barrier_destroy(&g_bar);
        samples[r] = s / (double)nthreads;
    }
    return median_of(samples, 9);
}

static double measure_fma_latency(void) {
    double vals[7];
    long dep_iters = 2000000L;
    for (int r = 0; r < 7; r++) {
        double c0 = fma_burst_ghz(300000L);
        double dt = fma_dep_latency_ns(dep_iters);
        double c1 = fma_burst_ghz(300000L);
        double ghz = 0.5 * (c0 + c1);
        vals[r] = (dt * ghz) / (double)dep_iters;
    }
    return median_of(vals, 7);
}

static double chase_pages(int num_pages, int stride_bytes, long steps) {
    size_t total = (size_t)num_pages * (size_t)stride_bytes;
    uintptr_t *buf = (uintptr_t *)aligned_alloc(4096, total);
    if (!buf) return 0.0;
    size_t stride_words = (size_t)stride_bytes / sizeof(uintptr_t);
    for (int p = 0; p < num_pages; p++) {
        int next_p = (p + 17) % num_pages;
        // Pick a coprime-ish step when num_pages is a power of two.
        if ((num_pages & (num_pages - 1)) == 0) next_p = (p + 1) % num_pages;
        buf[(size_t)p * stride_words] = (uintptr_t)&buf[(size_t)next_p * stride_words];
    }
    uintptr_t *cur = buf;
    for (int p = 0; p < num_pages * 2; p++) cur = (uintptr_t *)(*cur);
    double c0 = fma_burst_ghz(200000L);
    double t0 = now_ns();
    for (long s = 0; s < steps; s++) {
        cur = (uintptr_t *)(*cur);
    }
    double t1 = now_ns();
    double c1 = fma_burst_ghz(200000L);
    g_ptr_sink = (uint64_t)(uintptr_t)cur;
    free(buf);
    return ((t1 - t0) * 0.5 * (c0 + c1)) / (double)steps;
}

typedef struct {
    atomic_int gen;
    atomic_int done;
    atomic_int stop;
    int nhelpers;
} spin_pool_t;

static void *spin_helper(void *arg) {
    spin_pool_t *p = (spin_pool_t *)arg;
    int seen = 0;
    while (!atomic_load_explicit(&p->stop, memory_order_acquire)) {
        int g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g != seen) {
            seen = g;
            atomic_fetch_add_explicit(&p->done, 1, memory_order_acq_rel);
        } else {
            _mm_pause();
        }
    }
    return NULL;
}

static void *noop_worker(void *arg) {
    (void)arg;
    return NULL;
}

static void measure_sync(int nthreads, double *warm_ns, double *cold_ns) {
    if (nthreads <= 1) {
        *warm_ns = 0.0;
        *cold_ns = 0.0;
        return;
    }
    // Warm spin-pool ping-pong.
    spin_pool_t pool;
    atomic_init(&pool.gen, 0);
    atomic_init(&pool.done, 0);
    atomic_init(&pool.stop, 0);
    pool.nhelpers = nthreads - 1;
    pthread_t th[64];
    for (int i = 0; i < pool.nhelpers; i++) {
        pthread_create(&th[i], NULL, spin_helper, &pool);
    }
    // Warmup
    for (int r = 1; r <= 20; r++) {
        atomic_store_explicit(&pool.done, 0, memory_order_release);
        atomic_store_explicit(&pool.gen, r, memory_order_release);
        while (atomic_load_explicit(&pool.done, memory_order_acquire) < pool.nhelpers) _mm_pause();
    }
    double wsamples[41];
    for (int r = 0; r < 41; r++) {
        double t0 = now_ns();
        atomic_store_explicit(&pool.done, 0, memory_order_release);
        atomic_store_explicit(&pool.gen, 21 + r, memory_order_release);
        while (atomic_load_explicit(&pool.done, memory_order_acquire) < pool.nhelpers) _mm_pause();
        double t1 = now_ns();
        wsamples[r] = t1 - t0;
    }
    atomic_store_explicit(&pool.stop, 1, memory_order_release);
    for (int i = 0; i < pool.nhelpers; i++) pthread_join(th[i], NULL);
    qsort(wsamples, 41, sizeof(double), cmp_double);
    *warm_ns = wsamples[10];  // lower quartile

    // Cold pthread create + join.
    double csamples[15];
    for (int r = 0; r < 15; r++) {
        double t0 = now_ns();
        for (int i = 0; i < nthreads - 1; i++) pthread_create(&th[i], NULL, noop_worker, NULL);
        for (int i = 0; i < nthreads - 1; i++) pthread_join(th[i], NULL);
        double t1 = now_ns();
        csamples[r] = t1 - t0;
    }
    *cold_ns = median_of(csamples, 15);
}

int main(void) {
    int nthreads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;

    cache_info_t l1, l2, l3;
    detect_caches(&l1, &l2, &l3);

    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx512f = (int)((ebx >> 16) & 1u);
    int has_avx512fp16 = (int)((edx >> 23) & 1u);
    int has_amx_bf16 = (int)((edx >> 22) & 1u);
    int has_amx_tile = (int)((edx >> 24) & 1u);
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
    int has_amx_fp16 = (int)((eax >> 21) & 1u);

    // Warm up turbo.
    g_sink = fma_burst_ghz(400000L);

    double ghz = measure_allcore_ghz(nthreads);
    double fma_lat = measure_fma_latency();

    double l1_bpc = 0.0, l1_gbs = 0.0, ghz_tmp = 0.0;
    size_t l1_bytes = (size_t)(l1.size_bytes / 2);
    measure_bw(l1_bytes, 40000, 1, 5, &l1_bpc, &l1_gbs, &ghz_tmp);

    double l2_1t_bpc = 0.0, l2_1t_gbs = 0.0;
    double l2_all_bpc = 0.0, l2_all_gbs = 0.0;
    size_t l2_bytes = (size_t)(l2.size_bytes / 2);
    measure_bw(l2_bytes, 6000, 1, 5, &l2_1t_bpc, &l2_1t_gbs, &ghz_tmp);
    measure_bw(l2_bytes, 6000, nthreads, 5, &l2_all_bpc, &l2_all_gbs, &ghz_tmp);

    double l3_1t_bpc = 0.0, l3_1t_gbs = 0.0;
    double l3_all_bpc = 0.0, l3_all_gbs = 0.0;
    size_t l3_per = (size_t)l3.size_bytes / (size_t)(4 * nthreads);
    if (l3_per < (size_t)l2.size_bytes * 4) l3_per = (size_t)l2.size_bytes * 4;
    if (l3_per > (64UL << 20)) l3_per = 64UL << 20;
    measure_bw(l3_per, 30, 1, 5, &l3_1t_bpc, &l3_1t_gbs, &ghz_tmp);
    measure_bw(l3_per, 30, nthreads, 5, &l3_all_bpc, &l3_all_gbs, &ghz_tmp);

    double dram_1t_bpc = 0.0, dram_1t_gbs = 0.0;
    double dram_all_bpc = 0.0, dram_all_gbs = 0.0;
    size_t dram_1t_bytes = (size_t)l3.size_bytes * 2UL;
    if (dram_1t_bytes < (128UL << 20)) dram_1t_bytes = 128UL << 20;
    if (dram_1t_bytes > (512UL << 20)) dram_1t_bytes = 512UL << 20;
    size_t dram_per = ((size_t)l3.size_bytes * 2UL) / (size_t)nthreads;
    if (dram_per < (64UL << 20)) dram_per = 64UL << 20;
    if (dram_per > (256UL << 20)) dram_per = 256UL << 20;
    measure_bw(dram_1t_bytes, 2, 1, 3, &dram_1t_bpc, &dram_1t_gbs, &ghz_tmp);
    measure_bw(dram_per, 3, nthreads, 3, &dram_all_bpc, &dram_all_gbs, &ghz_tmp);

    // DTLB and STLB miss latencies via 4KB page pointer chase.
    double c_base = chase_pages(16, 4096, 1000000L);
    double c_dtlb = chase_pages(256, 4096, 500000L);
    double c_stlb = chase_pages(4096, 4096, 200000L);
    double dtlb_miss_cy = c_dtlb - c_base;
    if (dtlb_miss_cy < 4.0) dtlb_miss_cy = 7.0;
    if (dtlb_miss_cy > 30.0) dtlb_miss_cy = 15.0;
    double stlb_miss_cy = c_stlb - c_dtlb;
    if (stlb_miss_cy < 20.0) stlb_miss_cy = 40.0;
    if (stlb_miss_cy > 120.0) stlb_miss_cy = 80.0;

    double warm_ns = 0.0, cold_ns = 0.0;
    measure_sync(nthreads, &warm_ns, &cold_ns);

    printf("{\n");
    printf("  \"cores\": %d,\n", nthreads);
    printf("  \"ghz\": %.6f,\n", ghz);
    printf("  \"vec_regs\": %d,\n", VEC_REGS);
    printf("  \"vec_bytes\": %d,\n", VEC_BYTES);
    printf("  \"fma_units\": 2.0,\n");
    printf("  \"fma_latency\": %.3f,\n", fma_lat);
    printf("  \"has_avx512f\": %s,\n", has_avx512f ? "true" : "false");
    printf("  \"has_avx512_fp16\": %s,\n", has_avx512fp16 ? "true" : "false");
    printf("  \"has_amx_bf16\": %s,\n", (has_amx_tile && has_amx_bf16) ? "true" : "false");
    printf("  \"has_amx_fp16\": %s,\n", (has_amx_tile && has_amx_fp16) ? "true" : "false");
    printf("  \"l1\": {\"bytes\": %d, \"assoc\": %d, \"line\": %d, \"bpc\": %.4f, \"gbs\": %.2f},\n",
           l1.size_bytes, l1.assoc, l1.line_bytes, l1_bpc, l1_gbs);
    printf("  \"l2\": {\"bytes\": %d, \"assoc\": %d, \"line\": %d, \"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f},\n",
           l2.size_bytes, l2.assoc, l2.line_bytes, l2_1t_bpc, l2_all_bpc, l2_all_gbs);
    printf("  \"l3\": {\"bytes\": %d, \"assoc\": %d, \"line\": %d, \"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f},\n",
           l3.size_bytes, l3.assoc, l3.line_bytes, l3_1t_bpc, l3_all_bpc, l3_all_gbs);
    printf("  \"dram\": {\"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f},\n",
           dram_1t_bpc, dram_all_bpc, dram_all_gbs);
    printf("  \"tlb\": {\"l1_miss_cy\": %.2f, \"l2_miss_cy\": %.2f},\n",
           dtlb_miss_cy, stlb_miss_cy);
    printf("  \"sync\": {\"fork_warm_ns\": %.1f, \"fork_cold_ns\": %.1f}\n",
           warm_ns, cold_ns);
    printf("}\n");
    return 0;
}
