// Kernel-independent architectural hardware probe.
//
// Measures CPU cache geometry (via cpuid), SIMD FMA peak & turbo clock,
// dependent FMA chain latency, cycle-normalized L1/L2/L3/DRAM read bandwidths,
// DTLB/STLB page-walk miss costs, and warm/cold parallel sync overheads.
// It also measures two things cpuid and datasheets get wrong on shared hosts:
// how much L3 the machine can hold in practice (the footprint where the read
// rate falls from the L3 plateau to the DRAM rate), and, where AMX is present,
// the cost of a tile dot product and of tile loads from L1 and L2.
// Emits JSON to stdout. Compiles on AVX2, AVX-512, and AMX x86 targets.

#define _GNU_SOURCE
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define MAX_THREADS 64

static void *alloc_aligned(size_t align, size_t size) {
    size_t step = align ? align : 64;
    size_t n = size == 0 ? step : ((size + step - 1) / step) * step;
    return aligned_alloc(step, n);
}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static double log_crossing(double x0, double y0, double x1, double y1, double thr) {
    double frac = y0 > y1 ? (y0 - thr) / (y0 - y1) : 0.0;
    return x0 * pow(x1 / x0, frac);
}

typedef struct {
    int size_bytes;
    int assoc;
    int line_bytes;
    int shared_threads;
} cache_info_t;

static int count_shared_cpus_in_mask(const char *list_str, const cpu_set_t *allowed) {
    int count = 0;
    const char *p = list_str;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        long lo = strtol(p, &end, 10);
        if (end == p || lo < 0) break;
        long hi = lo;
        p = end;
        if (*p == '-') {
            p++;
            hi = strtol(p, &end, 10);
            if (end == p || hi < lo) break;
            p = end;
        }
        for (long c = lo; c <= hi && c < CPU_SETSIZE; c++) {
            if (!allowed || CPU_ISSET((int)c, allowed)) count++;
        }
    }
    return count > 0 ? count : 1;
}

static int detect_cache_sharing(int target_level, const cpu_set_t *allowed) {
    int max_shared = 1;
    int cpu_limit = allowed ? CPU_SETSIZE : 1;
    for (int cpu = 0; cpu < cpu_limit; cpu++) {
        if (allowed && !CPU_ISSET(cpu, allowed)) continue;
        for (int idx = 0; idx < 16; idx++) {
            char path[160];
            char buf[256];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpu, idx);
            FILE *f = fopen(path, "r");
            if (!f) break;
            int lvl = 0;
            int ok = (fscanf(f, "%d", &lvl) == 1);
            fclose(f);
            if (!ok || lvl != target_level) continue;

            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpu, idx);
            f = fopen(path, "r");
            if (!f) continue;
            ok = (fgets(buf, sizeof(buf), f) != NULL);
            fclose(f);
            if (!ok) continue;
            if (strncmp(buf, "Data", 4) != 0 && strncmp(buf, "Unified", 7) != 0) continue;

            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpu, idx);
            f = fopen(path, "r");
            if (!f) continue;
            ok = (fgets(buf, sizeof(buf), f) != NULL);
            fclose(f);
            if (!ok) continue;
            int count = count_shared_cpus_in_mask(buf, allowed);
            if (count > max_shared) max_shared = count;
            break;
        }
    }
    return max_shared;
}

static void detect_caches(cache_info_t *l1, cache_info_t *l2, cache_info_t *l3) {
    memset(l1, 0, sizeof(*l1));
    memset(l2, 0, sizeof(*l2));
    memset(l3, 0, sizeof(*l3));
    l1->shared_threads = 1;
    l2->shared_threads = 1;
    l3->shared_threads = 1;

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

static _Thread_local volatile double g_sink = 0.0;
static _Thread_local volatile uint64_t g_ptr_sink = 0;

#ifdef __AVX512F__
#define VEC_REGS 32
#define VEC_BYTES 64
#define FMA_CHAINS 16
#define LANES_F64 8
#define LANES_F32 16
// The register tile the tile probe runs: 24 accumulators, 4 B vectors, 1 broadcast.
#define TILE_MR 6
#define TILE_NV 4
#define VEC_T __m512d
#define VEC_ZERO() _mm512_setzero_pd()
#define VEC_LOAD(p) _mm512_loadu_pd(p)
#define VEC_LOAD_ALIGNED(p) _mm512_load_pd(p)
#define VEC_STORE(p, v) _mm512_storeu_pd((p), (v))
#define VEC_SET1(x) _mm512_set1_pd(x)
#define VEC_ADD(a, b) _mm512_add_pd((a), (b))
#define VEC_FMA(a, b, c) _mm512_fmadd_pd((a), (b), (c))

#define VEC_F32_T __m512
#define VEC_F32_ZERO() _mm512_setzero_ps()
#define VEC_F32_LOAD(p) _mm512_loadu_ps(p)
#define VEC_F32_STORE(p, v) _mm512_storeu_ps((p), (v))
#define VEC_F32_SET1(x) _mm512_set1_ps(x)
#define VEC_F32_FMA(a, b, c) _mm512_fmadd_ps((a), (b), (c))
#define UNROLL_FMA_CHAINS() _Pragma("GCC unroll 16")
#else
#define VEC_REGS 16
#define VEC_BYTES 32
#define FMA_CHAINS 10
#define LANES_F64 4
#define LANES_F32 8
// The register tile the tile probe runs: 12 accumulators, 3 B vectors, 1 broadcast.
#define TILE_MR 4
#define TILE_NV 3
#define VEC_T __m256d
#define VEC_ZERO() _mm256_setzero_pd()
#define VEC_LOAD(p) _mm256_loadu_pd(p)
#define VEC_LOAD_ALIGNED(p) _mm256_load_pd(p)
#define VEC_STORE(p, v) _mm256_storeu_pd((p), (v))
#define VEC_SET1(x) _mm256_set1_pd(x)
#define VEC_ADD(a, b) _mm256_add_pd((a), (b))
#define VEC_FMA(a, b, c) _mm256_fmadd_pd((a), (b), (c))

#define VEC_F32_T __m256
#define VEC_F32_ZERO() _mm256_setzero_ps()
#define VEC_F32_LOAD(p) _mm256_loadu_ps(p)
#define VEC_F32_STORE(p, v) _mm256_storeu_ps((p), (v))
#define VEC_F32_SET1(x) _mm256_set1_ps(x)
#define VEC_F32_FMA(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define UNROLL_FMA_CHAINS() _Pragma("GCC unroll 10")
#endif

#define DEFINE_FMA_BURST(NAME, SCALAR_T, V_T, V_SET1, V_FMA, SCALE) \
__attribute__((noinline)) \
static double NAME(long iters) { \
    V_T acc[FMA_CHAINS]; \
    V_T a = V_SET1((SCALAR_T)1.0000001); \
    V_T b = V_SET1((SCALAR_T)0.9999999); \
    for (int i = 0; i < FMA_CHAINS; i++) acc[i] = V_SET1((SCALAR_T)(i + 1) * (SCALAR_T)(SCALE)); \
    double t0 = now_ns(); \
    for (long it = 0; it < iters; it++) { \
        UNROLL_FMA_CHAINS() \
        for (int i = 0; i < FMA_CHAINS; i++) \
            acc[i] = V_FMA(a, acc[i], b); \
    } \
    double t1 = now_ns(); \
    SCALAR_T s = (SCALAR_T)0; \
    for (int i = 0; i < FMA_CHAINS; i++) s += ((SCALAR_T *)&acc[i])[0]; \
    g_sink = (double)s; \
    /* Dual FMA ports retire 2 FMAs per cycle: FMA_CHAINS / 2 cycles per iter. */ \
    return (double)iters * (double)FMA_CHAINS / 2.0 / (t1 - t0); \
}

DEFINE_FMA_BURST(fma_burst_ghz, double, VEC_T, VEC_SET1, VEC_FMA, 1e-12)
DEFINE_FMA_BURST(fma_burst_f32_ghz, float, VEC_F32_T, VEC_F32_SET1, VEC_F32_FMA, 1e-6f)

__attribute__((noinline))
static double fma_dep_latency_ns(long iters) {
    VEC_T acc = VEC_SET1(1e-12);
    VEC_T a = VEC_SET1(1.0000001);
    VEC_T b = VEC_SET1(0.9999999);
    double t0 = now_ns();
    for (long it = 0; it < iters; it++) {
        acc = VEC_FMA(a, acc, b);
    }
    double t1 = now_ns();
    g_sink = ((double *)&acc)[0];
    return t1 - t0;
}

__attribute__((noinline))
static double read_sweep(const double *buf, size_t n, int reps) {
    VEC_T acc0 = VEC_ZERO(), acc1 = VEC_ZERO();
    VEC_T acc2 = VEC_ZERO(), acc3 = VEC_ZERO();
    const size_t step = 4 * LANES_F64;
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i + step <= n; i += step) {
            acc0 = VEC_ADD(acc0, VEC_LOAD_ALIGNED(buf + i));
            acc1 = VEC_ADD(acc1, VEC_LOAD_ALIGNED(buf + i + LANES_F64));
            acc2 = VEC_ADD(acc2, VEC_LOAD_ALIGNED(buf + i + 2 * LANES_F64));
            acc3 = VEC_ADD(acc3, VEC_LOAD_ALIGNED(buf + i + 3 * LANES_F64));
        }
    }
    acc0 = VEC_ADD(VEC_ADD(acc0, acc1), VEC_ADD(acc2, acc3));
    return ((double *)&acc0)[0];
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

// ---------------------------------------------------------------------------
// Tile efficiency: a real register tile against the bare FMA chains.
//
// The FMA peak comes from chains that touch no memory. A GEMM tile also
// issues a load per B vector and a broadcast load per A row every K step,
// plus the loop's own integer uops, and those compete with the FMAs for
// issue slots. The probe runs a packed MR x NV tile over operands that fit
// in half of L1 and reports the FMA rate it reaches as a fraction of the
// chain rate measured right before and after.
// It also measures the differential per-call overhead between kc=32 and
// kc=256 at the same total K steps.
// ---------------------------------------------------------------------------
#define DEFINE_TILE_RUN(NAME, ELEM_T, V_T, V_ZERO, V_LOAD, V_SET1, V_FMA, V_STORE, LANES) \
__attribute__((noinline)) \
static double NAME(const ELEM_T *a, const ELEM_T *b, ELEM_T *c, long kc, long calls) { \
    double t0 = now_ns(); \
    for (long call = 0; call < calls; call++) { \
        V_T acc[TILE_MR * TILE_NV]; \
        _Pragma("GCC unroll 32") \
        for (int i = 0; i < TILE_MR * TILE_NV; i++) acc[i] = V_ZERO(); \
        for (long p = 0; p < kc; p++) { \
            V_T bv[TILE_NV]; \
            _Pragma("GCC unroll 8") \
            for (int v = 0; v < TILE_NV; v++) bv[v] = V_LOAD(b + p * (TILE_NV * (LANES)) + v * (LANES)); \
            _Pragma("GCC unroll 8") \
            for (int r = 0; r < TILE_MR; r++) { \
                V_T av = V_SET1(a[p * TILE_MR + r]); \
                _Pragma("GCC unroll 8") \
                for (int v = 0; v < TILE_NV; v++) \
                    acc[r * TILE_NV + v] = V_FMA(av, bv[v], acc[r * TILE_NV + v]); \
            } \
        } \
        _Pragma("GCC unroll 32") \
        for (int i = 0; i < TILE_MR * TILE_NV; i++) V_STORE(c + i * (LANES), acc[i]); \
    } \
    return now_ns() - t0; \
}

DEFINE_TILE_RUN(tile_run_ns, double, VEC_T, VEC_ZERO, VEC_LOAD, VEC_SET1, VEC_FMA, VEC_STORE, LANES_F64)
DEFINE_TILE_RUN(tile_run_f32_ns, float, VEC_F32_T, VEC_F32_ZERO, VEC_F32_LOAD, VEC_F32_SET1, VEC_F32_FMA, VEC_F32_STORE, LANES_F32)

#define DEFINE_MEASURE_TILE_EFF(NAME, ELEM_T, LANES, TILE_RUN, BURST_GHZ) \
static double NAME(size_t l1_bytes, double *out_call_oh_cy) { \
    long step_bytes = (TILE_MR + TILE_NV * LANES) * (long)sizeof(ELEM_T); \
    long kc = ((long)(l1_bytes / 2) / step_bytes / 32) * 32; \
    if (kc < 64) kc = 64; \
    if (kc > 256) kc = 256; \
    ELEM_T *a = (ELEM_T *)alloc_aligned(64, (size_t)kc * TILE_MR * sizeof(ELEM_T)); \
    ELEM_T *b = (ELEM_T *)alloc_aligned(64, (size_t)kc * TILE_NV * LANES * sizeof(ELEM_T)); \
    ELEM_T *c = (ELEM_T *)alloc_aligned(64, (size_t)TILE_MR * TILE_NV * LANES * sizeof(ELEM_T)); \
    if (!a || !b || !c) { \
        free(a); free(b); free(c); \
        if (out_call_oh_cy) *out_call_oh_cy = 0.0; \
        return 1.0; \
    } \
    for (long i = 0; i < kc * TILE_MR; i++) a[i] = (ELEM_T)1e-3 * (ELEM_T)(i % 7); \
    for (long i = 0; i < kc * TILE_NV * LANES; i++) b[i] = (ELEM_T)1e-3 * (ELEM_T)(i % 5); \
    long calls = 400000 / kc + 1; \
    long kc_short = 32; \
    long calls_short = calls * (kc / kc_short); \
    double ideal_cycles = (double)(TILE_MR * TILE_NV) / 2.0; \
    double vals[41]; \
    double oh_vals[41] = {0}; \
    g_sink = TILE_RUN(a, b, c, kc, calls); \
    if (out_call_oh_cy) g_sink = TILE_RUN(a, b, c, kc_short, calls_short); \
    for (int r = 0; r < 41; r++) { \
        double c0 = BURST_GHZ(200000L); \
        double dt = TILE_RUN(a, b, c, kc, calls); \
        double dt_s = out_call_oh_cy ? TILE_RUN(a, b, c, kc_short, calls_short) : 0.0; \
        double c1 = BURST_GHZ(200000L); \
        double ghz = 0.5 * (c0 + c1); \
        double cycles_per_step = dt * ghz / ((double)calls * (double)kc); \
        vals[r] = ideal_cycles / cycles_per_step; \
        if (out_call_oh_cy) { \
            double d_cy = (dt_s - dt) * ghz; \
            double d_calls = (double)(calls_short - calls); \
            oh_vals[r] = (d_calls > 0.0 && d_cy > 0.0) ? (d_cy / d_calls) : 0.0; \
        } \
    } \
    g_sink = (double)c[0]; \
    free(a); \
    free(b); \
    free(c); \
    double eff = median_of(vals, 41); \
    if (eff > 1.0) eff = 1.0; \
    if (eff < 0.5) eff = 0.5; \
    if (out_call_oh_cy) { \
        double oh = median_of(oh_vals, 41); \
        if (oh < 0.0) oh = 0.0; \
        if (oh > 120.0) oh = 120.0; \
        *out_call_oh_cy = oh; \
    } \
    return eff; \
}

DEFINE_MEASURE_TILE_EFF(measure_tile_efficiency, double, LANES_F64, tile_run_ns, fma_burst_ghz)
DEFINE_MEASURE_TILE_EFF(measure_tile_efficiency_f32_impl, float, LANES_F32, tile_run_f32_ns, fma_burst_f32_ghz)

static double measure_tile_efficiency_f32(size_t l1_bytes) {
    return measure_tile_efficiency_f32_impl(l1_bytes, NULL);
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
    double *buf = (double *)alloc_aligned(64, bytes);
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
        pthread_t th[MAX_THREADS];
        bw_job_t jobs[MAX_THREADS];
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
        pthread_t th[MAX_THREADS];
        double out[MAX_THREADS];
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
    if (num_pages <= 0 || stride_bytes < 64) return 0.0;
    size_t total = (size_t)num_pages * (size_t)stride_bytes;
    uintptr_t *buf = (uintptr_t *)alloc_aligned(4096, total);
    if (!buf) return 0.0;
    int *order = (int *)malloc((size_t)num_pages * sizeof(int));
    if (!order) {
        free(buf);
        return 0.0;
    }
    for (int i = 0; i < num_pages; i++) order[i] = i;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)num_pages;
    for (int i = num_pages - 1; i > 0; i--) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t j = (rng * 0x2545F4914F6CDD1DULL) % (uint64_t)(i + 1);
        int tmp = order[i];
        order[i] = order[(int)j];
        order[(int)j] = tmp;
    }
    size_t stride_words = (size_t)stride_bytes / sizeof(uintptr_t);
    size_t line_span = (size_t)stride_bytes & ~(size_t)63;
    if (line_span == 0) line_span = 64;
    for (int idx = 0; idx < num_pages; idx++) {
        int p = order[idx];
        int next_p = order[(idx + 1) % num_pages];
        size_t off_p = (((size_t)((p * 7) & 63) * 64) % line_span) / sizeof(uintptr_t);
        size_t off_n = (((size_t)((next_p * 7) & 63) * 64) % line_span) / sizeof(uintptr_t);
        buf[(size_t)p * stride_words + off_p] = (uintptr_t)&buf[(size_t)next_p * stride_words + off_n];
    }
    size_t off0 = (((size_t)((order[0] * 7) & 63) * 64) % line_span) / sizeof(uintptr_t);
    uintptr_t *cur = &buf[(size_t)order[0] * stride_words + off0];
    free(order);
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
    _Alignas(64) atomic_uint_fast64_t claim;
    _Alignas(64) volatile uint64_t desc[8];
    _Alignas(64) atomic_int done;
    _Alignas(64) atomic_int stop;
    int nhelpers;
    _Alignas(64) volatile uint64_t slot[MAX_THREADS][8];
} spin_pool_t;

typedef struct {
    spin_pool_t *pool;
    int id;
} spin_helper_arg_t;

static void *spin_helper(void *arg) {
    spin_helper_arg_t *ha = (spin_helper_arg_t *)arg;
    spin_pool_t *p = ha->pool;
    int id = ha->id;
    uint64_t seen = 0;
    while (!atomic_load_explicit(&p->stop, memory_order_acquire)) {
        uint64_t c = atomic_load_explicit(&p->claim, memory_order_acquire);
        uint64_t g = c >> 16;
        if (g != seen) {
            seen = g;
            atomic_fetch_sub_explicit(&p->claim, 1, memory_order_acq_rel);
            p->slot[id][0] += p->desc[0];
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
    // Warm spin-pool ping-pong with separate cache lines for claim, descriptor,
    // and done counter, plus a distinct 64-byte slot per helper.
    spin_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    atomic_init(&pool.claim, 0);
    atomic_init(&pool.done, 0);
    atomic_init(&pool.stop, 0);
    pool.nhelpers = nthreads - 1;
    pthread_t th[MAX_THREADS];
    spin_helper_arg_t args[MAX_THREADS];
    for (int i = 0; i < pool.nhelpers; i++) {
        args[i].pool = &pool;
        args[i].id = i;
        pthread_create(&th[i], NULL, spin_helper, &args[i]);
    }
    // Measure 5 short bursts separated by brief sleeps and take the median
    // of burst medians for a representative warm barrier cost.
    uint64_t gen_seq = 0;
    int target_done = 0;
    double burst_meds[5];
    for (int b = 0; b < 5; b++) {
        if (b > 0) {
            struct timespec ts = {0, 200000};
            nanosleep(&ts, NULL);
        }
        for (int r = 0; r < 8; r++) {
            gen_seq++;
            target_done += pool.nhelpers;
            pool.desc[0] = gen_seq;
            atomic_store_explicit(
                &pool.claim, (gen_seq << 16) | (uint64_t)pool.nhelpers, memory_order_release
            );
            while (atomic_load_explicit(&pool.done, memory_order_acquire) < target_done) _mm_pause();
        }
        double wsamples[25];
        for (int r = 0; r < 25; r++) {
            double t0 = now_ns();
            gen_seq++;
            target_done += pool.nhelpers;
            pool.desc[0] = gen_seq;
            atomic_store_explicit(
                &pool.claim, (gen_seq << 16) | (uint64_t)pool.nhelpers, memory_order_release
            );
            while (atomic_load_explicit(&pool.done, memory_order_acquire) < target_done) _mm_pause();
            double t1 = now_ns();
            wsamples[r] = t1 - t0;
        }
        qsort(wsamples, 25, sizeof(double), cmp_double);
        burst_meds[b] = wsamples[12];
    }
    atomic_store_explicit(&pool.stop, 1, memory_order_release);
    for (int i = 0; i < pool.nhelpers; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < pool.nhelpers; i++) g_ptr_sink ^= pool.slot[i][0];
    qsort(burst_meds, 5, sizeof(double), cmp_double);
    *warm_ns = burst_meds[2];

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

// ---------------------------------------------------------------------------
// Private L1/L2 capacity knees and effective L3 capacity sweep.
// ---------------------------------------------------------------------------
typedef struct {
    double total_bytes;
    double gbs;
} sweep_pt_t;

static void private_footprint_sweep(
    size_t l1_bytes, size_t l2_bytes, double *out_l1_knee, double *out_l2_knee
) {
    *out_l1_knee = 0.0;
    *out_l2_knee = 0.0;
    const double fracs_l1[5] = {0.50, 0.75, 1.00, 1.25, 1.50};
    const double fracs_l2[8] = {0.35, 0.50, 0.65, 0.80, 0.95, 1.25, 2.00, 4.00};
    size_t sz[13];
    double gbs[13];
    int count = 0;
    for (int i = 0; i < 5; i++) {
        size_t s = ((size_t)((double)l1_bytes * fracs_l1[i]) + 63) & ~(size_t)63;
        if (s < 4096) s = 4096;
        if (count == 0 || s > sz[count - 1]) sz[count++] = s;
    }
    for (int i = 0; i < 8; i++) {
        size_t s = ((size_t)((double)l2_bytes * fracs_l2[i]) + 4095) & ~(size_t)4095;
        if (s < 4096) s = 4096;
        if (count == 0 || s > sz[count - 1]) sz[count++] = s;
    }
    for (int i = 0; i < count; i++) {
        int reps = (int)((32UL << 20) / sz[i]);
        if (reps < 8) reps = 8;
        if (reps > 20000) reps = 20000;
        double bpc = 0.0, g1 = 0.0, g2 = 0.0, ghz = 0.0;
        measure_bw(sz[i], reps, 1, 3, &bpc, &g1, &ghz);
        measure_bw(sz[i], reps, 1, 3, &bpc, &g2, &ghz);
        gbs[i] = g1 > g2 ? g1 : g2;
    }

    // L1 knee: only accept if read_sweep distinguishes L1 from L2 (>=15% drop).
    double l1_peak = 0.0, l1_past = 1e30;
    int l1_peak_idx = 0;
    for (int i = 0; i < count; i++) {
        if ((double)sz[i] <= 0.80 * (double)l1_bytes && gbs[i] > l1_peak) {
            l1_peak = gbs[i];
            l1_peak_idx = i;
        }
        if ((double)sz[i] >= 1.45 * (double)l1_bytes && (double)sz[i] <= 0.60 * (double)l2_bytes) {
            if (gbs[i] < l1_past) l1_past = gbs[i];
        }
    }
    if (l1_peak > 0.0 && l1_past < 1e29 && l1_peak > 1.15 * l1_past) {
        double thr = 0.85 * l1_peak;
        for (int i = l1_peak_idx + 1; i < count && sz[i] <= l1_bytes * 2; i++) {
            if (gbs[i] < thr) {
                double cross = log_crossing((double)sz[i - 1], gbs[i - 1], (double)sz[i], gbs[i], thr);
                double k = cross / (double)l1_bytes;
                if (k < 0.35) k = 0.35;
                if (k > 0.85) k = 0.85;
                *out_l1_knee = k;
                break;
            }
        }
    }

    // L2 knee: compare [0.35*L2 .. 0.55*L2] plateau to [2*L2 .. 4*L2] L3 floor.
    double l2_peak = 0.0, l3_floor = 1e30;
    int l2_peak_idx = -1;
    for (int i = 0; i < count; i++) {
        if (sz[i] >= 2 * l1_bytes && (double)sz[i] <= 0.60 * (double)l2_bytes) {
            if (gbs[i] > l2_peak) { l2_peak = gbs[i]; l2_peak_idx = i; }
        }
        if ((double)sz[i] >= 1.9 * (double)l2_bytes && gbs[i] < l3_floor) {
            l3_floor = gbs[i];
        }
    }
    if (l2_peak_idx >= 0 && l3_floor < 1e29 && l2_peak > 1.25 * l3_floor) {
        double thr = 0.85 * l2_peak + 0.15 * l3_floor;
        for (int i = l2_peak_idx + 1; i < count; i++) {
            if (gbs[i] < thr) {
                double cross = log_crossing((double)sz[i - 1], gbs[i - 1], (double)sz[i], gbs[i], thr);
                double k = cross / (double)l2_bytes;
                if (k < 0.45) k = 0.45;
                if (k > 0.85) k = 0.85;
                *out_l2_knee = k;
                break;
            }
        }
    }
}

static int footprint_sweep(
    int nthreads, size_t l2_bytes, size_t l3_bytes, sweep_pt_t *pts, int max_pts
) {
    // Start well past private L2 so small-L2 CPUs (e.g. 256 KiB Haswell) do not
    // contaminate the L3 plateau with L2 hits.
    size_t per = 2 * l2_bytes;
    if (per < (2UL << 20)) per = 2UL << 20;
    size_t cap = (l3_bytes * 4) / (size_t)nthreads;
    if (cap < (128UL << 20)) cap = 128UL << 20;
    if (cap > (512UL << 20)) cap = 512UL << 20;
    int n = 0;
    while (per <= cap && n < max_pts) {
        double bpc = 0.0, gbs = 0.0, ghz = 0.0;
        size_t total = per * (size_t)nthreads;
        int reps = (int)((768UL << 20) / total);
        if (reps < 2) reps = 2;
        // Contention from other tenants only ever lowers a reading, so keep
        // the better of two medians.
        double gbs2 = 0.0;
        measure_bw(per, reps, nthreads, 3, &bpc, &gbs, &ghz);
        measure_bw(per, reps, nthreads, 3, &bpc, &gbs2, &ghz);
        pts[n].total_bytes = (double)total;
        pts[n].gbs = gbs > gbs2 ? gbs : gbs2;
        n++;
        per = ((per * 3 / 2) + 4095) & ~(size_t)4095;
    }
    return n;
}

// The footprint at which the read rate crosses the geometric mean of the L3
// plateau and the DRAM rate. Returns 0 when the curve shows no such step, in
// which case the cpuid size stands.
static double effective_l3_bytes(
    const sweep_pt_t *pts, int n, size_t l2_bytes, int nthreads
) {
    if (n < 4) return 0.0;
    double min_l3_total = (double)(4 * l2_bytes * (size_t)nthreads);
    int start_idx = 0;
    for (int i = 0; i < n; i++) {
        if (pts[i].total_bytes >= min_l3_total) { start_idx = i; break; }
    }
    if (start_idx >= n - 2) start_idx = 0;
    int imax = start_idx;
    for (int i = start_idx + 1; i < n - 1; i++) {
        if (pts[i].gbs > pts[imax].gbs) imax = i;
    }
    double r_hi = pts[imax].gbs;
    double r_lo = pts[n - 1].gbs < pts[n - 2].gbs ? pts[n - 1].gbs : pts[n - 2].gbs;
    if (r_hi < 1.25 * r_lo) return 0.0;
    double thr = sqrt(r_hi * r_lo);
    for (int i = imax + 1; i < n; i++) {
        if (pts[i].gbs < thr) {
            return log_crossing(pts[i - 1].total_bytes, pts[i - 1].gbs, pts[i].total_bytes, pts[i].gbs, thr);
        }
    }
    return 0.0;
}

// ---------------------------------------------------------------------------
// Cross-core Modified->Shared coherency handoff probe.
//
// Core 0 writes every cache line of a buffer fitting inside its private L2.
// After a barrier, the remaining cores stream-read the buffer concurrently
// once, forcing every line across the coherency fabric from Modified L2.
// ---------------------------------------------------------------------------
#define HANDOFF_ROUNDS 29
#define HANDOFF_WARM 4

typedef struct {
    int wid;
    int nthreads;
    double *buf;
    size_t n_elems;
    size_t bytes;
    pthread_barrier_t *bar;
    double bpc_samples[HANDOFF_ROUNDS - HANDOFF_WARM];
} handoff_job_t;

static void *handoff_worker(void *arg) {
    handoff_job_t *j = (handoff_job_t *)arg;
    double c0 = fma_burst_ghz(200000L);
    double s = 0.0;
    for (int r = 0; r < HANDOFF_ROUNDS; r++) {
        pthread_barrier_wait(j->bar);
        if (j->wid == 0) {
            double val = (double)(r + 1) * 0.125;
            for (size_t i = 0; i < j->n_elems; i += 8) {
                j->buf[i] = val;
            }
            atomic_signal_fence(memory_order_seq_cst);
        }
        pthread_barrier_wait(j->bar);
        if (j->wid > 0) {
            double t0 = now_ns();
            s += read_sweep(j->buf, j->n_elems, 1);
            double t1 = now_ns();
            if (r >= HANDOFF_WARM) {
                double gbs = (double)j->bytes / (t1 - t0);
                j->bpc_samples[r - HANDOFF_WARM] = gbs / c0;
            }
        }
    }
    double c1 = fma_burst_ghz(200000L);
    double scale = c0 / (0.5 * (c0 + c1));
    if (j->wid > 0) {
        for (int k = 0; k < HANDOFF_ROUNDS - HANDOFF_WARM; k++) {
            j->bpc_samples[k] *= scale;
        }
    }
    g_sink = s;
    return NULL;
}

static void measure_handoff(
    int nthreads, size_t l2_bytes, double *out_1r_bpc, double *out_agg_bpc
) {
    if (nthreads < 2) {
        *out_1r_bpc = 0.0;
        *out_agg_bpc = 0.0;
        return;
    }
    size_t bytes = ((l2_bytes * 3) / 4 + 4095) & ~(size_t)4095;
    if (bytes < (128UL << 10)) bytes = 128UL << 10;
    if (bytes > (1UL << 20)) bytes = 1UL << 20;
    size_t n_elems = bytes / sizeof(double);
    double *buf = (double *)alloc_aligned(4096, bytes);
    if (!buf) {
        *out_1r_bpc = 0.0;
        *out_agg_bpc = 0.0;
        return;
    }
    memset(buf, 0, bytes);

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned int)nthreads);
    pthread_t th[MAX_THREADS];
    handoff_job_t jobs[MAX_THREADS];
    for (int i = 0; i < nthreads; i++) {
        jobs[i].wid = i;
        jobs[i].nthreads = nthreads;
        jobs[i].buf = buf;
        jobs[i].n_elems = n_elems;
        jobs[i].bytes = bytes;
        jobs[i].bar = &bar;
        pthread_create(&th[i], NULL, handoff_worker, &jobs[i]);
    }
    double sum_med = 0.0;
    int readers = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        if (i > 0) {
            sum_med += median_of(jobs[i].bpc_samples, HANDOFF_ROUNDS - HANDOFF_WARM);
            readers++;
        }
    }
    pthread_barrier_destroy(&bar);
    free(buf);
    double per_reader = readers > 0 ? (sum_med / (double)readers) : 0.0;
    *out_1r_bpc = per_reader;
    *out_agg_bpc = per_reader * (double)readers;
}

// ---------------------------------------------------------------------------
// Row hops: short reads at page-crossing strides.
//
// A kernel that reads B in place, or packs a narrow column strip of it,
// touches a few lines of one matrix row and then jumps a whole row ahead.
// Each jump lands on a new page, so the hardware prefetcher starts over and
// the first lines arrive at miss latency. The probe times that pattern for
// two widths and reports the cost of a hop as intercept + lines * slope.
// ---------------------------------------------------------------------------
#define HOP_STRIDE_BYTES (5 * 4096 + 3 * 64)

typedef struct {
    size_t bytes;
    int w_lines;
    int resident;  // 1: sweep the buffer first so its lines sit in the cache
    double cy_per_hop;
} hop_job_t;

static double hop_walk(const double *buf, size_t rows, size_t stride_d, int w_lines, size_t col0_d) {
    double s0 = 0.0, s1 = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const double *p = buf + r * stride_d + col0_d;
        for (int l = 0; l + 1 < w_lines; l += 2) {
            s0 += p[8 * l];
            s1 += p[8 * l + 8];
        }
        if (w_lines & 1) s0 += p[8 * (w_lines - 1)];
    }
    return s0 + s1;
}

static void *hop_worker(void *arg) {
    hop_job_t *j = (hop_job_t *)arg;
    size_t bytes = (j->bytes + 4095) & ~(size_t)4095;
    size_t n = bytes / sizeof(double);
    double *buf = (double *)alloc_aligned(64, bytes);
    if (!buf) return NULL;
    for (size_t i = 0; i < n; i += 8) buf[i] = (double)(i & 255);
    if (j->resident) g_sink = read_sweep(buf, n, 2);
    size_t stride_d = HOP_STRIDE_BYTES / sizeof(double);
    size_t rows = n / stride_d;
    if (rows > 1) rows -= 1;
    // Each pass starts w lines further along the rows, so it reads lines no
    // earlier pass has pulled in.
    int max_passes = (HOP_STRIDE_BYTES / 64) / j->w_lines;
    int passes = j->resident ? 1 : (int)(40000 / (rows ? rows : 1)) + 1;
    if (passes > max_passes) passes = max_passes;
    if (passes < 1) passes = 1;
    double c0 = fma_burst_ghz(300000L);
    pthread_barrier_wait(&g_bar);
    double t0 = now_ns();
    double s = 0.0;
    for (int pass = 0; pass < passes; pass++)
        s += hop_walk(buf, rows, stride_d, j->w_lines, (size_t)pass * (size_t)j->w_lines * 8);
    double t1 = now_ns();
    double c1 = fma_burst_ghz(300000L);
    g_sink = s;
    j->cy_per_hop = (t1 - t0) * 0.5 * (c0 + c1) / ((double)rows * (double)passes);
    free(buf);
    return NULL;
}

// Mean cycles per hop of `w_lines` lines with every core walking its own buffer.
static double measure_hop(size_t per_thread_bytes, int w_lines, int resident, int nthreads) {
    double trials[5];
    for (int t = 0; t < 5; t++) {
        pthread_t th[MAX_THREADS];
        hop_job_t jobs[MAX_THREADS];
        pthread_barrier_init(&g_bar, NULL, (unsigned int)nthreads);
        for (int i = 0; i < nthreads; i++) {
            jobs[i] = (hop_job_t){per_thread_bytes, w_lines, resident, 0.0};
            pthread_create(&th[i], NULL, hop_worker, &jobs[i]);
        }
        double sum = 0.0;
        for (int i = 0; i < nthreads; i++) {
            pthread_join(th[i], NULL);
            sum += jobs[i].cy_per_hop;
        }
        pthread_barrier_destroy(&g_bar);
        trials[t] = sum / (double)nthreads;
    }
    return median_of(trials, 5);
}

// Fits cost(w) = hop + w * line through the two measured widths.
static void fit_hop(double t_narrow, int w_narrow, double t_wide, int w_wide, double *hop_cy, double *line_cy) {
    double line = (t_wide - t_narrow) / (double)(w_wide - w_narrow);
    if (line < 0.0) line = 0.0;
    double hop = t_narrow - line * (double)w_narrow;
    if (hop < 0.0) hop = 0.0;
    *hop_cy = hop;
    *line_cy = line;
}

#if defined(__AMX_TILE__) && defined(__AMX_BF16__)
#define HAVE_AMX_PROBE 1
typedef struct {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) tilecfg_t;

static int amx_enable(void) {
    // ARCH_REQ_XCOMP_PERM for XFEATURE_XTILEDATA.
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
}

static void amx_load_default_cfg(void) {
    tilecfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    for (int i = 0; i < 8; i++) { cfg.colsb[i] = 64; cfg.rows[i] = 16; }
    _tile_loadconfig(&cfg);
}

// mode 0: dot products only. mode 1: tiles stored contiguously (A and B each
// two 1 KiB tiles per step). mode 2: A read in place, sixteen 64-byte rows per
// tile at `a_stride` bytes apart, B contiguous.
__attribute__((noinline))
static double amx_step_ns(const uint8_t *a, const uint8_t *b, long steps, long passes,
                          int mode, long a_stride) {
    amx_load_default_cfg();
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    _tile_loadd(4, a, 64); _tile_loadd(5, a + 1024, 64);
    _tile_loadd(6, b, 64); _tile_loadd(7, b + 1024, 64);
    double t0 = now_ns();
    for (long p = 0; p < passes; p++) {
        for (long i = 0; i < steps; i++) {
            if (mode == 1) {
                _tile_loadd(4, a + i * 2048, 64);
                _tile_loadd(5, a + i * 2048 + 1024, 64);
            } else if (mode == 2) {
                _tile_loadd(4, a + i * 64, a_stride);
                _tile_loadd(5, a + i * 64 + 16 * a_stride, a_stride);
            }
            if (mode != 0) {
                _tile_loadd(6, b + i * 2048, 64);
                _tile_loadd(7, b + i * 2048 + 1024, 64);
            }
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
    }
    double t1 = now_ns();
    float out[256];
    _tile_stored(0, out, 64);
    g_sink = (double)out[0];
    _tile_release();
    return (t1 - t0) / ((double)passes * (double)steps);
}

// Median cycles per K step over 7 trials, each with its own clock reading.
static double amx_step_cycles(const uint8_t *a, const uint8_t *b, long steps, int mode, long a_stride) {
    double vals[7];
    long passes = 1 + 400000L / steps;
    for (int r = 0; r < 7; r++) {
        double c0 = fma_burst_ghz(200000L);
        double ns = amx_step_ns(a, b, steps, passes, mode, a_stride);
        double c1 = fma_burst_ghz(200000L);
        vals[r] = ns * 0.5 * (c0 + c1);
    }
    return median_of(vals, 7);
}

typedef struct {
    int ok;
    double tdp_cy, load_l1_bpc, load_l2_bpc, load_l2_strided_bpc;
    double store_narrow_cy, pack_b_cy_per_line, allcore_ghz;
} amx_probe_t;

__attribute__((noinline))
static double amx_store_narrow_ns(float *stage, uint16_t *dst, long tiles, long tile_stride_e) {
    amx_load_default_cfg();
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    const __m512i bias = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    double t0 = now_ns();
    for (long t = 0; t < tiles; t++) {
        _tile_stored(0, stage, 64);
        _tile_stored(1, stage + 256, 64);
        _tile_stored(2, stage + 512, 64);
        _tile_stored(3, stage + 768, 64);
        uint16_t *out = dst + (t & 63) * 1024;
        for (int r = 0; r < 32; r++) {
            float *rowp = (r < 16) ? (stage + r * 16) : (stage + 512 + (r - 16) * 16);
            __m512i v0 = _mm512_load_si512((const __m512i *)rowp);
            __m512i v1 = _mm512_load_si512((const __m512i *)(rowp + 256));
            __m512i r0 = _mm512_add_epi32(v0, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(v0, 16), one)));
            __m512i r1 = _mm512_add_epi32(v1, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(v1, 16), one)));
            __m256i p0 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(r0, 16));
            __m256i p1 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(r1, 16));
            _mm256_storeu_si256((__m256i *)(out + r * tile_stride_e), p0);
            _mm256_storeu_si256((__m256i *)(out + r * tile_stride_e + 16), p1);
        }
    }
    double t1 = now_ns();
    g_sink = (double)dst[0];
    _tile_release();
    return (t1 - t0) / (double)tiles;
}

__attribute__((noinline))
static double amx_pack_b_ns(const uint16_t *src, uint16_t *dst, long k_pairs, long passes) {
    double t0 = now_ns();
    for (long p = 0; p < passes; p++) {
        for (long k2 = 0; k2 < k_pairs; k2++) {
            __m512i r0 = _mm512_loadu_si512((const __m512i *)(src + (2 * k2) * 32));
            __m512i r1 = _mm512_loadu_si512((const __m512i *)(src + (2 * k2 + 1) * 32));
            __m512i lo = _mm512_unpacklo_epi16(r0, r1);
            __m512i hi = _mm512_unpackhi_epi16(r0, r1);
            _mm512_store_si512((__m512i *)(dst + k2 * 64), lo);
            _mm512_store_si512((__m512i *)(dst + k2 * 64 + 32), hi);
        }
    }
    double t1 = now_ns();
    g_sink = (double)dst[0];
    return (t1 - t0) / ((double)passes * (double)k_pairs * 2.0);
}

typedef struct {
    pthread_barrier_t *bar;
    long iters;
    int tid;
    int nthreads;
    atomic_int *failed;
    double dt_trials[5];
    uint8_t buf[2048] __attribute__((aligned(64)));
} amx_clk_worker_t;

static void *amx_clock_worker(void *arg) {
    amx_clk_worker_t *w = (amx_clk_worker_t *)arg;
    if (!amx_enable()) {
        atomic_store_explicit(w->failed, 1, memory_order_release);
        for (int tr = 0; tr < 5; tr++) {
            pthread_barrier_wait(w->bar);
            pthread_barrier_wait(w->bar);
        }
        return NULL;
    }
    amx_load_default_cfg();
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    _tile_loadd(4, w->buf, 64); _tile_loadd(5, w->buf + 1024, 64);
    _tile_loadd(6, w->buf, 64); _tile_loadd(7, w->buf + 1024, 64);
    for (long i = 0; i < 1000L; i++) {
        _tile_dpbf16ps(0, 4, 6);
        _tile_dpbf16ps(1, 4, 7);
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
    }
    for (int tr = 0; tr < 5; tr++) {
        pthread_barrier_wait(w->bar);
        double t0 = now_ns();
        for (long i = 0; i < w->iters; i++) {
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        double t1 = now_ns();
        w->dt_trials[tr] = t1 - t0;
        pthread_barrier_wait(w->bar);
    }
    float out[256];
    _tile_stored(0, out, 64);
    g_sink += (double)out[0];
    _tile_release();
    return NULL;
}

static double measure_amx_allcore_ghz(int nthreads, double tdp_cy) {
    if (nthreads <= 1 || tdp_cy <= 0.0) return 0.0;
    int nt = nthreads > MAX_THREADS ? MAX_THREADS : nthreads;
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)nt);
    atomic_int failed;
    atomic_init(&failed, 0);
    amx_clk_worker_t *ws = (amx_clk_worker_t *)alloc_aligned(64, (size_t)nt * sizeof(amx_clk_worker_t));
    if (!ws) {
        pthread_barrier_destroy(&bar);
        return 0.0;
    }
    memset(ws, 0, (size_t)nt * sizeof(amx_clk_worker_t));
    long iters = 250000L;
    for (int i = 0; i < nt; i++) {
        ws[i].bar = &bar;
        ws[i].iters = iters;
        ws[i].tid = i;
        ws[i].nthreads = nt;
        ws[i].failed = &failed;
        for (size_t b = 0; b < sizeof(ws[i].buf); b += 2) {
            ws[i].buf[b] = 0x00;
            ws[i].buf[b + 1] = 0x3F;
        }
    }
    pthread_t th[MAX_THREADS];
    for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, amx_clock_worker, &ws[i]);
    amx_clock_worker(&ws[0]);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&bar);

    double res = 0.0;
    if (!atomic_load_explicit(&failed, memory_order_acquire)) {
        double ghz_vals[5];
        for (int tr = 0; tr < 5; tr++) {
            double max_dt = 0.0;
            for (int i = 0; i < nt; i++) {
                if (ws[i].dt_trials[tr] > max_dt) max_dt = ws[i].dt_trials[tr];
            }
            ghz_vals[tr] = (max_dt > 0.0) ? ((4.0 * (double)iters * tdp_cy) / max_dt) : 0.0;
        }
        res = median_of(ghz_vals, 5);
    }
    free(ws);
    return res;
}

static amx_probe_t measure_amx(size_t l1_bytes, size_t l2_bytes, int nthreads) {
    amx_probe_t r = {0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!amx_enable()) return r;
    size_t region = l2_bytes / 4;                 // per operand, L2 resident
    size_t bytes = 2 * region + (4UL << 20);
    uint16_t *buf = (uint16_t *)alloc_aligned(4096, bytes);
    if (!buf) return r;
    for (size_t i = 0; i < bytes / 2; i++) buf[i] = (uint16_t)(0x3F00 + (i & 63));  // bf16 near 0.5..1
    const uint8_t *a = (const uint8_t *)buf;
    const uint8_t *b = a + region + (2UL << 20);
    long l1_steps = (long)(l1_bytes / 3 / 4096);  // A and B together use two thirds of L1
    if (l1_steps < 1) l1_steps = 1;
    long l2_steps = (long)(region / 2048);
    double t_dp = amx_step_cycles(a, b, 256, 0, 64);
    double t_l1 = amx_step_cycles(a, b, l1_steps, 1, 64);
    double t_l2 = amx_step_cycles(a, b, l2_steps, 1, 64);
    // In-place A: 32 rows one page and one line apart, walked 64 bytes a step.
    long a_stride = 4096 + 64;
    long strided_steps = a_stride / 64;
    double t_st = amx_step_cycles(a, b, strided_steps, 2, a_stride);

    float *stage = (float *)alloc_aligned(64, 1024 * sizeof(float));
    uint16_t *cdst = (uint16_t *)alloc_aligned(4096, 64 * 1024 * sizeof(uint16_t));
    double sn_vals[7], pb_vals[7];
    long k_pairs = (long)(region / 256);
    if (k_pairs < 64) k_pairs = 64;
    for (int tr = 0; tr < 7; tr++) {
        double c0 = fma_burst_ghz(200000L);
        double sn_ns = (stage && cdst) ? amx_store_narrow_ns(stage, cdst, 2048, 32) : 0.0;
        double pb_ns = amx_pack_b_ns(buf, buf + (region / 2), k_pairs, 200);
        double c1 = fma_burst_ghz(200000L);
        double ghz = 0.5 * (c0 + c1);
        sn_vals[tr] = sn_ns * ghz;
        pb_vals[tr] = pb_ns * ghz;
    }
    free(stage);
    free(cdst);
    free(buf);

    r.ok = 1;
    r.tdp_cy = t_dp / 4.0;
    double d1 = t_l1 - t_dp, d2 = t_l2 - t_dp;
    if (d1 < 1.0) d1 = 1.0;
    if (d2 < d1) d2 = d1;
    r.load_l1_bpc = 4096.0 / d1;
    r.load_l2_bpc = 4096.0 / d2;
    // 65 steps of B touch 130 KiB, overflowing L1d into L2, so subtract half of d2 for B's 2 KiB L2 traffic.
    double ds = (t_st - t_dp) - 0.5 * d2;
    if (ds < 0.5 * d1) ds = 0.5 * d1;
    r.load_l2_strided_bpc = 2048.0 / ds;
    r.store_narrow_cy = median_of(sn_vals, 7);
    r.pack_b_cy_per_line = median_of(pb_vals, 7);
    r.allcore_ghz = measure_amx_allcore_ghz(nthreads, r.tdp_cy);
    return r;
}
#else
#define HAVE_AMX_PROBE 0
#endif

int main(void) {
    // Cores this process may run on: an affinity mask (taskset, a container
    // cpuset) can leave it fewer than the machine has online.
    int nthreads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t allowed;
    int has_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0 && CPU_COUNT(&allowed) > 0);
    if (has_allowed)
        nthreads = CPU_COUNT(&allowed);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;

    cache_info_t l1, l2, l3;
    detect_caches(&l1, &l2, &l3);
    l1.shared_threads = detect_cache_sharing(1, has_allowed ? &allowed : NULL);
    l2.shared_threads = detect_cache_sharing(2, has_allowed ? &allowed : NULL);

    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    char cpu_vendor[13];
    __cpuid(0, eax, ebx, ecx, edx);
    memcpy(cpu_vendor, &ebx, 4);
    memcpy(cpu_vendor + 4, &edx, 4);
    memcpy(cpu_vendor + 8, &ecx, 4);
    cpu_vendor[12] = '\0';
    for (int i = 0; i < 12; i++) {
        if (cpu_vendor[i] == '"' || cpu_vendor[i] == '\\' || (unsigned char)cpu_vendor[i] < 0x20)
            cpu_vendor[i] = '_';
    }
    __cpuid(1, eax, ebx, ecx, edx);
    unsigned int cpu_signature = eax;
    int is_virtualized = (int)((ecx >> 31) & 1u);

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
    double tile_call_oh_cy = 0.0;
    double tile_eff = measure_tile_efficiency((size_t)l1.size_bytes, &tile_call_oh_cy);
    double tile_eff_f32 = measure_tile_efficiency_f32((size_t)l1.size_bytes);

    double l1_bpc = 0.0, l1_gbs = 0.0, ghz_tmp = 0.0;
    size_t l1_bytes = (size_t)(l1.size_bytes / 2);
    measure_bw(l1_bytes, 40000, 1, 5, &l1_bpc, &l1_gbs, &ghz_tmp);

    double l2_1t_bpc = 0.0, l2_1t_gbs = 0.0;
    double l2_all_bpc = 0.0, l2_all_gbs = 0.0;
    size_t l2_bytes = (size_t)(l2.size_bytes / 2);
    measure_bw(l2_bytes, 6000, 1, 5, &l2_1t_bpc, &l2_1t_gbs, &ghz_tmp);
    measure_bw(l2_bytes, 6000, nthreads, 5, &l2_all_bpc, &l2_all_gbs, &ghz_tmp);

    double l1_knee = 0.0, l2_knee = 0.0;
    private_footprint_sweep((size_t)l1.size_bytes, (size_t)l2.size_bytes, &l1_knee, &l2_knee);

    // Footprint sweep first: it decides which sizes count as L3 and as DRAM.
    sweep_pt_t sweep[24];
    int n_sweep = footprint_sweep(nthreads, (size_t)l2.size_bytes, (size_t)l3.size_bytes, sweep, 24);
    double l3_eff = effective_l3_bytes(sweep, n_sweep, (size_t)l2.size_bytes, nthreads);
    double l3_usable = (l3_eff > 0.0 && l3_eff < (double)l3.size_bytes) ? l3_eff : (double)l3.size_bytes;

    double l3_1t_bpc = 0.0, l3_1t_gbs = 0.0;
    double l3_all_bpc = 0.0, l3_all_gbs = 0.0;
    // L3 rates: stay well above private L2 while keeping total footprint within L3.
    size_t l3_floor = (size_t)l2.size_bytes * 4;
    if (l3_floor < (2UL << 20)) l3_floor = 2UL << 20;
    size_t l3_per = (size_t)(l3_usable / 2.0) / (size_t)nthreads;
    if (l3_per < l3_floor) l3_per = l3_floor;
    if (l3_per * (size_t)nthreads > (size_t)(l3_usable * 0.70) && (size_t)(l3_usable * 0.70) > l3_floor) {
        size_t cap_per = (size_t)(l3_usable * 0.70) / (size_t)nthreads;
        if (cap_per >= (size_t)l2.size_bytes * 2) l3_per = cap_per;
    }
    if (l3_per > (64UL << 20)) l3_per = 64UL << 20;
    size_t l3_1t_bytes = (size_t)(l3_usable / 2.0);
    if (l3_1t_bytes < l3_floor) l3_1t_bytes = l3_floor;
    if (l3_1t_bytes > (64UL << 20)) l3_1t_bytes = 64UL << 20;
    measure_bw(l3_1t_bytes, 30, 1, 5, &l3_1t_bpc, &l3_1t_gbs, &ghz_tmp);
    measure_bw(l3_per, 30, nthreads, 5, &l3_all_bpc, &l3_all_gbs, &ghz_tmp);

    double dram_1t_bpc = 0.0, dram_1t_gbs = 0.0;
    double dram_all_bpc = 0.0, dram_all_gbs = 0.0;
    // DRAM rates: at least four times the usable L3.
    size_t dram_1t_bytes = (size_t)(l3_usable * 4.0);
    if (dram_1t_bytes < (128UL << 20)) dram_1t_bytes = 128UL << 20;
    if (dram_1t_bytes > (512UL << 20)) dram_1t_bytes = 512UL << 20;
    size_t dram_per = (size_t)(l3_usable * 4.0) / (size_t)nthreads;
    if (dram_per < (64UL << 20)) dram_per = 64UL << 20;
    if (dram_per > (256UL << 20)) dram_per = 256UL << 20;
    measure_bw(dram_1t_bytes, 2, 1, 3, &dram_1t_bpc, &dram_1t_gbs, &ghz_tmp);
    measure_bw(dram_per, 3, nthreads, 3, &dram_all_bpc, &dram_all_gbs, &ghz_tmp);

    double handoff_1r_bpc = 0.0, handoff_agg_bpc = 0.0;
    measure_handoff(nthreads, (size_t)l2.size_bytes, &handoff_1r_bpc, &handoff_agg_bpc);

    // Row hops out of L3 (resident buffers) and out of DRAM (cold buffers).
    double l3_hop_cy = 0.0, l3_hop_line_cy = 0.0, dram_hop_cy = 0.0, dram_hop_line_cy = 0.0;
    fit_hop(measure_hop(l3_per, 2, 1, nthreads), 2, measure_hop(l3_per, 8, 1, nthreads), 8,
            &l3_hop_cy, &l3_hop_line_cy);
    fit_hop(measure_hop(dram_per, 2, 0, nthreads), 2, measure_hop(dram_per, 8, 0, nthreads), 8,
            &dram_hop_cy, &dram_hop_line_cy);
    // The same hops with one core walking alone: what a single worker pays
    // when the shared level is not contended.
    double l3_hop1_cy = 0.0, l3_hop1_line_cy = 0.0, dram_hop1_cy = 0.0, dram_hop1_line_cy = 0.0;
    fit_hop(measure_hop(l3_per, 2, 1, 1), 2, measure_hop(l3_per, 8, 1, 1), 8,
            &l3_hop1_cy, &l3_hop1_line_cy);
    fit_hop(measure_hop(dram_per, 2, 0, 1), 2, measure_hop(dram_per, 8, 0, 1), 8,
            &dram_hop1_cy, &dram_hop1_line_cy);

    double ghz_mid = measure_allcore_ghz(nthreads);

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

    // The all-core clock of a shared VM drifts within seconds. Report the
    // median of three readings: before, between and after the memory probes.
    double ghz_start = ghz;
    double ghz_end = measure_allcore_ghz(nthreads);
    double ghz_vals[3] = {ghz_start, ghz_mid, ghz_end};
    ghz = median_of(ghz_vals, 3);
    double ghz_min = fmin(ghz_start, fmin(ghz_mid, ghz_end));
    double ghz_max = fmax(ghz_start, fmax(ghz_mid, ghz_end));
    double ghz_spread_pct = (ghz > 0.0) ? (100.0 * (ghz_max - ghz_min) / ghz) : 0.0;
    double l3_retention = (l3.size_bytes > 0) ? (l3_usable / (double)l3.size_bytes) : 1.0;

#if HAVE_AMX_PROBE
    amx_probe_t amx = {0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (has_amx_tile && has_amx_bf16) amx = measure_amx((size_t)l1.size_bytes, (size_t)l2.size_bytes, nthreads);
#endif

    printf("{\n");
    printf("  \"cores\": %d,\n", nthreads);
    printf("  \"ghz\": %.6f,\n", ghz);
    printf("  \"is_virtualized\": %s,\n", is_virtualized ? "true" : "false");
    printf("  \"cpu_vendor\": \"%s\",\n", cpu_vendor);
    printf("  \"cpu_signature\": %u,\n", cpu_signature);
    printf("  \"stability\": {\"ghz_min\": %.6f, \"ghz_max\": %.6f, \"ghz_spread_pct\": %.2f, \"l3_retention\": %.4f},\n",
           ghz_min, ghz_max, ghz_spread_pct, l3_retention);
    printf("  \"vec_regs\": %d,\n", VEC_REGS);
    printf("  \"vec_bytes\": %d,\n", VEC_BYTES);
    printf("  \"fma_units\": 2.0,\n");
    printf("  \"fma_latency\": %.3f,\n", fma_lat);
    printf("  \"tile_eff\": %.4f,\n", tile_eff);
    printf("  \"tile_eff_f32\": %.4f,\n", tile_eff_f32);
    printf("  \"tile_call_oh_cy\": %.2f,\n", tile_call_oh_cy);
    printf("  \"has_avx512f\": %s,\n", has_avx512f ? "true" : "false");
    printf("  \"has_avx512_fp16\": %s,\n", has_avx512fp16 ? "true" : "false");
    printf("  \"has_amx_bf16\": %s,\n", (has_amx_tile && has_amx_bf16) ? "true" : "false");
    printf("  \"has_amx_fp16\": %s,\n", (has_amx_tile && has_amx_fp16) ? "true" : "false");
    printf("  \"l1\": {\"bytes\": %d, \"assoc\": %d, \"line\": %d, \"bpc\": %.4f, \"gbs\": %.2f, \"knee_frac\": %.3f, \"shared_threads\": %d},\n",
           l1.size_bytes, l1.assoc, l1.line_bytes, l1_bpc, l1_gbs, l1_knee, l1.shared_threads);
    printf("  \"l2\": {\"bytes\": %d, \"assoc\": %d, \"line\": %d, \"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f, \"knee_frac\": %.3f, \"shared_threads\": %d},\n",
           l2.size_bytes, l2.assoc, l2.line_bytes, l2_1t_bpc, l2_all_bpc, l2_all_gbs, l2_knee, l2.shared_threads);
    printf("  \"l3\": {\"bytes\": %d, \"eff_bytes\": %.0f, \"assoc\": %d, \"line\": %d, \"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f},\n",
           l3.size_bytes, l3_usable, l3.assoc, l3.line_bytes, l3_1t_bpc, l3_all_bpc, l3_all_gbs);
    printf("  \"footprint_sweep_mb_gbs\": [");
    for (int i = 0; i < n_sweep; i++)
        printf("%s[%.0f, %.1f]", i ? ", " : "", sweep[i].total_bytes / 1048576.0, sweep[i].gbs);
    printf("],\n");
#if HAVE_AMX_PROBE
    if (amx.ok)
        printf("  \"amx\": {\"tdp_cy\": %.2f, \"load_l1_bpc\": %.1f, \"load_l2_bpc\": %.1f, \"load_l2_strided_bpc\": %.1f, \"store_narrow_cy\": %.1f, \"pack_b_cy_per_line\": %.2f, \"allcore_ghz\": %.3f},\n",
               amx.tdp_cy, amx.load_l1_bpc, amx.load_l2_bpc, amx.load_l2_strided_bpc, amx.store_narrow_cy, amx.pack_b_cy_per_line, amx.allcore_ghz);
#endif
    printf("  \"dram\": {\"bpc_1t\": %.4f, \"bpc_all\": %.4f, \"gbs_all\": %.2f},\n",
           dram_1t_bpc, dram_all_bpc, dram_all_gbs);
    printf("  \"coherency\": {\"handoff_bpc\": %.4f, \"handoff_agg_bpc\": %.4f},\n",
           handoff_1r_bpc, handoff_agg_bpc);
    printf("  \"row_hop\": {\"l3_hop_cy\": %.2f, \"l3_line_cy\": %.2f, \"dram_hop_cy\": %.2f, \"dram_line_cy\": %.2f,\n"
           "              \"l3_hop_1t_cy\": %.2f, \"l3_line_1t_cy\": %.2f, \"dram_hop_1t_cy\": %.2f, \"dram_line_1t_cy\": %.2f},\n",
           l3_hop_cy, l3_hop_line_cy, dram_hop_cy, dram_hop_line_cy,
           l3_hop1_cy, l3_hop1_line_cy, dram_hop1_cy, dram_hop1_line_cy);
    printf("  \"tlb\": {\"l1_miss_cy\": %.2f, \"l2_miss_cy\": %.2f},\n",
           dtlb_miss_cy, stlb_miss_cy);
    printf("  \"sync\": {\"fork_warm_ns\": %.1f, \"fork_cold_ns\": %.1f}\n",
           warm_ns, cold_ns);
    printf("}\n");
    return 0;
}
