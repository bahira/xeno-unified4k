// unified4k_bw_aware.c - REIMPLEMENTATION written in this repo, not the external original.
// Reconstructs the bandwidth-aware tile router from docs/XENO_WILD.md (F): the
// same per-tile statistics as the entropy router, but the mode choice minimizes
// bytes + BW_WEIGHT * estimated decode cost instead of bytes alone.
// This is a cost-model simulation only: it does not encode or decode tiles, so
// the ratios are estimates, not measured codec output.
// Build: gcc -O2 unified4k_bw_aware.c -o unified4k_bw_aware -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TILE_W 4096

enum { MODE_TOP7 = 0, MODE_V7 = 1, MODE_V6 = 2 };
static const char *mode_name[3] = { "Top7-3bit", "v7-4bit", "v6-tANS" };
// Relative decode cost per byte: v6 is serial 5-way tANS, the others are SIMD.
static const double decode_weight[3] = { 1.0, 1.15, 3.5 };

static uint64_t seed = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xs(void) {
    uint64_t x = seed; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return seed = x;
}
static inline float normal(void) {
    double u1 = ((xs() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((xs() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}
static inline uint16_t bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}

static void gen_tile(uint16_t *w, int dist) {
    for (int i = 0; i < TILE_W; i++) {
        float v;
        if (dist == 0)      v = normal() * 0.02f;                 // dense
        else if (dist == 1) { float g = normal() * 0.02f; v = g * g; } // Adam v >= 0
        else if (dist == 2) { float a = normal() * 0.5f; v = a > 0 ? a : 0.0f; } // ReLU
        else                v = (i & 1) ? normal() * 0.02f : 0.0f; // mixed
        w[i] = bf16(v);
    }
}

typedef struct { size_t bytes[3]; } TileCost;

static void tile_costs(const uint16_t *w, TileCost *tc, int *best_ent, int *best_bw) {
    uint64_t cnt_e[256] = {0}, cnt_s[256] = {0};
    for (int i = 0; i < TILE_W; i++) {
        cnt_e[(w[i] >> 7) & 0xFF]++;
        cnt_s[((w[i] >> 8) & 0x80) | (w[i] & 0x7F)]++;
    }
    uint64_t c[256];
    memcpy(c, cnt_e, sizeof c);
    uint32_t top7 = 0, top15 = 0;
    for (int k = 0; k < 15; k++) {
        int b = 0;
        for (int e = 1; e < 256; e++) if (c[e] > c[b]) b = e;
        if (k < 7) top7 += (uint32_t)c[b];
        top15 += (uint32_t)c[b];
        c[b] = 0;
    }
    uint32_t exc7 = TILE_W - top7, exc15 = TILE_W - top15;
    double H_e = 0.0, H_s = 0.0;
    for (int i = 0; i < 256; i++) {
        if (cnt_e[i]) { double p = (double)cnt_e[i] / TILE_W; H_e -= p * log2(p); }
        if (cnt_s[i]) { double p = (double)cnt_s[i] / TILE_W; H_s -= p * log2(p); }
    }
    tc->bytes[MODE_TOP7] = 1536 + 4096 + 4 * exc7 + 16;
    tc->bytes[MODE_V7]   = 2048 + 4096 + 4 * exc15 + 24;
    tc->bytes[MODE_V6]   = (size_t)((H_e + H_s) * TILE_W / 8.0) + 128;

    int be = 0, bb = 0;
    for (int m = 1; m < 3; m++) {
        if (tc->bytes[m] < tc->bytes[be]) be = m;
        if (tc->bytes[m] * decode_weight[m] < tc->bytes[bb] * decode_weight[bb]) bb = m;
    }
    *best_ent = be; *best_bw = bb;
}

static void run(const char *name, int dist) {
    const size_t n_tiles = 64; // 64 * 4096 weights = 256 K weights = 512 KiB
    const size_t raw = n_tiles * TILE_W * 2;
    size_t bytes_ent = 0, bytes_bw = 0, cost_ent = 0, cost_bw = 0;
    int cnt_ent[3] = {0}, cnt_bw[3] = {0};
    uint16_t *w = malloc(TILE_W * 2);
    for (size_t t = 0; t < n_tiles; t++) {
        gen_tile(w, dist);
        TileCost tc; int be, bb;
        tile_costs(w, &tc, &be, &bb);
        bytes_ent += tc.bytes[be]; cnt_ent[be]++;
        bytes_bw  += tc.bytes[bb]; cnt_bw[bb]++;
        cost_ent  += (size_t)(tc.bytes[be] * decode_weight[be]);
        cost_bw   += (size_t)(tc.bytes[bb] * decode_weight[bb]);
    }
    free(w);
    printf("[%-14s] entropy: %.2f%% (Top7=%d v7=%d v6=%d, cost=%zu) | "
           "bw-aware: %.2f%% (Top7=%d v7=%d v6=%d, cost=%zu)\n",
           name, 100.0 * bytes_ent / raw, cnt_ent[0], cnt_ent[1], cnt_ent[2], cost_ent,
           100.0 * bytes_bw / raw, cnt_bw[0], cnt_bw[1], cnt_bw[2], cost_bw);
    (void)mode_name;
}

int main(void) {
    run("Dense", 0);
    run("Adam v", 1);
    run("ReLU", 2);
    run("Mixed", 3);
    return 0;
}
