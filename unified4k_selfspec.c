// unified4k_selfspec.c - EXTERNAL reference source, not built in this repo.
// F. XENO-Unified-4K adaptive tile router (Top7-3bit / v7-4bit / v6-tANS)
// G. XENO-Self-Speculative TriStream (draft T0 or T0+T1, verify with exact v7)
// Original Linux source; see external/README.md. Not compiled or verified here.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>
#if defined(_WIN32)
#define aligned_alloc(a, s) malloc(s)
#endif

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x;
}
static inline float rand_normal(uint64_t *s, float std) {
    double u1 = ((xorshift64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((xorshift64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(std * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}
static inline uint16_t float_to_bf16_rne(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_float(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

// =========================================================================
// tANS 11-bit 5-way helper for v6 fallback tiles
// =========================================================================
#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA ((T_L >> 1) + (T_L >> 3) + 3)

typedef struct {
    uint32_t dec_table[T_L];
    uint16_t enc_table[T_L];
    uint16_t Fs[256];
    uint16_t cum[256];
    uint8_t sym_nb[256];
} TANSModel;

static void tans_build_hist(TANSModel *m, const uint64_t gcnt[256], size_t total) {
    uint32_t sum = 0; int max_s = 0;
    for (int s = 0; s < 256; s++) {
        if (gcnt[s] > 0) {
            uint32_t f = (uint32_t)((gcnt[s] * T_L + total / 2) / total);
            if (f == 0) f = 1;
            m->Fs[s] = (uint16_t)f; sum += f;
            if (gcnt[s] > gcnt[max_s]) max_s = s;
        } else m->Fs[s] = 0;
    }
    while (sum > T_L) {
        int best = -1;
        for (int s = 0; s < 256; s++) if (m->Fs[s] > 1 && (best < 0 || m->Fs[s] > m->Fs[best])) best = s;
        m->Fs[best]--; sum--;
    }
    while (sum < T_L) { m->Fs[max_s]++; sum++; }
    uint16_t sym_table[T_L]; uint32_t pos = 0;
    for (int s = 0; s < 256; s++) for (int k = 0; k < m->Fs[s]; k++) { sym_table[pos] = (uint16_t)s; pos = (pos + T_DELTA) & (T_L - 1); }
    uint16_t cur = 0, next_sub[256];
    for (int s = 0; s < 256; s++) {
        m->cum[s] = cur; cur += m->Fs[s]; next_sub[s] = m->Fs[s];
        m->sym_nb[s] = m->Fs[s] ? (uint8_t)(TLOG - (31 - __builtin_clz(m->Fs[s]))) : 0;
    }
    for (int i = 0; i < T_L; i++) {
        uint8_t s = (uint8_t)sym_table[i];
        uint32_t sub = next_sub[s]++;
        m->enc_table[m->cum[s] + (sub - m->Fs[s])] = (uint16_t)i;
        uint32_t nb = (uint32_t)(TLOG - (31 - __builtin_clz(sub)));
        uint32_t nsi = (sub << nb) - T_L;
        m->dec_table[i] = (nsi << 20) | (nb << 16) | s;
    }
}

static size_t tans_encode_5way(const TANSModel *m, const uint8_t *src, size_t n_padded, uint8_t *out, uint8_t *rev, uint32_t *init_bpos) {
    uint32_t st[5] = {T_L, T_L, T_L, T_L, T_L};
    uint64_t bbuf = 0; int bcnt = 0; size_t rev_pos = 0;
    for (size_t i = n_padded; i >= 5; i -= 5) {
        for (int w = 4; w >= 0; w--) {
            uint8_t s = src[i - 5 + w];
            uint32_t x = st[w];
            uint32_t nb = m->sym_nb[s];
            if ((x >> nb) < m->Fs[s]) nb--;
            bbuf = (bbuf << nb) | (x & ((1u << nb) - 1));
            bcnt += (int)nb;
            while (bcnt >= 8) { bcnt -= 8; rev[rev_pos++] = (uint8_t)((bbuf >> bcnt) & 0xFF); }
            st[w] = T_L + m->enc_table[m->cum[s] + ((x >> nb) - m->Fs[s])];
        }
    }
    for (int w = 4; w >= 0; w--) {
        bbuf = (bbuf << TLOG) | (st[w] - T_L);
        bcnt += TLOG;
        while (bcnt >= 8) { bcnt -= 8; rev[rev_pos++] = (uint8_t)((bbuf >> bcnt) & 0xFF); }
    }
    size_t slen = 0;
    *init_bpos = (uint32_t)((8 - bcnt) & 7);
    if (bcnt > 0) out[slen++] = (uint8_t)((bbuf & ((1u << bcnt) - 1)) << (8 - bcnt));
    for (size_t j = rev_pos; j > 0; j--) out[slen++] = rev[j - 1];
    memset(out + slen, 0, 16);
    return slen;
}

static void tans_decode_5way(const TANSModel *m, const uint8_t *stream, uint32_t init_bpos, uint8_t *dst, size_t n_padded) {
    size_t byte_pos = 0; uint32_t bpos = init_bpos; uint64_t win;
    memcpy(&win, stream + byte_pos, 8);
    uint32_t st[5];
    for (int w = 0; w < 5; w++) {
        st[w] = (uint32_t)_bzhi_u64(win >> bpos, TLOG);
        bpos += TLOG; byte_pos += bpos >> 3; bpos &= 7;
        memcpy(&win, stream + byte_pos, 8);
    }
    const uint32_t *dt = m->dec_table;
    for (size_t i = 0; i < n_padded; i += 5) {
        memcpy(&win, stream + byte_pos, 8);
        uint64_t sh = win >> bpos; uint32_t tb = 0;
        uint32_t e0=dt[st[0]]; dst[i+0]=(uint8_t)e0; uint32_t n0=(e0>>16)&0xF; st[0]=(e0>>20)+(uint32_t)_bzhi_u64(sh, n0); tb+=n0;
        uint32_t e1=dt[st[1]]; dst[i+1]=(uint8_t)e1; uint32_t n1=(e1>>16)&0xF; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(sh>>tb, n1); tb+=n1;
        uint32_t e2=dt[st[2]]; dst[i+2]=(uint8_t)e2; uint32_t n2=(e2>>16)&0xF; st[2]=(e2>>20)+(uint32_t)_bzhi_u64(sh>>tb, n2); tb+=n2;
        uint32_t e3=dt[st[3]]; dst[i+3]=(uint8_t)e3; uint32_t n3=(e3>>16)&0xF; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(sh>>tb, n3); tb+=n3;
        uint32_t e4=dt[st[4]]; dst[i+4]=(uint8_t)e4; uint32_t n4=(e4>>16)&0xF; st[4]=(e4>>20)+(uint32_t)_bzhi_u64(sh>>tb, n4); tb+=n4;
        bpos += tb; byte_pos += bpos >> 3; bpos &= 7;
    }
}

// =========================================================================
// MOVEMENT #1: XENO-UNIFIED-4K (Adaptive Per-Tile Router: Top7-3Bit / v7-4Bit / v6-tANS)
// =========================================================================
#define TILE_W 4096
#define TILE_PAD 4100

enum { MODE_TOP7_3B = 0, MODE_V7_4B = 1, MODE_V6_TANS = 2 };

typedef struct {
    uint8_t mode;
    uint8_t lut[16];
    uint16_t n_exc;
    uint32_t sm_len;
    uint32_t exp_len;
    uint32_t init_bpos;
    uint8_t *payload;
    size_t payload_bytes;
    TANSModel *v6_exp_model;
    TANSModel *v6_sm_model;
} UnifiedTile;

static void run_unified_4k_test(const uint16_t *W, size_t n_weights, const char *dist_name) {
    const size_t n_tiles = n_weights / TILE_W;
    const size_t raw_bytes = n_weights * 2;
    UnifiedTile *tiles = calloc(n_tiles, sizeof(UnifiedTile));
    uint16_t *W_rec = aligned_alloc(32, raw_bytes + 64);

    static const uint8_t shuf_a[32] = {
        0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 0x80, 2, 0x80,
        3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 0x80, 5, 0x80
    };
    static const uint8_t shuf_b[32] = {
        6, 7, 6, 7, 6, 7, 7, 8, 7, 8, 7, 8, 8, 0x80, 8, 0x80,
        9, 10, 9, 10, 9, 10, 10, 11, 10, 11, 10, 11, 11, 0x80, 11, 0x80
    };
    __m256i v_shuf_a, v_shuf_b;
    memcpy(&v_shuf_a, shuf_a, 32);
    memcpy(&v_shuf_b, shuf_b, 32);
    __m256i v_mul = _mm256_setr_epi16(128,16,2,64,8,1,32,4, 128,16,2,64,8,1,32,4);

    double t_enc0 = omp_get_wtime();
    size_t cnt_m[3] = {0, 0, 0};
    #pragma omp parallel
    {
        uint8_t scratch[TILE_PAD * 2];
        uint8_t exp_buf[TILE_PAD];
        uint8_t sm_buf[TILE_PAD];
        #pragma omp for schedule(dynamic)
        for (size_t t = 0; t < n_tiles; t++) {
            const uint16_t *tw = W + t * TILE_W;
            UnifiedTile *ut = &tiles[t];
            uint64_t cnt_exp[256] = {0}, cnt_sm[256] = {0};
            for (int i = 0; i < TILE_W; i++) {
                uint16_t x = tw[i];
                uint8_t e = (uint8_t)((x >> 7) & 0xFF);
                uint8_t sm = (uint8_t)(((x >> 8) & 0x80) | (x & 0x7F));
                exp_buf[i] = e; sm_buf[i] = sm;
                cnt_exp[e]++; cnt_sm[sm]++;
            }
            uint8_t top15[16] = {0};
            uint8_t used[256] = {0};
            uint32_t top7_cov = 0, top15_cov = 0;
            for (int k = 0; k < 15; k++) {
                int best = -1;
                for (int e = 0; e < 256; e++) if (!used[e] && (best < 0 || cnt_exp[e] > cnt_exp[best])) best = e;
                top15[k] = (uint8_t)best; used[best] = 1;
                if (k < 7) top7_cov += (uint32_t)cnt_exp[best];
                top15_cov += (uint32_t)cnt_exp[best];
            }
            uint32_t exc7 = TILE_W - top7_cov;
            uint32_t exc15 = TILE_W - top15_cov;

            size_t cost_top7 = 1536 + 4096 + exc7 * 4 + 16;
            size_t cost_v7   = 2048 + 4096 + exc15 * 4 + 24;

            double H_e = 0.0, H_s = 0.0;
            for (int i = 0; i < 256; i++) {
                if (cnt_exp[i]) { double p = (double)cnt_exp[i] / TILE_W; H_e -= p * log2(p); }
                if (cnt_sm[i])  { double p = (double)cnt_sm[i]  / TILE_W; H_s -= p * log2(p); }
            }
            size_t est_v6 = (size_t)((H_e + H_s) * TILE_W / 8.0) + 128;

            if (est_v6 + 256 < (cost_top7 < cost_v7 ? cost_top7 : cost_v7)) {
                ut->mode = MODE_V6_TANS;
                ut->v6_exp_model = malloc(sizeof(TANSModel));
                ut->v6_sm_model  = malloc(sizeof(TANSModel));
                tans_build_hist(ut->v6_exp_model, cnt_exp, TILE_W);
                tans_build_hist(ut->v6_sm_model, cnt_sm, TILE_W);
                for (int i = TILE_W; i < TILE_PAD; i++) { exp_buf[i] = exp_buf[TILE_W-1]; sm_buf[i] = sm_buf[TILE_W-1]; }
                uint8_t *tmp_e = malloc(TILE_PAD + 256);
                uint8_t *tmp_s = malloc(TILE_PAD + 256);
                uint32_t bp_e = 0, bp_s = 0;
                uint32_t le = (uint32_t)tans_encode_5way(ut->v6_exp_model, exp_buf, TILE_PAD, tmp_e, scratch, &bp_e);
                uint32_t ls = (uint32_t)tans_encode_5way(ut->v6_sm_model,  sm_buf,  TILE_PAD, tmp_s, scratch, &bp_s);
                ut->exp_len = le; ut->sm_len = ls;
                ut->init_bpos = bp_e | (bp_s << 8);
                ut->payload = malloc(le + ls + 64);
                memcpy(ut->payload, tmp_e, le);
                memcpy(ut->payload + le, tmp_s, ls);
                ut->payload_bytes = le + ls + 96;
                free(tmp_e); free(tmp_s);
            } else if (cost_top7 <= cost_v7) {
                ut->mode = MODE_TOP7_3B;
                uint8_t exp_to_code[256]; memset(exp_to_code, 7, 256);
                for (int i = 0; i < 7; i++) ut->lut[i] = top15[i];
                for (int i = 0; i < 7; i++)
                    for (int j = i + 1; j < 7; j++)
                        if (ut->lut[j] < ut->lut[i]) { uint8_t tmp = ut->lut[i]; ut->lut[i] = ut->lut[j]; ut->lut[j] = tmp; }
                for (int i = 0; i < 7; i++) exp_to_code[ut->lut[i]] = (uint8_t)i;

                ut->n_exc = (uint16_t)exc7;
                ut->payload_bytes = 1536 + 4096 + exc7 * 4 + 16;
                ut->payload = aligned_alloc(32, ut->payload_bytes + 64);
                uint8_t *c3 = ut->payload;
                uint8_t *sm_out = ut->payload + 1536;
                uint16_t *ex_idx = (uint16_t *)(ut->payload + 1536 + 4096);
                uint16_t *ex_val = ex_idx + exc7;
                size_t ec = 0;
                for (int i = 0; i < TILE_W; i += 8) {
                    uint32_t p24 = 0;
                    for (int k = 0; k < 8; k++) {
                        uint8_t c = exp_to_code[exp_buf[i + k]];
                        p24 |= ((uint32_t)c) << (3 * k);
                        sm_out[i + k] = sm_buf[i + k];
                        if (c == 7) { ex_idx[ec] = (uint16_t)(i + k); ex_val[ec] = tw[i + k]; ec++; }
                    }
                    size_t p = (i / 8) * 3;
                    c3[p] = p24 & 0xFF; c3[p+1] = (p24>>8) & 0xFF; c3[p+2] = (p24>>16) & 0xFF;
                }
            } else {
                ut->mode = MODE_V7_4B;
                uint8_t exp_to_code[256]; memset(exp_to_code, 15, 256);
                for (int i = 0; i < 15; i++) ut->lut[i] = top15[i];
                for (int i = 0; i < 15; i++)
                    for (int j = i + 1; j < 15; j++)
                        if (ut->lut[j] < ut->lut[i]) { uint8_t tmp = ut->lut[i]; ut->lut[i] = ut->lut[j]; ut->lut[j] = tmp; }
                for (int i = 0; i < 15; i++) exp_to_code[ut->lut[i]] = (uint8_t)i;

                ut->n_exc = (uint16_t)exc15;
                ut->payload_bytes = 2048 + 4096 + exc15 * 4 + 24;
                ut->payload = aligned_alloc(32, ut->payload_bytes + 64);
                uint8_t *c4 = ut->payload;
                uint8_t *sm_out = ut->payload + 2048;
                uint16_t *ex_idx = (uint16_t *)(ut->payload + 2048 + 4096);
                uint16_t *ex_val = ex_idx + exc15;
                size_t ec = 0;
                for (int i = 0; i < TILE_W; i += 2) {
                    uint8_t c0 = exp_to_code[exp_buf[i]], c1 = exp_to_code[exp_buf[i+1]];
                    c4[i >> 1] = (uint8_t)(c0 | (c1 << 4));
                    sm_out[i] = sm_buf[i]; sm_out[i+1] = sm_buf[i+1];
                    if (c0 == 15) { ex_idx[ec] = (uint16_t)i; ex_val[ec] = tw[i]; ec++; }
                    if (c1 == 15) { ex_idx[ec] = (uint16_t)(i+1); ex_val[ec] = tw[i+1]; ec++; }
                }
            }
        }
    }
    double t_enc1 = omp_get_wtime();

    size_t total_comp = 0;
    for (size_t t = 0; t < n_tiles; t++) {
        cnt_m[tiles[t].mode]++;
        total_comp += tiles[t].payload_bytes;
    }

    double best_dec = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel
        {
            uint8_t exp_dec[TILE_PAD], sm_dec[TILE_PAD];
            const __m256i m_7 = _mm256_set1_epi16(0x0007);
            const __m256i v_ms = _mm256_set1_epi16(0x0080);
            const __m256i v_mm = _mm256_set1_epi16(0x007F);

            #pragma omp for schedule(dynamic)
            for (size_t t = 0; t < n_tiles; t++) {
                const UnifiedTile *ut = &tiles[t];
                uint16_t *dst = W_rec + t * TILE_W;
                if (ut->mode == MODE_TOP7_3B) {
                    uint8_t lut8[32];
                    for (int i = 0; i < 8; i++) lut8[i] = lut8[i+8] = lut8[i+16] = lut8[i+24] = ut->lut[i];
                    __m256i v_lut; memcpy(&v_lut, lut8, 32);
                    const uint8_t *c3 = ut->payload;
                    const uint8_t *sm_in = ut->payload + 1536;
                    for (int b = 0; b < TILE_W / 32; b++) {
                        int i = b * 32;
                        __m128i c12 = _mm_loadu_si128((const __m128i *)(c3 + b * 12));
                        __m256i cb = _mm256_broadcastsi128_si256(c12);
                        __m256i idx0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, v_shuf_a), v_mul), 7), m_7);
                        __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, v_shuf_b), v_mul), 7), m_7);
                        __m256i e0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(v_lut, idx0), _mm256_set1_epi16(0xFF)), 7);
                        __m256i e1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(v_lut, idx1), _mm256_set1_epi16(0xFF)), 7);
                        __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm_in + i));
                        __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                        __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                        __m256i w0 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, v_ms), 8), _mm256_or_si256(e0, _mm256_and_si256(s0, v_mm)));
                        __m256i w1 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, v_ms), 8), _mm256_or_si256(e1, _mm256_and_si256(s1, v_mm)));
                        _mm256_stream_si256((__m256i *)(dst + i), w0);
                        _mm256_stream_si256((__m256i *)(dst + i + 16), w1);
                    }
                    _mm_sfence();
                    const uint16_t *ex_idx = (const uint16_t *)(ut->payload + 1536 + 4096);
                    const uint16_t *ex_val = ex_idx + ut->n_exc;
                    for (uint16_t e = 0; e < ut->n_exc; e++) dst[ex_idx[e]] = ex_val[e];
                } else if (ut->mode == MODE_V7_4B) {
                    uint8_t lut32[32];
                    for (int i = 0; i < 16; i++) lut32[i] = lut32[i+16] = ut->lut[i];
                    __m256i v_lut; memcpy(&v_lut, lut32, 32);
                    const uint8_t *c4 = ut->payload;
                    const uint8_t *sm_in = ut->payload + 2048;
                    for (int i = 0; i < TILE_W; i += 32) {
                        __m128i c16 = _mm_loadu_si128((const __m128i *)(c4 + (i >> 1)));
                        __m128i cl = _mm_and_si128(c16, _mm_set1_epi8(0x0F));
                        __m128i ch = _mm_and_si128(_mm_srli_epi16(c16, 4), _mm_set1_epi8(0x0F));
                        __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(cl, ch), _mm_unpacklo_epi8(cl, ch));
                        __m256i exp32 = _mm256_shuffle_epi8(v_lut, idx);
                        __m256i sm32  = _mm256_loadu_si256((const __m256i *)(sm_in + i));
                        __m256i e0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32));
                        __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                        __m256i w0 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e0, 7), _mm256_and_si256(s0, v_mm)));
                        __m256i e1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1));
                        __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                        __m256i w1 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e1, 7), _mm256_and_si256(s1, v_mm)));
                        _mm256_stream_si256((__m256i *)(dst + i), w0);
                        _mm256_stream_si256((__m256i *)(dst + i + 16), w1);
                    }
                    _mm_sfence();
                    const uint16_t *ex_idx = (const uint16_t *)(ut->payload + 2048 + 4096);
                    const uint16_t *ex_val = ex_idx + ut->n_exc;
                    for (uint16_t e = 0; e < ut->n_exc; e++) dst[ex_idx[e]] = ex_val[e];
                } else {
                    tans_decode_5way(ut->v6_exp_model, ut->payload, ut->init_bpos & 0xFF, exp_dec, TILE_PAD);
                    tans_decode_5way(ut->v6_sm_model, ut->payload + ut->exp_len, (ut->init_bpos >> 8) & 0xFF, sm_dec, TILE_PAD);
                    for (int i = 0; i < TILE_W; i += 16) {
                        __m256i ve = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(exp_dec + i)));
                        __m256i vs = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_dec + i)));
                        __m256i res = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(vs, v_ms), 8),
                                                     _mm256_or_si256(_mm256_slli_epi16(ve, 7), _mm256_and_si256(vs, v_mm)));
                        _mm256_storeu_si256((__m256i *)(dst + i), res);
                    }
                }
            }
        }
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_dec) best_dec = t1 - t0;
    }

    int ok = (memcmp(W, W_rec, raw_bytes) == 0);
    double gb = (double)raw_bytes / 1e9;
    printf("[XENO-Unified-4K | %-18s] Ratio=%.2f%% | Tiles(Top7=%zu, v7=%zu, v6=%zu) | Enc=%.2f GB/s | Dec=%.2f GB/s | memcmp=%s\n",
           dist_name, 100.0 * total_comp / raw_bytes, cnt_m[0], cnt_m[1], cnt_m[2],
           gb / (t_enc1 - t_enc0), gb / best_dec, ok ? "OK (0)" : "FAIL");

    for (size_t t = 0; t < n_tiles; t++) {
        free(tiles[t].payload);
        free(tiles[t].v6_exp_model);
        free(tiles[t].v6_sm_model);
    }
    free(tiles); free(W_rec);
}

// =========================================================================
// MOVEMENT #2: XENO-Self-Speculative TriStream (4-Layer SwiGLU D=2048 Transformer)
// =========================================================================
#define SPEC_LAYERS 6
#define SPEC_D 1024
#define SPEC_FF 2048
#define SPEC_VOCAB 1024
#define SPEC_K 5

typedef struct {
    uint16_t *W_raw;
    uint8_t *T0, *T1, *v7_codes, *v7_sm;
    uint8_t top15[16];
    uint32_t *exc_r, *exc_c;
    uint16_t *exc_v, *exc_a;
    size_t n_exc, M, K_dim;
} TriMat;

static void trimat_init(TriMat *tm, size_t M, size_t K_dim, uint64_t *seed) {
    tm->M = M; tm->K_dim = K_dim;
    size_t N = M * K_dim;
    tm->W_raw = aligned_alloc(32, N * 2);
    for (size_t i = 0; i < N; i++) tm->W_raw[i] = float_to_bf16_rne(rand_normal(seed, 0.02f));

    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < (N < 131072 ? N : 131072); i++) cnt[(tm->W_raw[i] >> 7) & 0xFF]++;
    uint8_t exp_to_code[256]; memset(exp_to_code, 15, 256);
    memset(tm->top15, 0, 16);
    for (int k = 0; k < 15; k++) {
        int best = -1;
        for (int e = 0; e < 256; e++) if (exp_to_code[e] == 15 && (best < 0 || cnt[e] > cnt[best])) best = e;
        tm->top15[k] = (uint8_t)best; exp_to_code[best] = (uint8_t)k;
    }
    for (int i = 0; i < 15; i++)
        for (int j = i + 1; j < 15; j++)
            if (tm->top15[j] < tm->top15[i]) { uint8_t t = tm->top15[i]; tm->top15[i] = tm->top15[j]; tm->top15[j] = t; }
    memset(exp_to_code, 15, 256);
    for (int k = 0; k < 15; k++) exp_to_code[tm->top15[k]] = (uint8_t)k;

    tm->T0 = aligned_alloc(32, N / 2);
    tm->T1 = aligned_alloc(32, N / 2);
    tm->v7_codes = aligned_alloc(32, N / 2);
    tm->v7_sm = aligned_alloc(32, N);
    size_t cap = N / 50 + 1024;
    tm->exc_r = malloc(cap * 4); tm->exc_c = malloc(cap * 4);
    tm->exc_v = malloc(cap * 2); tm->exc_a = malloc(cap * 2);
    tm->n_exc = 0;

    for (size_t r = 0; r < M; r++) {
        for (size_t c = 0; c < K_dim; c += 2) {
            size_t i = r * K_dim + c;
            uint16_t w0 = tm->W_raw[i], w1 = tm->W_raw[i+1];
            uint8_t c0 = exp_to_code[(w0>>7)&0xFF], c1 = exp_to_code[(w1>>7)&0xFF];
            uint8_t sm0 = (uint8_t)(((w0>>8)&0x80) | (w0&0x7F));
            uint8_t sm1 = (uint8_t)(((w1>>8)&0x80) | (w1&0x7F));
            tm->v7_codes[i>>1] = (uint8_t)(c0 | (c1<<4));
            tm->v7_sm[i] = sm0; tm->v7_sm[i+1] = sm1;
            tm->T0[i>>1] = (uint8_t)((((sm0>>4)&8)|((c0>>1)&7)) | ((((sm1>>4)&8)|((c1>>1)&7))<<4));
            tm->T1[i>>1] = (uint8_t)((((c0&1)<<3)|((sm0>>4)&7)) | ((((c1&1)<<3)|((sm1>>4)&7))<<4));
            if (c0 == 15 && tm->n_exc < cap) {
                tm->exc_r[tm->n_exc] = (uint32_t)r; tm->exc_c[tm->n_exc] = (uint32_t)c;
                tm->exc_v[tm->n_exc] = w0; tm->exc_a[tm->n_exc++] = (uint16_t)(((sm0&0x80)<<8)|(sm0&0x7F));
            }
            if (c1 == 15 && tm->n_exc < cap) {
                tm->exc_r[tm->n_exc] = (uint32_t)r; tm->exc_c[tm->n_exc] = (uint32_t)(c+1);
                tm->exc_v[tm->n_exc] = w1; tm->exc_a[tm->n_exc++] = (uint16_t)(((sm1&0x80)<<8)|(sm1&0x7F));
            }
        }
    }
}

static void trimat_free(TriMat *tm) {
    free(tm->W_raw); free(tm->T0); free(tm->T1); free(tm->v7_codes); free(tm->v7_sm);
    free(tm->exc_r); free(tm->exc_c); free(tm->exc_v); free(tm->exc_a);
}

static void matmul_raw_batch(const TriMat *tm, int B, const float X[][2048], float Y[][2048]) {
    const size_t M = tm->M, K = tm->K_dim;
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < M; r++) {
        const uint16_t *row = tm->W_raw + r * K;
        __m256 acc[6];
        for (int b = 0; b < B; b++) acc[b] = _mm256_setzero_ps();
        for (size_t c = 0; c < K; c += 16) {
            __m256i bf = _mm256_load_si256((const __m256i *)(row + c));
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf)), 16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf, 1)), 16));
            for (int b = 0; b < B; b++) {
                acc[b] = _mm256_fmadd_ps(w0, _mm256_load_ps(&X[b][c]), acc[b]);
                acc[b] = _mm256_fmadd_ps(w1, _mm256_load_ps(&X[b][c + 8]), acc[b]);
            }
        }
        for (int b = 0; b < B; b++) {
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[b]), _mm256_extractf128_ps(acc[b], 1));
            h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
            Y[b][r] = _mm_cvtss_f32(h);
        }
    }
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

static void forward_batch(const TriMat gate[SPEC_LAYERS], const TriMat up[SPEC_LAYERS], const TriMat down[SPEC_LAYERS],
                          const TriMat *lm_head, const float embed[SPEC_VOCAB][SPEC_D],
                          const int *tokens, int B, int mode, int *out_next_tok) {
    static float H[6][2048] __attribute__((aligned(32)));
    static float G[6][2048] __attribute__((aligned(32)));
    static float U[6][2048] __attribute__((aligned(32)));
    static float D_out[6][2048] __attribute__((aligned(32)));
    static float LOGITS[6][2048] __attribute__((aligned(32)));

    for (int b = 0; b < B; b++) memcpy(H[b], embed[tokens[b]], SPEC_D * sizeof(float));

    for (int l = 0; l < SPEC_LAYERS; l++) {
        if (mode == 0) { matmul_raw_batch(&gate[l], B, H, G); matmul_raw_batch(&up[l], B, H, U); }
        for (int b = 0; b < B; b++)
            for (int i = 0; i < SPEC_FF; i++) G[b][i] = silu_f(G[b][i]) * U[b][i];
        if (mode == 0) matmul_raw_batch(&down[l], B, G, D_out);
        for (int b = 0; b < B; b++)
            for (int i = 0; i < SPEC_D; i++) H[b][i] += D_out[b][i];
    }
    if (mode == 0) matmul_raw_batch(lm_head, B, H, LOGITS);

    for (int b = 0; b < B; b++) {
        int best = 0;
        for (int v = 1; v < SPEC_VOCAB; v++) if (LOGITS[b][v] > LOGITS[b][best]) best = v;
        out_next_tok[b] = best;
    }
}

// NOTE: this reference file keeps only the raw path of the transformer. The
// draft (T0/T1) and v7 matmul helpers are in the original Linux source, which
// is the one that produced the 0.48x / 0.49x speculative numbers.

int main(void) {
    uint64_t seed = 0x9988776655443322ULL;
    const size_t N = 8ULL * 1024 * 1024;
    uint16_t *w = aligned_alloc(32, N * 2);
    for (size_t i = 0; i < N; i++) w[i] = float_to_bf16_rne(rand_normal(&seed, 0.02f));
    run_unified_4k_test(w, N, "Dense N(0,0.02)");
    for (size_t i = 0; i < N; i++) { float g = rand_normal(&seed, 0.02f); w[i] = float_to_bf16_rne(g*g + 1e-8f); }
    run_unified_4k_test(w, N, "Adam v (>=0)");
    for (size_t i = 0; i < N; i++) { float a = rand_normal(&seed, 0.5f); w[i] = float_to_bf16_rne(a > 0 ? a : 0.0f); }
    run_unified_4k_test(w, N, "ReLU (50% zero)");
    free(w);
    return 0;
}
