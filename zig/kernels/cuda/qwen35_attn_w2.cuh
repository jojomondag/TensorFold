// Local patch (engine-1.2.10-decode, TF_QWEN_DECODE_DISPATCH): attn_rows_w2, decode attention with a warp a 16-line m-tile
// and the keys staged by cp.async; the same bits as attn_rows (tf_q35_attn_rows8_whole), checked bitwise in
// tools/decode-bench/kd/kd2.cu and by TF_QWEN_DECODE_VERIFY=1. Whole e4m3 layout only.
#pragma once
namespace tf_q35_tc {
template <int THREADS>
struct WholeFp8TilesKRaw {
    static constexpr bool paged_layout = false;
    static constexpr int PER = TK * 16 / THREADS;
    TileStore s;
    uint4* raw;  // [TK][16] codes of the next tile's keys
    const unsigned char *K, *V;
    const float *KS, *VS;
    uint4 vr[PER];
    float sr;
    __device__ WholeFp8TilesKRaw(TileStore store, uint4* raw_, const Seg& sg, int layer, int kvh) : s(store), raw(raw_) {
        K = reinterpret_cast<const unsigned char*>(sg.kv) + (size_t)layer * 2 * kvh * sg.cap * (HD + 4);
        V = K + (size_t)kvh * sg.cap * HD;
        KS = reinterpret_cast<const float*>(V + (size_t)kvh * sg.cap * HD);
        VS = KS + (size_t)kvh * sg.cap;
    }
    template <class Row>
    __device__ void fetch(int t0, Row row) {
        const int tid = threadIdx.x, part = tid & 15;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int u = (tid >> 4) + THREADS / 16 * i;
            const int r = row(t0 + u);
            vr[i] = make_uint4(0u, 0u, 0u, 0u);
            qmm_frag::cp16z(raw + u * 16 + part, K + (size_t)(r >= 0 ? r : 0) * HD + part * 16, r >= 0);
            if (r >= 0) vr[i] = *reinterpret_cast<const uint4*>(V + (size_t)r * HD + part * 16);
        }
        qmm_frag::commit();
        const int r = row(t0 + (tid & 31));
        sr = 0.0f;
        if (tid < 64 && r >= 0) sr = (tid < 32 ? KS : VS)[r];
    }
    // the caller has passed a barrier after waiting for the copies (wait_keys + __syncthreads)
    __device__ void put(bool keys) {
        const int tid = threadIdx.x, part = tid & 15;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int u = (tid >> 4) + THREADS / 16 * i;
            if (keys) widen16(raw[u * 16 + part], &s.kt[swz(u, 2 * part)], &s.kt[swz(u, 2 * part + 1)]);
            widen16(vr[i], &s.vt[swz(u, 2 * part)], &s.vt[swz(u, 2 * part + 1)]);
        }
        if (keys && tid < 32) s.ksc[tid] = sr;
        else if (tid >= 32 && tid < 64) s.vsc[tid - 32] = sr;
    }
    __device__ static void wait_keys() { qmm_frag::wait<0>(); }
    __device__ const uint4* keys() const { return s.kt; }
    __device__ const uint4* values() const { return s.vt; }
    __device__ float kscale(int u) const { return s.ksc[u]; }
    __device__ float vscale(int u) const { return s.vsc[u]; }
    __device__ float key_scale(int r) const { return KS[r]; }
};
// Local patch (engine-1.2.10-decode): attn_rows with a warp a 16-line m-tile over both key halves and all 256 value
// dims, so a tile's softmax needs no exchange between warps (two block barriers a tile, for the staging) and MT m-tiles
// take MT warps. Every line's arithmetic is attn_rows': the same scores mma chain per half, the same per-half max and
// sum reductions (thread order, xor 1 then 2, half 0 then half 1), alpha, p * vscale rounded to bf16, and the values
// mma per output fragment in key order. JOIN is not taken here.
template <int MT, class Tiles, bool JOIN = false>
__device__ __forceinline__ void attn_rows_w2(TileStore store, Geo geo, const __nv_bfloat16* __restrict__ Q, const Seg* __restrict__ segs,
                                                                      const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc, int layer,
                                                                      const int* __restrict__ P, float scale, int total,
                                                                      float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO) {
    constexpr int LINES = 16 * MT, NT = HD / 8;  // a warp's lines take every value fragment
    __shared__ __align__(16) __nv_bfloat16 pt[LINES][TK + 8];
    __shared__ int r_k0[32], r_k1[32], r_seg[32], r_ck[32];
    __shared__ int r_p0[32];         // JOIN: a paged row's first page over its chunk
    __shared__ unsigned r_mate[32];  // JOIN: row i's class when it leads
    __shared__ Ancestor r_anc[32];
    const int QH = geo.qh, KVH = geo.kvh, G = QH / KVH, RB = LINES / G;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int c = blockIdx.y, h = blockIdx.z, m0 = blockIdx.x * RB;
    if (c >= MAXCH) return;
    // the group's rows of long streams (a short stream's rows are attn_one's)
    if (tid < RB) {
        const int m = m0 + tid;
        r_seg[tid] = -1;
        if constexpr (JOIN) r_p0[tid] = -1;
        if (m < total && !past_rows(P, m) && segs[rowseg[m]].len >= GROUP_LEN) {
            const Seg sg = segs[rowseg[m]];
            const Ancestor anc = rowanc[m];
            const int keys = sg.len + rows_seen(anc), ck = chunk_keys(keys);
            r_seg[tid] = rowseg[m];
            r_ck[tid] = ck;
            r_k0[tid] = c * ck;
            r_k1[tid] = min(c * ck + ck, keys);
            r_anc[tid] = anc;
            if constexpr (JOIN) r_p0[tid] = first_page<Tiles>(sg, r_k0[tid], r_k1[tid]);
        }
    }
    // JOIN: row tid's class when it leads (its stream's rows of its width, another's on the same pages)
    if constexpr (JOIN) {
        __syncwarp();
        if (tid < RB && r_seg[tid] >= 0) {
            unsigned mate = 0;
            for (int j = tid; j < RB; j++)
                if (r_seg[j] >= 0 && r_ck[j] == r_ck[tid] &&
                    (r_seg[j] == r_seg[tid] ||
                     (r_p0[j] >= 0 && r_p0[j] == r_p0[tid] && same_pages<Tiles>(segs, r_seg[tid], r_seg[j], r_k0[tid], r_k1[tid], r_k1[j]))))
                    mate |= 1u << j;
            r_mate[tid] = mate;
        }
    }
    __syncthreads();
    {
        bool any = false;
        for (int j = 0; j < RB; j++) any |= r_seg[j] >= 0;
        if (!any) return;
    }
    // this warp's m16 tile (lines 16 mt on) and key half for the scores; its query fragments, zero past the rows
    const int mt = warp;
    uint32_t qa[HD / 16][4];
    {
        const int l0 = 16 * mt + g, l1 = l0 + 8;
        const int j0 = l0 / G, j1 = l1 / G;
        const bool in0 = j0 < RB && r_seg[j0] >= 0, in1 = j1 < RB && r_seg[j1] >= 0;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Q + ((size_t)(m0 + j0) * QH + h * G + l0 % G) * HD);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Q + ((size_t)(m0 + j1) * QH + h * G + l1 % G) * HD);
#pragma unroll
        for (int k = 0; k < HD / 16; k++) {
            qa[k][0] = in0 ? q0[8 * k + qd] : 0u;
            qa[k][1] = in1 ? q1[8 * k + qd] : 0u;
            qa[k][2] = in0 ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = in1 ? q1[8 * k + qd + 4] : 0u;
        }
    }
    for (unsigned done = 0;;) {
        // a class: the group's rows left of one stream and chunk width, so their chunk starts at one logical key
        int lead = -1;
        for (int j = 0; j < RB && lead < 0; j++)
            if (r_seg[j] >= 0 && !(done >> j & 1)) lead = j;
        if (lead < 0) break;
        unsigned cls = 0;
        int kend = 0;
        for (int j = lead; j < RB; j++)
            if (JOIN ? !(done >> j & 1) && (r_mate[lead] >> j & 1) : r_seg[j] == r_seg[lead] && r_ck[j] == r_ck[lead]) {
                cls |= 1u << j;
                kend = max(kend, r_k1[j]);
            }
        done |= cls;
        const int k0 = r_k0[lead];
        const Seg sg = segs[r_seg[lead]];
        __shared__ __align__(16) uint4 raw[TK * 16];
        Tiles tiles(store, raw, sg, layer, KVH);
        // the cache position of logical key t for row j (-1: past its keys)
        auto rowof = [&](int j, int t) -> int {
            if (t >= r_k1[j]) return -1;
            if constexpr (Tiles::paged_layout) return t < sg.len ? t : sg.len + seen_row(r_anc[j], t - sg.len);
            else return h * sg.cap + (t < sg.len ? t : sg.len + seen_row(r_anc[j], t - sg.len));
        };
        // a tile's rows for row j (j < 0: a tile of stream keys only, shared by every row of the class)
        auto fetch = [&](int t0, int j) {
            tiles.fetch(t0, [&](int t) {
                if constexpr (Tiles::paged_layout) return t >= kend ? -1 : j < 0 ? t : rowof(j, t);
                else return t >= kend ? -1 : j < 0 ? h * sg.cap + t : rowof(j, t);
            });
        };
        // scores of this warp's lines over its 16 keys of the tile staged last
        auto scores = [&](float (&s)[2][4], int half) {
            const uint4* kt = tiles.keys();
#pragma unroll
            for (int k = 0; k < HD / 16; k++) {
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, kt + swz(16 * half + 8 * (lane >> 4) + lane % 8, 2 * k + (lane >> 3 & 1)));
                if (k == 0) {
                    qmm_frag::mma0(s[0], qa[k], b[0], b[1]);
                    qmm_frag::mma0(s[1], qa[k], b[2], b[3]);
                } else {
                    qmm_frag::mma(s[0], qa[k], b[0], b[1]);
                    qmm_frag::mma(s[1], qa[k], b[2], b[3]);
                }
            }
        };
        float o[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
        // running max and sum of this thread's two lines (g and g + 8 of tile mt)
        const int la = 16 * mt + g, lb = la + 8, ja = la / G, jb = lb / G;
        const bool ina = ja < RB && (cls >> ja & 1), inb = jb < RB && (cls >> jb & 1);
        float mxa = -INFINITY, mxb = -INFINITY, sa = 0.0f, sb = 0.0f;
        const bool shared0 = k0 + TK <= sg.len;
        if (shared0) fetch(k0, -1);
        for (int t0 = k0; t0 < kend; t0 += TK) {
            const bool shared = t0 + TK <= sg.len;
            float sh[2][2][4];  // [key half][n][e]: the two warps' s of attn_rows
            if (shared) {
                Tiles::wait_keys();
                __syncthreads();
                tiles.put(true);
                __syncthreads();
                if (t0 + 2 * TK <= sg.len && t0 + TK < kend) fetch(t0 + TK, -1);
                scores(sh[0], 0);
                scores(sh[1], 1);
            } else {
                // a tile holding window keys: each row of the class over its own keys, its lines kept
                for (int j = 0; j < RB; j++) {
                    if (!(cls >> j & 1)) continue;
                    __syncthreads();
                    fetch(t0, j);
                    Tiles::wait_keys();
                    __syncthreads();
                    tiles.put(true);
                    __syncthreads();
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        float x[2][4];
                        scores(x, hf);
#pragma unroll
                        for (int n = 0; n < 2; n++) {
                            if (ja == j) { sh[hf][n][0] = x[n][0]; sh[hf][n][1] = x[n][1]; }
                            if (jb == j) { sh[hf][n][2] = x[n][2]; sh[hf][n][3] = x[n][3]; }
                        }
                    }
                }
#pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    if (!ina) for (int n = 0; n < 2; n++) sh[hf][n][0] = sh[hf][n][1] = 0.0f;
                    if (!inb) for (int n = 0; n < 2; n++) sh[hf][n][2] = sh[hf][n][3] = 0.0f;
                }
            }
            // per key half, attn_rows' scale, mask and max (a half's warp there; here both halves in this warp)
            float hma[2], hmb[2];
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float (&s)[2][4] = sh[hf];
                float ka[2][2], kb[2][2];
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int u = 16 * hf + 8 * n + 2 * qd + e;
                        if (shared) {
                            ka[n][e] = kb[n][e] = tiles.kscale(u);
                        } else {
                            const int ra = ina ? rowof(ja, t0 + u) : -1, rb = inb ? rowof(jb, t0 + u) : -1;
                            ka[n][e] = ra >= 0 ? tiles.key_scale(ra) : 0.0f;
                            kb[n][e] = rb >= 0 ? tiles.key_scale(rb) : 0.0f;
                        }
                    }
                float tma = -INFINITY, tmb = -INFINITY;
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int t = t0 + 16 * hf + 8 * n + 2 * qd + e;
                        s[n][e] = ina && t < r_k1[ja] ? s[n][e] * ka[n][e] * scale : -INFINITY;
                        s[n][2 + e] = inb && t < r_k1[jb] ? s[n][2 + e] * kb[n][e] * scale : -INFINITY;
                        tma = fmaxf(tma, s[n][e]);
                        tmb = fmaxf(tmb, s[n][2 + e]);
                    }
                for (int x = 1; x <= 2; x *= 2) {
                    tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, x));
                    tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, x));
                }
                hma[hf] = tma;
                hmb[hf] = tmb;
            }
            const float tma = fmaxf(hma[0], hma[1]), tmb = fmaxf(hmb[0], hmb[1]);  // attn_rows: fmaxf(red[0], red[1])
            const bool acta = tma != -INFINITY, actb = tmb != -INFINITY;
            const float na = acta ? fmaxf(mxa, tma) : mxa, nb = actb ? fmaxf(mxb, tmb) : mxb;
            const float aa = acta ? (mxa == -INFINITY ? 0.0f : texp(mxa - na)) : 1.0f;
            const float ab = actb ? (mxb == -INFINITY ? 0.0f : texp(mxb - nb)) : 1.0f;
            float hpa[2], hpb[2];
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float (&s)[2][4] = sh[hf];
                float pa = 0.0f, pb = 0.0f;
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        s[n][e] = acta && s[n][e] != -INFINITY ? texp(s[n][e] - na) : 0.0f;
                        s[n][2 + e] = actb && s[n][2 + e] != -INFINITY ? texp(s[n][2 + e] - nb) : 0.0f;
                        pa += s[n][e];
                        pb += s[n][2 + e];
                    }
                for (int x = 1; x <= 2; x *= 2) {
                    pa += __shfl_xor_sync(0xffffffffu, pa, x);
                    pb += __shfl_xor_sync(0xffffffffu, pb, x);
                }
                hpa[hf] = pa;
                hpb[hf] = pb;
            }
            sa = fmaf(sa, aa, hpa[0] + hpa[1]);  // attn_rows: red[0] + red[1]
            sb = fmaf(sb, ab, hpb[0] + hpb[1]);
            mxa = na;
            mxb = nb;
            // the values: rescale this warp's lines once, then each tile of values (a window tile's, row by row)
#pragma unroll
            for (int n = 0; n < NT; n++) {
                o[n][0] *= aa;
                o[n][1] *= aa;
                o[n][2] *= ab;
                o[n][3] *= ab;
            }
            auto values = [&](int only) {
                // pt: p times each key's value scale for this warp's lines, row only's (-1: all), others zero
#pragma unroll
                for (int hf = 0; hf < 2; hf++)
#pragma unroll
                    for (int n = 0; n < 2; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int u = 16 * hf + 8 * n + 2 * qd + e;
                            const bool wa = only < 0 || ja == only, wb = only < 0 || jb == only;
                            pt[la][u] = __float2bfloat16_rn(wa ? sh[hf][n][e] * tiles.vscale(u) : 0.0f);
                            pt[lb][u] = __float2bfloat16_rn(wb ? sh[hf][n][2 + e] * tiles.vscale(u) : 0.0f);
                        }
                __syncwarp();
                const int mq = lane >> 3;
                const uint4* vt = tiles.values();
#pragma unroll
                for (int j = 0; j < TK / 16; j++) {
                    uint32_t pa4[4];
                    qmm_frag::ldmatrix4(pa4, &pt[16 * mt + lane % 16][16 * j + 8 * (lane / 16)]);
#pragma unroll
                    for (int n = 0; n < NT; n += 2) {
                        uint32_t b[4];
                        ldmatrix4t(b, vt + swz(16 * j + 8 * (mq % 2) + lane % 8, n + mq / 2));
                        qmm_frag::mma(o[n], pa4, b[0], b[1]);
                        qmm_frag::mma(o[n + 1], pa4, b[2], b[3]);
                    }
                }
                __syncwarp();
            };
            if (shared) values(-1);
            else
                for (int j = 0; j < RB; j++) {
                    if (!(cls >> j & 1)) continue;
                    __syncthreads();
                    fetch(t0, j);
                    Tiles::wait_keys();
                    __syncthreads();
                    tiles.put(false);
                    __syncthreads();
                    values(j);
                }
            if (!shared && t0 + TK < kend && t0 + 2 * TK <= sg.len) fetch(t0 + TK, -1);
        }
        // the class's partials (a row whose chunk is past its keys: empty), stats from the first key half
        if (qd == 0) {
            if (ina) {
                const size_t sl = ((size_t)(m0 + ja) * QH + h * G + la % G) * MAXCH + c;
                PM[sl] = r_k1[ja] > k0 ? mxa : -INFINITY;
                PL[sl] = r_k1[ja] > k0 ? sa : 0.0f;
            }
            if (inb) {
                const size_t sl = ((size_t)(m0 + jb) * QH + h * G + lb % G) * MAXCH + c;
                PM[sl] = r_k1[jb] > k0 ? mxb : -INFINITY;
                PL[sl] = r_k1[jb] > k0 ? sb : 0.0f;
            }
        }
        {
            const int l0 = 16 * mt + g, l1 = l0 + 8, j0 = l0 / G, j1 = l1 / G;
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const int d = 8 * n + 2 * qd;
                if (j0 < RB && (cls >> j0 & 1) && r_k1[j0] > k0)
                    *reinterpret_cast<float2*>(PO + (((size_t)(m0 + j0) * QH + h * G + l0 % G) * MAXCH + c) * HD + d) = make_float2(o[n][0], o[n][1]);
                if (j1 < RB && (cls >> j1 & 1) && r_k1[j1] > k0)
                    *reinterpret_cast<float2*>(PO + (((size_t)(m0 + j1) * QH + h * G + l1 % G) * MAXCH + c) * HD + d) = make_float2(o[n][2], o[n][3]);
            }
        }
        __syncthreads();
    }
}


}  // namespace tf_q35_tc
