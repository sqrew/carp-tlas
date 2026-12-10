#ifndef CARP_TLAS_CWBVH8_H
#define CARP_TLAS_CWBVH8_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * carp-tlas / tlas_cwbvh8.h
 * Compressed Wide 8-Way `u8`-Quantized BVH (`CWBVH8`, Ylitie-Karras-Laine 2017)
 *
 * Exact `80-byte` (`20 x uint32_t` / `5 x vec4<u32>`) GPU + CPU Node Layout:
 *   v0 (`w[0..3]`, `vec4<f32>`):
 *     w[0..2] : bitcast<u32>(pmin.x), bitcast<u32>(pmin.y), bitcast<u32>(pmin.z)
 *     w[3]    : ex_u8 | (ey_u8 << 8) | (ez_u8 << 16) | (child_mask8 << 24)
 *   v1 (`w[4..7]`, `vec4<u32>`):
 *     w[4]    : imask8         (bit c == 1 -> internal Cwbvh8Node, 0 -> 1-prim leaf)
 *     w[5]    : child_base32   (first internal child index; + popcnt(imask8 & ((1<<c)-1)))
 *     w[6]    : prim_base32    (first leaf prim slot; + popcnt(leaf_mask & ((1<<c)-1)))
 *     w[7]    : mlas_node_id32 (1:1 paired multipole node summary slot)
 *   v2 (`w[8..11]`,  `vec4<u32>`): qlox_0_3, qlox_4_7, qhix_0_3, qhix_4_7
 *   v3 (`w[12..15]`, `vec4<u32>`): qloy_0_3, qloy_4_7, qhiy_0_3, qhiy_4_7
 *   v4 (`w[16..19]`, `vec4<u32>`): qloz_0_3, qloz_4_7, qhiz_0_3, qhiz_4_7
 * ============================================================================ */

static inline uint32_t cb_cwbvh8_f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float cb_cwbvh8_u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline int cb_cwbvh8_popcnt8(uint32_t m) {
    return __builtin_popcount(m & 0xFFu);
}

static inline float cb_cwbvh8_e8_step(uint32_t e) {
    return cb_cwbvh8_u2f((e & 0xFFu) << 23u);
}

static inline uint8_t cb_cwbvh8_extract_u8(uint32_t w_lo, uint32_t w_hi, int c) {
    uint32_t w = (c >= 4) ? w_hi : w_lo;
    uint32_t s = (uint32_t)(c & 3) * 8u;
    return (uint8_t)((w >> s) & 0xFFu);
}

static inline uint32_t cb_cwbvh8_pack4_u8(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return (uint32_t)b0 | ((uint32_t)b1 << 8u) | ((uint32_t)b2 << 16u) | ((uint32_t)b3 << 24u);
}

/* Choose exact IEEE-754 power-of-2 exponent `e in [1..254]` such that
 * `pmin_f + 255.0f * ldexpf(1.0f, e - 127) >= pmax_f` in IEEE-754 f32 arithmetic. */
static inline uint8_t cb_cwbvh8_choose_e8(float pmin_f, float pmax_f) {
    double ext = (double)pmax_f - (double)pmin_f;
    int e = 1;
    if (ext > 0.0) {
        double raw = ext / 255.0;
        int exp2_val = 0;
        double m = frexp(raw, &exp2_val);
        int clog2 = (m == 0.5) ? (exp2_val - 1) : exp2_val;
        e = clog2 + 127;
        if (e < 1) e = 1;
        if (e > 254) e = 254;
    }
    while (e < 254) {
        float step = cb_cwbvh8_e8_step((uint32_t)e);
        float reach = pmin_f + 255.0f * step;
        if (reach >= pmax_f) break;
        e++;
    }
    return (uint8_t)e;
}

/* Conservative power-of-2 `floor`/`ceil` `u8` quantization verified in exact `f32`:
 * Guarantees `pmin_f + (float)qlo * step_f <= cmin_f` and
 * `pmin_f + (float)qhi * step_f >= cmax_f` for every IEEE-754 float. */
static inline void cb_cwbvh8_quantize_child(
    float cmin_f, float cmax_f,
    float pmin_f, float step_f,
    uint8_t* out_qlo, uint8_t* out_qhi
) {
    double inv_s = 1.0 / (double)step_f;
    double fl = floor(((double)cmin_f - (double)pmin_f) * inv_s);
    double cl = ceil (((double)cmax_f - (double)pmin_f) * inv_s);
    int qlo = (fl <= 0.0) ? 0 : ((fl >= 255.0) ? 255 : (int)fl);
    int qhi = (cl <= 0.0) ? 0 : ((cl >= 255.0) ? 255 : (int)cl);
    while (qlo > 0 && (float)(pmin_f + (float)qlo * step_f) > cmin_f) qlo--;
    while (qhi < 255 && (float)(pmin_f + (float)qhi * step_f) < cmax_f) qhi++;
    if (qhi < qlo) qhi = qlo;
    *out_qlo = (uint8_t)qlo;
    *out_qhi = (uint8_t)qhi;
}

/* ============================================================================
 * Scratch Binary 8-Bin Centroid SAH Builder -> Greedy 8-Way Collapse
 * ============================================================================ */
typedef struct {
    float   bmin[3];
    float   bmax[3];
    float   area;
    int32_t left;
    int32_t right;
    int32_t prim_idx;
    int32_t count;
    int32_t height;
} CbCwbvh2Node;

static inline float cb_cwbvh8_half_area(const float bmin[3], const float bmax[3]) {
    float ex = fmaxf(0.0f, bmax[0] - bmin[0]);
    float ey = fmaxf(0.0f, bmax[1] - bmin[1]);
    float ez = fmaxf(0.0f, bmax[2] - bmin[2]);
    return ex * ey + ey * ez + ez * ex;
}

static inline int cb_cwbvh8_build_bvh2_rec(
    CbCwbvh2Node* bnodes,
    int* bcursor,
    const float* prim_bmin, /* N * 3 */
    const float* prim_bmax, /* N * 3 */
    const float* prim_cent, /* N * 3 */
    int* work_ids,
    int start,
    int end,
    int depth
) {
    int nid = (*bcursor)++;
    CbCwbvh2Node* nd = &bnodes[nid];
    int cnt = end - start;
    nd->count = cnt;

    float bmin[3] = { FLT_MAX,  FLT_MAX,  FLT_MAX};
    float bmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float cmin[3] = { FLT_MAX,  FLT_MAX,  FLT_MAX};
    float cmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

    for (int i = start; i < end; i++) {
        int id = work_ids[i];
        const float* p0 = &prim_bmin[id * 3];
        const float* p1 = &prim_bmax[id * 3];
        const float* pc = &prim_cent[id * 3];
        for (int a = 0; a < 3; a++) {
            if (p0[a] < bmin[a]) bmin[a] = p0[a];
            if (p1[a] > bmax[a]) bmax[a] = p1[a];
            if (pc[a] < cmin[a]) cmin[a] = pc[a];
            if (pc[a] > cmax[a]) cmax[a] = pc[a];
        }
    }

    for (int a = 0; a < 3; a++) {
        nd->bmin[a] = bmin[a];
        nd->bmax[a] = bmax[a];
    }
    nd->area = cb_cwbvh8_half_area(bmin, bmax);

    if (cnt == 1) {
        nd->left     = -1;
        nd->right    = -1;
        nd->prim_idx = work_ids[start];
        nd->height   = 0;
        return nid;
    }

    nd->prim_idx = -1;
    int best_axis  = -1;
    int best_split = -1;
    float best_cost = FLT_MAX;

    /* 8-Bin Centroid SAH (skip if pathological depth >= 12 with > 16 items to cap tree height) */
    if (!(depth >= 12 && cnt > 16)) {
        for (int axis = 0; axis < 3; axis++) {
            float cext = cmax[axis] - cmin[axis];
            if (cext <= 1.0e-20f) continue;

            int   bin_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float bin_lo[8][3], bin_hi[8][3];
            for (int b = 0; b < 8; b++) {
                for (int a = 0; a < 3; a++) {
                    bin_lo[b][a] =  FLT_MAX;
                    bin_hi[b][a] = -FLT_MAX;
                }
            }

            float scale = 8.0f / cext;
            for (int i = start; i < end; i++) {
                int id = work_ids[i];
                int b  = (int)((prim_cent[id * 3 + axis] - cmin[axis]) * scale);
                if (b < 0) b = 0;
                if (b > 7) b = 7;
                bin_cnt[b]++;
                const float* p0 = &prim_bmin[id * 3];
                const float* p1 = &prim_bmax[id * 3];
                for (int a = 0; a < 3; a++) {
                    if (p0[a] < bin_lo[b][a]) bin_lo[b][a] = p0[a];
                    if (p1[a] > bin_hi[b][a]) bin_hi[b][a] = p1[a];
                }
            }

            float pref_area[7];
            int   pref_cnt[7];
            float cur_lo[3] = { FLT_MAX,  FLT_MAX,  FLT_MAX};
            float cur_hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            int   cc = 0;
            for (int s = 0; s < 7; s++) {
                if (bin_cnt[s] > 0) {
                    cc += bin_cnt[s];
                    for (int a = 0; a < 3; a++) {
                        if (bin_lo[s][a] < cur_lo[a]) cur_lo[a] = bin_lo[s][a];
                        if (bin_hi[s][a] > cur_hi[a]) cur_hi[a] = bin_hi[s][a];
                    }
                }
                pref_cnt[s]  = cc;
                pref_area[s] = (cc > 0) ? cb_cwbvh8_half_area(cur_lo, cur_hi) : 0.0f;
            }

            cur_lo[0] = cur_lo[1] = cur_lo[2] =  FLT_MAX;
            cur_hi[0] = cur_hi[1] = cur_hi[2] = -FLT_MAX;
            cc = 0;
            for (int s = 6; s >= 0; s--) {
                int rb = s + 1;
                if (bin_cnt[rb] > 0) {
                    cc += bin_cnt[rb];
                    for (int a = 0; a < 3; a++) {
                        if (bin_lo[rb][a] < cur_lo[a]) cur_lo[a] = bin_lo[rb][a];
                        if (bin_hi[rb][a] > cur_hi[a]) cur_hi[a] = bin_hi[rb][a];
                    }
                }
                if (pref_cnt[s] > 0 && cc > 0) {
                    float r_area = cb_cwbvh8_half_area(cur_lo, cur_hi);
                    float cost = pref_area[s] * (float)pref_cnt[s] + r_area * (float)cc;
                    if (cost < best_cost) {
                        best_cost  = cost;
                        best_axis  = axis;
                        best_split = s;
                    }
                }
            }
        }
    }

    int mid = start + (cnt / 2);
    if (best_axis >= 0) {
        float cext  = cmax[best_axis] - cmin[best_axis];
        float scale = 8.0f / cext;
        int i = start;
        int j = end - 1;
        while (i <= j) {
            int id = work_ids[i];
            int b  = (int)((prim_cent[id * 3 + best_axis] - cmin[best_axis]) * scale);
            if (b < 0) b = 0;
            if (b > 7) b = 7;
            if (b <= best_split) {
                i++;
            } else {
                int tmp = work_ids[i];
                work_ids[i] = work_ids[j];
                work_ids[j] = tmp;
                j--;
            }
        }
        if (i > start && i < end) {
            mid = i;
        } else {
            mid = start + (cnt / 2);
        }
    } else {
        /* Equal-centroid or deep fallback: partition around centroid mean on widest axis, else index median */
        int axis = 0;
        float e0 = cmax[0] - cmin[0], e1 = cmax[1] - cmin[1], e2 = cmax[2] - cmin[2];
        if (e1 > e0 && e1 >= e2) axis = 1;
        else if (e2 > e0 && e2 > e1) axis = 2;
        if ((cmax[axis] - cmin[axis]) > 1.0e-20f) {
            float pivot = 0.5f * (cmin[axis] + cmax[axis]);
            int i = start, j = end - 1;
            while (i <= j) {
                if (prim_cent[work_ids[i] * 3 + axis] <= pivot) {
                    i++;
                } else {
                    int tmp = work_ids[i];
                    work_ids[i] = work_ids[j];
                    work_ids[j] = tmp;
                    j--;
                }
            }
            if (i > start && i < end) mid = i;
        }
    }

    int lc = cb_cwbvh8_build_bvh2_rec(bnodes, bcursor, prim_bmin, prim_bmax, prim_cent, work_ids, start, mid, depth + 1);
    int rc = cb_cwbvh8_build_bvh2_rec(bnodes, bcursor, prim_bmin, prim_bmax, prim_cent, work_ids, mid,   end, depth + 1);
    bnodes[nid].left  = lc;
    bnodes[nid].right = rc;
    int hl = bnodes[lc].height;
    int hr = bnodes[rc].height;
    bnodes[nid].height = 1 + ((hl > hr) ? hl : hr);
    return nid;
}

static inline void cb_cwbvh8_write_node(
    int out_slot,
    const float pmin[3],
    const float pmax[3],
    uint32_t child_mask8,
    uint32_t imask8,
    uint32_t child_base,
    uint32_t prim_base,
    const uint8_t qlo[3][8],
    const uint8_t qhi[3][8],
    uint32_t* out_node_words,
    double* out_node_bounds
) {
    uint8_t ex = cb_cwbvh8_choose_e8(pmin[0], pmax[0]);
    uint8_t ey = cb_cwbvh8_choose_e8(pmin[1], pmax[1]);
    uint8_t ez = cb_cwbvh8_choose_e8(pmin[2], pmax[2]);

    uint32_t* w = &out_node_words[out_slot * 20];
    w[0] = cb_cwbvh8_f2u(pmin[0]);
    w[1] = cb_cwbvh8_f2u(pmin[1]);
    w[2] = cb_cwbvh8_f2u(pmin[2]);
    w[3] = (uint32_t)ex | ((uint32_t)ey << 8u) | ((uint32_t)ez << 16u) | ((child_mask8 & 0xFFu) << 24u);

    w[4] = imask8 & 0xFFu;
    w[5] = child_base;
    w[6] = prim_base;
    w[7] = (uint32_t)out_slot; /* 1:1 paired multipole node ID */

    for (int a = 0; a < 3; a++) {
        w[8 + a * 4 + 0] = cb_cwbvh8_pack4_u8(qlo[a][0], qlo[a][1], qlo[a][2], qlo[a][3]);
        w[8 + a * 4 + 1] = cb_cwbvh8_pack4_u8(qlo[a][4], qlo[a][5], qlo[a][6], qlo[a][7]);
        w[8 + a * 4 + 2] = cb_cwbvh8_pack4_u8(qhi[a][0], qhi[a][1], qhi[a][2], qhi[a][3]);
        w[8 + a * 4 + 3] = cb_cwbvh8_pack4_u8(qhi[a][4], qhi[a][5], qhi[a][6], qhi[a][7]);
    }

    double dx = (double)pmax[0] - (double)pmin[0];
    double dy = (double)pmax[1] - (double)pmin[1];
    double dz = (double)pmax[2] - (double)pmin[2];
    out_node_bounds[out_slot * 4 + 0] = 0.5 * ((double)pmin[0] + (double)pmax[0]);
    out_node_bounds[out_slot * 4 + 1] = 0.5 * ((double)pmin[1] + (double)pmax[1]);
    out_node_bounds[out_slot * 4 + 2] = 0.5 * ((double)pmin[2] + (double)pmax[2]);
    out_node_bounds[out_slot * 4 + 3] = 0.5 * fmax(dx, fmax(dy, dz));
}

static inline void cb_cwbvh8_collapse_rec(
    const CbCwbvh2Node* bnode,
    const int* in_prim_ids,
    int out_slot,
    int b_idx,
    int* node_cursor,
    int* prim_cursor,
    uint32_t* out_node_words,
    int* out_prim_ids,
    double* out_node_bounds
) {
    int kids[8];
    int n_kids = 2;
    kids[0] = bnode[b_idx].left;
    kids[1] = bnode[b_idx].right;

    /* Greedily collapse 3+ binary levels into up to 8 children, prioritizing largest surface area
     * while advancing deep subtrees (`height >= max_h - 1`) so depth stays strictly logarithmic! */
    while (n_kids < 8) {
        int max_h = 0;
        for (int k = 0; k < n_kids; k++) {
            const CbCwbvh2Node* kn = &bnode[kids[k]];
            if (kn->left >= 0 && kn->height > max_h) {
                max_h = kn->height;
            }
        }
        if (max_h <= 0) break;
        int min_h = (max_h > 2) ? (max_h - 1) : 1;
        int best_k = -1;
        float best_area = -1.0f;
        int best_cnt = -1;
        for (int k = 0; k < n_kids; k++) {
            const CbCwbvh2Node* kn = &bnode[kids[k]];
            if (kn->left >= 0 && kn->height >= min_h) {
                if (kn->area > best_area || (kn->area == best_area && kn->count > best_cnt)) {
                    best_area = kn->area;
                    best_cnt  = kn->count;
                    best_k    = k;
                }
            }
        }
        if (best_k < 0) break;
        int exp_id     = kids[best_k];
        kids[best_k]   = bnode[exp_id].left;
        kids[n_kids++] = bnode[exp_id].right;
    }

    float pmin[3] = {bnode[b_idx].bmin[0], bnode[b_idx].bmin[1], bnode[b_idx].bmin[2]};
    float pmax[3] = {bnode[b_idx].bmax[0], bnode[b_idx].bmax[1], bnode[b_idx].bmax[2]};
    for (int c = 0; c < n_kids; c++) {
        for (int a = 0; a < 3; a++) {
            if (bnode[kids[c]].bmin[a] < pmin[a]) pmin[a] = bnode[kids[c]].bmin[a];
            if (bnode[kids[c]].bmax[a] > pmax[a]) pmax[a] = bnode[kids[c]].bmax[a];
        }
    }

    uint8_t ex = cb_cwbvh8_choose_e8(pmin[0], pmax[0]);
    uint8_t ey = cb_cwbvh8_choose_e8(pmin[1], pmax[1]);
    uint8_t ez = cb_cwbvh8_choose_e8(pmin[2], pmax[2]);
    float step[3] = {
        cb_cwbvh8_e8_step((uint32_t)ex),
        cb_cwbvh8_e8_step((uint32_t)ey),
        cb_cwbvh8_e8_step((uint32_t)ez)
    };

    uint32_t child_mask8 = (1u << (uint32_t)n_kids) - 1u;
    uint32_t imask8      = 0u;
    int num_internal     = 0;
    int num_leaves       = 0;
    for (int c = 0; c < n_kids; c++) {
        if (bnode[kids[c]].left >= 0) {
            imask8 |= (1u << (uint32_t)c);
            num_internal++;
        } else {
            num_leaves++;
        }
    }

    uint32_t child_base = (uint32_t)(*node_cursor);
    *node_cursor += num_internal;
    uint32_t prim_base  = (uint32_t)(*prim_cursor);
    *prim_cursor += num_leaves;

    uint8_t qlo[3][8];
    uint8_t qhi[3][8];
    memset(qlo, 0, sizeof(qlo));
    memset(qhi, 0, sizeof(qhi));

    int leaf_off = 0;
    for (int c = 0; c < n_kids; c++) {
        const CbCwbvh2Node* kn = &bnode[kids[c]];
        for (int a = 0; a < 3; a++) {
            cb_cwbvh8_quantize_child(kn->bmin[a], kn->bmax[a], pmin[a], step[a], &qlo[a][c], &qhi[a][c]);
        }
        if (kn->left < 0) {
            out_prim_ids[prim_base + (uint32_t)leaf_off] = in_prim_ids[kn->prim_idx];
            leaf_off++;
        }
    }

    /* Write exact 20 uint32_t words (`80 bytes`) and 4 double bounds */
    uint32_t* w = &out_node_words[out_slot * 20];
    w[0] = cb_cwbvh8_f2u(pmin[0]);
    w[1] = cb_cwbvh8_f2u(pmin[1]);
    w[2] = cb_cwbvh8_f2u(pmin[2]);
    w[3] = (uint32_t)ex | ((uint32_t)ey << 8u) | ((uint32_t)ez << 16u) | (child_mask8 << 24u);
    w[4] = imask8;
    w[5] = child_base;
    w[6] = prim_base;
    w[7] = (uint32_t)out_slot;
    for (int a = 0; a < 3; a++) {
        w[8 + a * 4 + 0] = cb_cwbvh8_pack4_u8(qlo[a][0], qlo[a][1], qlo[a][2], qlo[a][3]);
        w[8 + a * 4 + 1] = cb_cwbvh8_pack4_u8(qlo[a][4], qlo[a][5], qlo[a][6], qlo[a][7]);
        w[8 + a * 4 + 2] = cb_cwbvh8_pack4_u8(qhi[a][0], qhi[a][1], qhi[a][2], qhi[a][3]);
        w[8 + a * 4 + 3] = cb_cwbvh8_pack4_u8(qhi[a][4], qhi[a][5], qhi[a][6], qhi[a][7]);
    }

    double dx = (double)pmax[0] - (double)pmin[0];
    double dy = (double)pmax[1] - (double)pmin[1];
    double dz = (double)pmax[2] - (double)pmin[2];
    out_node_bounds[out_slot * 4 + 0] = 0.5 * ((double)pmin[0] + (double)pmax[0]);
    out_node_bounds[out_slot * 4 + 1] = 0.5 * ((double)pmin[1] + (double)pmax[1]);
    out_node_bounds[out_slot * 4 + 2] = 0.5 * ((double)pmin[2] + (double)pmax[2]);
    out_node_bounds[out_slot * 4 + 3] = 0.5 * fmax(dx, fmax(dy, dz));

    int int_off = 0;
    for (int c = 0; c < n_kids; c++) {
        if (bnode[kids[c]].left >= 0) {
            cb_cwbvh8_collapse_rec(bnode, in_prim_ids, (int)child_base + int_off, kids[c],
                                   node_cursor, prim_cursor, out_node_words, out_prim_ids, out_node_bounds);
            int_off++;
        }
    }
}

/* Build `80-byte` `CWBVH8` from `n_prims` raw `double[6]` AABBs (`[min_xyz, max_xyz]`).
 * Upper bound on `node_count` is strictly `<= n_prims`. Returns `node_count`. */
static inline int cb_cwbvh8_build(
    const double* aabbs6,
    const int* in_prim_ids,
    int n_prims,
    int cap_nodes,
    uint32_t* out_node_words,  /* >= cap_nodes * 20 */
    int* out_prim_ids,         /* >= n_prims */
    double* out_node_bounds    /* >= cap_nodes * 4 */
) {
    if (n_prims <= 0 || cap_nodes <= 0) return 0;

    float* prim_bmin = (float*)malloc((size_t)n_prims * 3u * sizeof(float));
    float* prim_bmax = (float*)malloc((size_t)n_prims * 3u * sizeof(float));
    float* prim_cent = (float*)malloc((size_t)n_prims * 3u * sizeof(float));
    int*   work_ids  = (int*)malloc((size_t)n_prims * sizeof(int));
    if (!prim_bmin || !prim_bmax || !prim_cent || !work_ids) {
        free(prim_bmin); free(prim_bmax); free(prim_cent); free(work_ids);
        return 0;
    }

    for (int i = 0; i < n_prims; i++) {
        work_ids[i] = i;
        for (int a = 0; a < 3; a++) {
            double lo_d = aabbs6[i * 6 + a];
            double hi_d = aabbs6[i * 6 + 3 + a];
            if (hi_d < lo_d) { double t = lo_d; lo_d = hi_d; hi_d = t; }
            /* Outward 1-ULP f32 rounding guarantees f32 bounds strictly enclose f64 bounds! */
            float lo_f = nextafterf((float)lo_d, -INFINITY);
            float hi_f = nextafterf((float)hi_d,  INFINITY);
            prim_bmin[i * 3 + a] = lo_f;
            prim_bmax[i * 3 + a] = hi_f;
            prim_cent[i * 3 + a] = 0.5f * (lo_f + hi_f);
        }
    }

    if (n_prims == 1) {
        uint8_t qlo[3][8], qhi[3][8];
        memset(qlo, 0, sizeof(qlo));
        memset(qhi, 0, sizeof(qhi));
        for (int a = 0; a < 3; a++) {
            uint8_t ea = cb_cwbvh8_choose_e8(prim_bmin[a], prim_bmax[a]);
            float   sa = cb_cwbvh8_e8_step((uint32_t)ea);
            cb_cwbvh8_quantize_child(prim_bmin[a], prim_bmax[a], prim_bmin[a], sa, &qlo[a][0], &qhi[a][0]);
        }
        cb_cwbvh8_write_node(0, prim_bmin, prim_bmax, 0x01u, 0x00u, 0u, 0u,
                             qlo, qhi, out_node_words, out_node_bounds);
        out_prim_ids[0] = in_prim_ids[0];
        free(prim_bmin); free(prim_bmax); free(prim_cent); free(work_ids);
        return 1;
    }

    CbCwbvh2Node* bnodes = (CbCwbvh2Node*)malloc((size_t)(2 * n_prims - 1) * sizeof(CbCwbvh2Node));
    if (!bnodes) {
        free(prim_bmin); free(prim_bmax); free(prim_cent); free(work_ids);
        return 0;
    }

    int bcursor = 0;
    int broot = cb_cwbvh8_build_bvh2_rec(bnodes, &bcursor, prim_bmin, prim_bmax, prim_cent, work_ids, 0, n_prims, 0);

    int node_cursor = 1; /* Root occupies slot 0 */
    int prim_cursor = 0;
    cb_cwbvh8_collapse_rec(bnodes, in_prim_ids, 0, broot, &node_cursor, &prim_cursor,
                           out_node_words, out_prim_ids, out_node_bounds);

    free(bnodes);
    free(prim_bmin);
    free(prim_bmax);
    free(prim_cent);
    free(work_ids);
    return node_cursor;
}

/* ============================================================================
 * CPU Queries & Stateful Front-to-Back Ordered `CWBVH8` Ray Traversal
 * ============================================================================ */

static inline int cb_cwbvh8_max_depth_rec(const uint32_t* node_words, int node_count, int idx) {
    if (idx < 0 || idx >= node_count) return 0;
    const uint32_t* w = &node_words[idx * 20];
    uint32_t child_mask = (w[3] >> 24u) & 0xFFu;
    uint32_t imask      = w[4] & 0xFFu;
    uint32_t child_base = w[5];
    int best = 1;
    for (int c = 0; c < 8; c++) {
        uint32_t bit = 1u << (uint32_t)c;
        if ((child_mask & bit) != 0u && (imask & bit) != 0u) {
            int ioff = cb_cwbvh8_popcnt8(imask & (bit - 1u));
            int d = 1 + cb_cwbvh8_max_depth_rec(node_words, node_count, (int)child_base + ioff);
            if (d > best) best = d;
        }
    }
    return best;
}

static inline int cb_cwbvh8_max_depth(const uint32_t* node_words, int node_count) {
    if (node_count <= 0) return 0;
    return cb_cwbvh8_max_depth_rec(node_words, node_count, 0);
}

static inline int cb_cwbvh8_query_aabb(
    const uint32_t* node_words,
    const int* prim_ids,
    int node_count,
    double qmin_x, double qmin_y, double qmin_z,
    double qmax_x, double qmax_y, double qmax_z,
    int* out_ids,
    int max_out
) {
    if (node_count <= 0 || max_out <= 0) return 0;
    float qlo_x = (float)qmin_x, qlo_y = (float)qmin_y, qlo_z = (float)qmin_z;
    float qhi_x = (float)qmax_x, qhi_y = (float)qmax_y, qhi_z = (float)qmax_z;

    int stack[128];
    int sp = 0;
    stack[sp++] = 0;
    int n_out = 0;

    while (sp > 0) {
        int nid = stack[--sp];
        const uint32_t* w = &node_words[nid * 20];
        float pmin_x = cb_cwbvh8_u2f(w[0]);
        float pmin_y = cb_cwbvh8_u2f(w[1]);
        float pmin_z = cb_cwbvh8_u2f(w[2]);
        uint32_t meta = w[3];
        float step_x = cb_cwbvh8_e8_step(meta & 0xFFu);
        float step_y = cb_cwbvh8_e8_step((meta >> 8u) & 0xFFu);
        float step_z = cb_cwbvh8_e8_step((meta >> 16u) & 0xFFu);
        uint32_t child_mask = (meta >> 24u) & 0xFFu;
        uint32_t imask      = w[4] & 0xFFu;
        uint32_t leaf_mask  = child_mask & (~imask);
        uint32_t child_base = w[5];
        uint32_t prim_base  = w[6];

        for (int c = 0; c < 8; c++) {
            uint32_t bit = 1u << (uint32_t)c;
            if ((child_mask & bit) == 0u) continue;

            float cmin_x = pmin_x + (float)cb_cwbvh8_extract_u8(w[8],  w[9],  c) * step_x;
            float cmax_x = pmin_x + (float)cb_cwbvh8_extract_u8(w[10], w[11], c) * step_x;
            if (cmax_x < qlo_x || cmin_x > qhi_x) continue;

            float cmin_y = pmin_y + (float)cb_cwbvh8_extract_u8(w[12], w[13], c) * step_y;
            float cmax_y = pmin_y + (float)cb_cwbvh8_extract_u8(w[14], w[15], c) * step_y;
            if (cmax_y < qlo_y || cmin_y > qhi_y) continue;

            float cmin_z = pmin_z + (float)cb_cwbvh8_extract_u8(w[16], w[17], c) * step_z;
            float cmax_z = pmin_z + (float)cb_cwbvh8_extract_u8(w[18], w[19], c) * step_z;
            if (cmax_z < qlo_z || cmin_z > qhi_z) continue;

            if ((imask & bit) != 0u) {
                if (sp < 127) {
                    int ioff = cb_cwbvh8_popcnt8(imask & (bit - 1u));
                    stack[sp++] = (int)child_base + ioff;
                }
            } else {
                if (n_out < max_out) {
                    int loff = cb_cwbvh8_popcnt8(leaf_mask & (bit - 1u));
                    out_ids[n_out++] = prim_ids[prim_base + (uint32_t)loff];
                }
            }
        }
    }
    return n_out;
}

static inline float cb_cwbvh8_safe_inv_dir(double d) {
    if (fabs(d) < 1.0e-19) {
        return (d < 0.0) ? -1.0e19f : 1.0e19f;
    }
    return (float)(1.0 / d);
}

static inline void cb_cwbvh8_slab_axis(
    float ro_a, float inv_da, float bmin_a, float bmax_a, float max_t,
    float* out_lo, float* out_hi
) {
    if (fabsf(inv_da) >= 1.0e18f) {
        if (ro_a < bmin_a || ro_a > bmax_a) {
            *out_lo =  1.0e30f;
            *out_hi = -1.0e30f;
        } else {
            *out_lo = 0.0f;
            *out_hi = max_t;
        }
        return;
    }
    float t0 = (bmin_a - ro_a) * inv_da;
    float t1 = (bmax_a - ro_a) * inv_da;
    float lo = (t0 < t1) ? t0 : t1;
    float hi = (t0 > t1) ? t0 : t1;
    /* Ize 2013 4-ULP watertight BVH slab bound */
    if (hi > 0.0f) hi *= 1.00000048f;
    *out_lo = lo;
    *out_hi = hi;
}

static inline void cb_cwbvh8_child_t(
    const uint32_t* w,
    int c,
    float ro_x, float ro_y, float ro_z,
    float inv_dx, float inv_dy, float inv_dz,
    float max_t,
    float* out_tnear, float* out_tfar
) {
    float pmin_x = cb_cwbvh8_u2f(w[0]);
    float pmin_y = cb_cwbvh8_u2f(w[1]);
    float pmin_z = cb_cwbvh8_u2f(w[2]);
    uint32_t meta = w[3];
    float step_x = cb_cwbvh8_e8_step(meta & 0xFFu);
    float step_y = cb_cwbvh8_e8_step((meta >> 8u) & 0xFFu);
    float step_z = cb_cwbvh8_e8_step((meta >> 16u) & 0xFFu);

    float bmin_x = pmin_x + (float)cb_cwbvh8_extract_u8(w[8],  w[9],  c) * step_x;
    float bmax_x = pmin_x + (float)cb_cwbvh8_extract_u8(w[10], w[11], c) * step_x;
    float bmin_y = pmin_y + (float)cb_cwbvh8_extract_u8(w[12], w[13], c) * step_y;
    float bmax_y = pmin_y + (float)cb_cwbvh8_extract_u8(w[14], w[15], c) * step_y;
    float bmin_z = pmin_z + (float)cb_cwbvh8_extract_u8(w[16], w[17], c) * step_z;
    float bmax_z = pmin_z + (float)cb_cwbvh8_extract_u8(w[18], w[19], c) * step_z;

    float lox, hix, loy, hiy, loz, hiz;
    cb_cwbvh8_slab_axis(ro_x, inv_dx, bmin_x, bmax_x, max_t, &lox, &hix);
    cb_cwbvh8_slab_axis(ro_y, inv_dy, bmin_y, bmax_y, max_t, &loy, &hiy);
    cb_cwbvh8_slab_axis(ro_z, inv_dz, bmin_z, bmax_z, max_t, &loz, &hiz);

    float tn = fmaxf(0.0f, fmaxf(lox, fmaxf(loy, loz)));
    float tf = fminf(max_t, fminf(hix, fminf(hiy, hiz)));
    *out_tnear = tn;
    *out_tfar  = tf;
}

static inline void cb_cwbvh8_stack_push(
    uint32_t stack_id[24],
    float    stack_t[24],
    int*     sp_io,
    uint32_t entry_id,
    float    entry_t,
    bool     sort_pq
) {
    int sp = *sp_io;
    if (sp >= 24) return;
    if (!sort_pq) {
        stack_id[sp] = entry_id;
        stack_t[sp]  = entry_t;
        *sp_io = sp + 1;
        return;
    }
    /* Keep `stack_t[0 .. sp]` sorted descending so `stack_t[sp]` is global minimum `t_near`! */
    int pos = sp;
    while (pos > 0 && stack_t[pos - 1] < entry_t) {
        stack_id[pos] = stack_id[pos - 1];
        stack_t[pos]  = stack_t[pos - 1];
        pos--;
    }
    stack_id[pos] = entry_id;
    stack_t[pos]  = entry_t;
    *sp_io = sp + 1;
}

/* Stateful Front-to-Back `CWBVH8` Iterator (`24`-entry stack, `0` candidate cap, dynamic `cur_best_t` pruning!).
 * Stack entries encode `(rem_child_mask8 << 24u) | (node_idx & 0x00FFFFFFu)`.
 * Initialize with `stack_id[0] = 0u; stack_t[0] = 0.0f; sp = (node_count > 0) ? 1 : 0;`.
 * Returns `1` and writes `(*out_inst_id, *out_tnear)` for the next closest leaf `< cur_best_t`, else `0`. */
static inline int cb_cwbvh8_next_leaf(
    const uint32_t* node_words,
    const int* prim_ids,
    int node_count,
    float ro_x, float ro_y, float ro_z,
    float inv_dx, float inv_dy, float inv_dz,
    float cur_best_t,
    uint32_t* stack_id, /* [24] */
    float*    stack_t,  /* [24] */
    int*      sp_io,
    int*      out_inst_id,
    float*    out_tnear
) {
    if (node_count <= 0) {
        *sp_io = 0;
        return 0;
    }
    int guard = 0;
    while (*sp_io > 0 && guard < 16384) {
        guard++;
        int sp = (*sp_io) - 1;
        *sp_io = sp;
        uint32_t entry   = stack_id[sp];
        float    entry_t = stack_t[sp];
        if (entry_t >= cur_best_t) {
            continue;
        }

        uint32_t node_idx = entry & 0x00FFFFFFu;
        if ((int)node_idx >= node_count) continue;
        const uint32_t* w = &node_words[node_idx * 20u];
        uint32_t child_mask = (w[3] >> 24u) & 0xFFu;
        uint32_t rem_in     = (entry >> 24u) & 0xFFu;
        uint32_t test_mask  = (rem_in == 0u) ? child_mask : rem_in;

        uint32_t hit_mask  = 0u;
        int      best_c    = -1;
        float    best_tn   = 1.0e30f;
        float    second_tn = 1.0e30f;

        for (int c = 0; c < 8; c++) {
            uint32_t bit = 1u << (uint32_t)c;
            if ((test_mask & bit) == 0u) continue;
            float tn, tf;
            cb_cwbvh8_child_t(w, c, ro_x, ro_y, ro_z, inv_dx, inv_dy, inv_dz, cur_best_t, &tn, &tf);
            if (tn <= tf && tn < cur_best_t) {
                hit_mask |= bit;
                if (tn < best_tn) {
                    second_tn = best_tn;
                    best_tn   = tn;
                    best_c    = c;
                } else if (tn < second_tn) {
                    second_tn = tn;
                }
            }
        }

        if (best_c < 0) continue;

        bool sort_pq = (*sp_io < 15);
        /* If another open frontier entry has strictly smaller `t_near` than our best child,
         * defer `hit_mask` back into the priority stack (`delta_sp == 0`) so nearer frontier runs first! */
        if (sort_pq && *sp_io > 0 && best_tn > stack_t[(*sp_io) - 1]) {
            cb_cwbvh8_stack_push(stack_id, stack_t, sp_io, (hit_mask << 24u) | node_idx, best_tn, true);
            continue;
        }

        uint32_t best_bit   = 1u << (uint32_t)best_c;
        uint32_t after_mask = hit_mask & (~best_bit);
        if (after_mask != 0u) {
            cb_cwbvh8_stack_push(stack_id, stack_t, sp_io, (after_mask << 24u) | node_idx, second_tn, sort_pq);
        }

        uint32_t imask = w[4] & 0xFFu;
        if ((imask & best_bit) != 0u) {
            uint32_t ioff = (uint32_t)cb_cwbvh8_popcnt8(imask & (best_bit - 1u));
            uint32_t child_node = w[5] + ioff;
            cb_cwbvh8_stack_push(stack_id, stack_t, sp_io, child_node & 0x00FFFFFFu, best_tn, sort_pq);
        } else {
            uint32_t leaf_mask = child_mask & (~imask);
            uint32_t loff = (uint32_t)cb_cwbvh8_popcnt8(leaf_mask & (best_bit - 1u));
            *out_inst_id = prim_ids[w[6] + loff];
            *out_tnear   = best_tn;
            return 1;
        }
    }
    return 0;
}

static inline int cb_cwbvh8_raycast_ordered(
    const uint32_t* node_words,
    const int* prim_ids,
    int node_count,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double max_dist,
    int* out_ids,
    int max_out
) {
    if (node_count <= 0 || max_out <= 0 || max_dist <= 0.0) return 0;
    double len2 = dx * dx + dy * dy + dz * dz;
    if (len2 <= 1.0e-30) return 0;
    double inv_len = 1.0 / sqrt(len2);
    double ndx = dx * inv_len, ndy = dy * inv_len, ndz = dz * inv_len;

    float ro_x = (float)ox, ro_y = (float)oy, ro_z = (float)oz;
    float inv_dx = cb_cwbvh8_safe_inv_dir(ndx);
    float inv_dy = cb_cwbvh8_safe_inv_dir(ndy);
    float inv_dz = cb_cwbvh8_safe_inv_dir(ndz);
    float max_t  = (float)max_dist;

    uint32_t stack_id[24];
    float    stack_t[24];
    stack_id[0] = 0u;
    stack_t[0]  = 0.0f;
    int sp = 1;
    int n_out = 0;

    while (n_out < max_out) {
        int   inst_id = -1;
        float tnear   = 0.0f;
        if (!cb_cwbvh8_next_leaf(node_words, prim_ids, node_count,
                                 ro_x, ro_y, ro_z, inv_dx, inv_dy, inv_dz,
                                 max_t, stack_id, stack_t, &sp, &inst_id, &tnear)) {
            break;
        }
        out_ids[n_out++] = inst_id;
    }
    return n_out;
}

#endif /* CARP_TLAS_CWBVH8_H */
