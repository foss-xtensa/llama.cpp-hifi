/* hifi.cpp — HiFi Q8_0 weight repack buffer type
 *
 * Mirrors ggml/src/ggml-cpu/amx/amx.cpp structurally.
 *
 * How it works (same mechanism as AMX):
 *
 *  1. ggml_backend_hifi_buffer_type() is registered with the CPU backend in
 *     ggml_backend_cpu_get_extra_buffers_type().
 *
 *  2. During model load, llama.cpp calls select_weight_buft() for each tensor.
 *     That function calls weight_buft_supported() which temporarily assigns the
 *     tensor a dummy HiFi buffer and checks ggml_backend_dev_supports_op().
 *     The CPU device's supports_op iterates extra_buffer_types and calls our
 *     extra_buffer_type::supports_op().  For Q8_0 "blk.*" 2-D MUL_MAT ops we
 *     return true → the tensor is allocated in our buffer.
 *
 *  3. ggml_backend_buffer_alloc_tensor() calls init_tensor() which marks the
 *     tensor with extra = (void*)1 (the sentinel used by ggml-cpu.c dispatch).
 *
 *  4. The model loader calls ggml_backend_tensor_set() → set_tensor().
 *     set_tensor() receives the raw interleaved Q8_0 data from the model file
 *     and repacks it in-place into tensor->data (already allocated).
 *     The model file / mmap is the ONLY source — tensor->data is the ONLY
 *     destination.  Total SRAM = 1× model size (no extra copy).
 *
 *  5. At inference time, extra == HIFI_REPACKED:
 *       HIFI5S_OPT        → DSP ISA in _q8 (all of step1+2+3)
 *       HIFI5S_OPT_STEP3/2/1 → gcc C kernels. Not compiled on DSP.
 */

#include "hifi.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-traits.h"
#include "ggml-quants.h"       /* block_q8_0, QK8_0 (via GGML_COMMON_DECL_C) */

#include <cstdlib>
#include <cstring>
#include <cstdio>

#if defined(HIFI_ENABLE_REPACK)

#define HIFI_TENSOR_ALIGNMENT 16

/* ── helpers ─────────────────────────────────────────────────────── */

/* Returns true if tensor should be repacked into the HiFi split layout.
 * Called from: buffer_init_tensor, buffer_set_tensor, buft_get_alloc_size (internal)
 *              and from the model-load sanity check in llama.cpp (public).
 * NO size limit — all Q8_0 blk.* 2D weights qualify regardless of byte count.
 * An earlier version had an 8 MB cap here (via get_max_size) that caused large
 * weight tensors (>8 MB, common in 7B+ models) to silently fall back to the
 * generic ggml_vec_dot path instead of STEP3 — that limit has been removed. */
bool hifi_should_repack(const struct ggml_tensor * t) {
    //fprintf(stderr,"hifi_should_repack [DIAG] '%s' type=%d extra=%p\n",
    //              ggml_get_name(t), (int)t->type, (void*)t->extra);
#if defined(HIFI_REPACK)
    return t->type    == GGML_TYPE_Q8_0 &&
           //t->ne[1]%4 == 0              && 
           t->ne[2]   == 1              &&
           t->ne[3]   == 1              &&
           (strstr(ggml_get_name(t), "blk.")          != nullptr ||
            strstr(ggml_get_name(t), "output.weight") != nullptr);
#else
    return 0;
#endif
}

/* Repack raw interleaved Q8_0 blocks into a pre-allocated dst buffer.
 *
 * src  : raw model data — [d(2B) qs(32B)] × nrows × nb  (interleaved)
 * dst  : pre-allocated (see buft_get_alloc_size for layout-dependent size)
 *
 * SPLIT (default):
 *   [scales: nrows*nb × FP16][quants: nrows*nb × 32 × int8]
 *   row-major: scales[r*nb+b], quants[(r*nb+b)*32]
 *
 * HIFI5S_INTERLEAVE_SCALES_F32: default
 *   [scales_f32: ceil(nrows/4)*nb × 4 × float][quants: nrows*nb × 32 × int8]
 *   group-block-lane: scales_f32[((r/4)*nb+b)*4 + (r%4)]
 *   2× scale bytes vs SPLIT; conversion done at repack time → not in hot loop.
 *   DSP: two AE_LA32X2 loads 4 floats, no conversion.
 */
static void hifi_repack_into(void * dst, const void * src, int nrows, int nb) {
    const block_q8_0 * s  = (const block_q8_0 *)src;
    const size_t nb_total = (size_t)nrows * nb;

    //GGML_ASSERT(nrows % 4 == 0); /* 4-row interleave requires mult-of-4 rows */
    float   * scales = (float *)dst;
    int8_t  * quants = (int8_t *)dst + nb_total * sizeof(float);
    int r;
    for (r = 0; r+3 < nrows; r+=4) {
        for (int b = 0; b < nb; b++) {
            const block_q8_0 * blk0 = &s[((r+0) * nb) + b];
            const block_q8_0 * blk1 = &s[((r+1) * nb) + b];
            const block_q8_0 * blk2 = &s[((r+2) * nb) + b];
            const block_q8_0 * blk3 = &s[((r+3) * nb) + b];
            //scales[((size_t)nb + b) * 4 + lane] = GGML_FP16_TO_FP32(blk0->d);
            scales[r*nb+b*4+0] = GGML_FP16_TO_FP32(blk0->d);
            scales[r*nb+b*4+1] = GGML_FP16_TO_FP32(blk1->d);
            scales[r*nb+b*4+2] = GGML_FP16_TO_FP32(blk2->d);
            scales[r*nb+b*4+3] = GGML_FP16_TO_FP32(blk3->d);
#ifdef WEIGHT_INTR_HIFIIQ
            int8_t tmp[4][QK8_0];
            //hifi iq
            int j=0;
            for(int i=0; i<4; i++)
            {
                memcpy(&tmp[i][0],  &blk0->qs[i*8], QK8_0/4);
                memcpy(&tmp[i][8],  &blk1->qs[i*8], QK8_0/4);
                memcpy(&tmp[i][16], &blk2->qs[i*8], QK8_0/4);
                memcpy(&tmp[i][24], &blk3->qs[i*8], QK8_0/4);
            }
            memcpy(quants + ((size_t)(r+0) * nb + b) * QK8_0, &tmp[0][0], QK8_0);
            memcpy(quants + ((size_t)(r+1) * nb + b) * QK8_0, &tmp[1][0], QK8_0);
            memcpy(quants + ((size_t)(r+2) * nb + b) * QK8_0, &tmp[2][0], QK8_0);
            memcpy(quants + ((size_t)(r+3) * nb + b) * QK8_0, &tmp[3][0], QK8_0);
#else
            memcpy(quants + ((size_t)(r+0) * nb + b) * QK8_0, blk0->qs, QK8_0);
            memcpy(quants + ((size_t)(r+1) * nb + b) * QK8_0, blk1->qs, QK8_0);
            memcpy(quants + ((size_t)(r+2) * nb + b) * QK8_0, blk2->qs, QK8_0);
            memcpy(quants + ((size_t)(r+3) * nb + b) * QK8_0, blk3->qs, QK8_0);
#endif
        }
    }
    for (; r < nrows; r++) {
        for (int b = 0; b < nb; b++) {
            const block_q8_0 * blk0 = &s[((r+0) * nb) + b];
            //scales[((size_t)nb + b) * 4 + lane] = GGML_FP16_TO_FP32(blk0->d);
            scales[r*nb+b] = GGML_FP16_TO_FP32(blk0->d);
            memcpy(quants + ((size_t)(r+0) * nb + b) * QK8_0, blk0->qs, QK8_0);
        }
    }
}

/* ── C++ namespaced implementation (mirrors amx namespace pattern) ── */

namespace ggml::cpu::hifi {

/* tensor_traits: we do NOT override compute_forward — the existing
 * ggml-cpu.c dispatch (extra != NULL → step3) handles everything.
 * Returning false from compute_forward lets the normal path run. */
class tensor_traits : public ggml::cpu::tensor_traits {
    bool work_size(int, const struct ggml_tensor *, size_t & size) override {
        size = 0;
        return false;
    }
    bool compute_forward(struct ggml_compute_params *, struct ggml_tensor *) override {
        return false;
    }
};

/* ── buffer interface callbacks ────────────────────────────────────── */

static void buffer_free(ggml_backend_buffer_t buffer) {
    ggml_aligned_free(buffer->context, buffer->size);
}

static void * buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

/* init_tensor: called when a tensor is assigned to this buffer.
 * Sets extra = HIFI_REPACKED for Q8_0 blk.* tensors so ggml-cpu.c dispatch
 * can detect them.  Other tensors stay with extra = NULL (unchanged). */
static void buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    if (hifi_should_repack(tensor)) {
        tensor->extra = HIFI_REPACKED;
    }
    GGML_UNUSED(buffer);
}

static void buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                  uint8_t value, size_t offset, size_t size) {
    memset((char *)tensor->data + offset, value, size);
    GGML_UNUSED(buffer);
}

/* set_tensor: called by the model loader when writing weight data.
 * For Q8_0 blk.* tensors: repack raw interleaved → split layout in-place.
 * For all other tensors: plain memcpy (unchanged). */
static void buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                               const void * data, size_t offset, size_t size) {
    if (hifi_should_repack(tensor)) {
        /* full-tensor conversion only; model loader always writes whole tensors */
        GGML_ASSERT(offset == 0);
        const int nrows = (int)tensor->ne[1];
        const int nb    = (int)tensor->ne[0] / QK8_0;

        hifi_repack_into(tensor->data, data, nrows, nb);
    } else {
        memcpy((char *)tensor->data + offset, data, size);
    }
    GGML_UNUSED(buffer);
}

static void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_i buffer_interface = {
    /* .free_buffer   = */ buffer_free,
    /* .get_base      = */ buffer_get_base,
    /* .init_tensor   = */ buffer_init_tensor,
    /* .memset_tensor = */ buffer_memset_tensor,
    /* .set_tensor    = */ buffer_set_tensor,
    /* .get_tensor    = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ buffer_clear,
    /* .reset         = */ nullptr,
};

/* ── buffer type callbacks ─────────────────────────────────────────── */

static const char * buft_get_name(ggml_backend_buffer_type_t) {
    return "HIFI";
}

static ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    /* aligned_alloc(align, 0) is implementation-defined; use at least align */
    size_t alloc_size = (size == 0) ? HIFI_TENSOR_ALIGNMENT : size;
    void * data = ggml_aligned_malloc(alloc_size);
    if (!data) {
        fprintf(stderr, "%s: failed to allocate %zu bytes\n", __func__, size);
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, buffer_interface, data, size);
}

static size_t buft_get_alignment(ggml_backend_buffer_type_t) {
    return HIFI_TENSOR_ALIGNMENT;
}

/* get_alloc_size:
 *   SPLIT / I16 : same bytes as original (nb_total × 34) — return ggml_nbytes.
 *   F32         : scale section grows 2× (fp32 vs fp16) → nb_total × (4+32) = nb_total × 36. */
static size_t buft_get_alloc_size(ggml_backend_buffer_type_t, const struct ggml_tensor * tensor) {
    if (hifi_should_repack(tensor)) {
        const size_t nb_total = (size_t)tensor->ne[1] * (tensor->ne[0] / QK8_0);
        return nb_total * (sizeof(float) + QK8_0);
    }
    return ggml_nbytes(tensor);
}

/* ── extra_buffer_type: op support + trait dispatch ────────────────── */

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
  public:
    /* supports_op: return true for Q8_0 blk.* 2-D contiguous MUL_MAT ops
     * where src0 is already allocated in the HiFi buffer type.
     *
     * The "already in HiFi buffer" check works because weight_buft_supported()
     * in llama.cpp temporarily sets w->buffer to a dummy HiFi buffer before
     * calling ggml_backend_dev_supports_op() — exactly like AMX. */
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) return false;

        const struct ggml_tensor * src0 = op->src[0];
        if (!src0) return false;

        /* must be Q8_0 2-D contiguous weight tensor with blk.* name */
        if (src0->type != GGML_TYPE_Q8_0)       return false;
        if (!ggml_is_contiguous(src0))            return false;
        if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
        if (!strstr(ggml_get_name(src0), "blk.") &&
            !strstr(ggml_get_name(src0), "output.weight")) return false;

        /* confirm src0 is (or will be) in the HiFi buffer */
        if (!src0->buffer) return false;
        if (src0->buffer->buft != ggml_backend_hifi_buffer_type()) return false;

        return true;
    }

    /* get_tensor_traits: return nullptr — ggml-cpu.c handles compute.
     * The extra == HIFI_REPACKED sentinel on tensor->extra triggers step3 dispatch. */
    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor *) override {
        return nullptr;
    }
};

} /* namespace ggml::cpu::hifi */

/* ── public entry point ─────────────────────────────────────────────── */

ggml_backend_buffer_type_t ggml_backend_hifi_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_buffer_type_hifi = {
        /* .iface = */ {
            /* .get_name       = */ ggml::cpu::hifi::buft_get_name,
            /* .alloc_buffer   = */ ggml::cpu::hifi::buft_alloc_buffer,
            /* .get_alignment  = */ ggml::cpu::hifi::buft_get_alignment,
            /* .get_max_size   = */ nullptr, /* no per-tensor size cap — intentional.
                                               An earlier version returned 8 MB here,
                                               causing blk.* tensors >8 MB (all 7B+
                                               model layers) to miss the HiFi buffer
                                               and silently fall back to ggml_vec_dot. */
            /* .get_alloc_size = */ ggml::cpu::hifi::buft_get_alloc_size,
            /* .is_host        = */ nullptr,   /* not a host buffer → model loader
                                                  uses set_tensor (not mmap ptr) */
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::hifi::extra_buffer_type(),
    };
    return &ggml_backend_buffer_type_hifi;
}

#endif /* HIFI_ENABLE_REPACK */
