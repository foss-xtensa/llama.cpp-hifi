#pragma once
#include "ggml-backend.h"
#include "ggml-cpu-impl.h"

#ifdef BARE_METAL_TEST
#include "xtensa_hifi.h"   /* defines HIFI5S_OPT on real HiFi */
#endif

/* Sentinel stored in ggml_tensor::extra when a Q8_0 weight tensor has been
 * repacked into the split [scales][quants] layout by the hifi buffer type.
 * Must match the check in ggml-cpu.c dispatch sites. */
#define HIFI_REPACKED ((void *)1)

/* HiFi Q8_0 weight repack buffer type.
 *
 * When HIFI_ENABLE_REPACK is set, this buffer type is registered with the
 * CPU backend.  The model loader then allocates Q8_0 "blk.*" weight tensors
 * directly into this buffer.  set_tensor() repacks the raw interleaved layout
 *   [d(2B) qs(32B)] × nb_total
 * into the split-of-arrays layout required by the HiFi kernels:
 *   [scales: nb_total × FP16][quants: nb_total × 32 × int8]
 * Both sections are 16-byte aligned, enabling AE_L8X8X2_IP (no prime needed).
 */

#if defined(HIFI_ENABLE_REPACK)
ggml_backend_buffer_type_t ggml_backend_hifi_buffer_type(void);

/* Returns true if tensor should be repacked into the HiFi split layout.
 * Used by the model-load sanity check in llama.cpp to detect missed tensors. */
bool hifi_should_repack(const struct ggml_tensor * t);
#endif
