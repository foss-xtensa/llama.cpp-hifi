#ifndef _XTENSA_HIFI_H_
#define _XTENSA_HIFI_H_

// xtensa_hifi.h — Xtensa HiFi DSP convenience header for llama.cpp bare-metal port
//

/* HIFI5S_NO_FMA_ACCUM: when defined, replaces the fused MADD_SX2 accumulation
 * with a separate MUL_SX2 + ADD_SX2 (2 roundings), matching the scalar reference
 * path's un-fused "acc * (ws*as); sum += ..." arithmetic. */
#define HIFI5S_NO_FMA_ACCUM 1

/* Sentinel stored in ggml_tensor::extra by the hifi5s buffer type (hifi5s.cpp)
 * when a Q8_0 weight is repacked into the split [scales][quants] layout.
 * Keep in sync with HIFI_REPACKED in hifi5s/hifi5s.h. */
#define HIFI_REPACKED ((void *)1)

#endif // _XTENSA_HIFI_H_
