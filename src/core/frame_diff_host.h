/*
 * core/frame_diff_host.h — aji_frame_diff on host frames (CPU pointers): k_tile_diff's
 * arithmetic (kernels.cu) on the CPU, for the backends that take host frames (aji_vk on Linux
 * and Android). Integer sums and the same float steps as the GPU, so the same frames give the
 * same result on every backend.
 */
#ifndef AJI_CORE_FRAME_DIFF_HOST_H
#define AJI_CORE_FRAME_DIFF_HOST_H

#include "aji.h"

namespace ajicore {

// NV12 or P010 frames of equal size and format; AJI_OK, or AJI_ERR_FORMAT / AJI_ERR_SHAPE.
int frame_diff_host(const aji_frame *a, const aji_frame *b, aji_frame_diff_result *out);

} // namespace ajicore

#endif
