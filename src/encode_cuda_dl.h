/*
 * encode_cuda_dl.h — aji_encode's CUDA driver API, loaded when it is first used (Linux).
 *
 * The Linux counterpart of the Windows build's /DELAYLOAD of nvcuda.dll: the same aji_encode
 * starts on a machine without the NVIDIA driver (--backend vulkan), and the CUDA path finds
 * libcuda.so.1 as the loader would have. Each driver call encode.c makes is a macro onto a table
 * filled by dlsym, and a call this table misses fails to link (aji_encode doesn't link libcuda).
 * Not loadable: the calls return CUDA_ERROR_NOT_INITIALIZED. The runtime (cudart) is linked
 * statically and loads the driver itself, so its calls need nothing here.
 */
#ifndef AJI_ENCODE_CUDA_DL_H
#define AJI_ENCODE_CUDA_DL_H

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stddef.h>

typedef struct {
    int tried, ok;
    CUresult (*Init)(unsigned int);
    CUresult (*DeviceGetCount)(int *);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*DeviceGetName)(char *, int, CUdevice);
    CUresult (*DeviceGetAttribute)(int *, CUdevice_attribute, CUdevice);
    CUresult (*CtxPushCurrent)(CUcontext);
    CUresult (*CtxPopCurrent)(CUcontext *);
    CUresult (*GetErrorString)(CUresult, const char **);
} aji_cuda_dl;

static aji_cuda_dl g_cudl;

static int aji_cuda_dl_load(void)
{
    if (g_cudl.tried)
        return g_cudl.ok;
    g_cudl.tried = 1;
    void *drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!drv)
        return 0;
#define AJI_CUDL(h, field, sym) \
    if (!(*(void **)&g_cudl.field = dlsym(h, sym))) return 0;
    AJI_CUDL(drv, Init, "cuInit")
    AJI_CUDL(drv, DeviceGetCount, "cuDeviceGetCount")
    AJI_CUDL(drv, DeviceGet, "cuDeviceGet")
    AJI_CUDL(drv, DeviceGetName, "cuDeviceGetName")
    AJI_CUDL(drv, DeviceGetAttribute, "cuDeviceGetAttribute")
    AJI_CUDL(drv, CtxPushCurrent, "cuCtxPushCurrent_v2")
    AJI_CUDL(drv, CtxPopCurrent, "cuCtxPopCurrent_v2")
    AJI_CUDL(drv, GetErrorString, "cuGetErrorString")
#undef AJI_CUDL
    g_cudl.ok = 1;
    return 1;
}

static inline CUresult aji_cu_get_error_string(CUresult e, const char **s)
{
    if (aji_cuda_dl_load())
        return g_cudl.GetErrorString(e, s);
    *s = "the NVIDIA driver (libcuda.so.1) is not available";
    return CUDA_SUCCESS;
}

/* cuda.h maps some names onto their _v2 entry points: replace those too */
#undef cuInit
#undef cuDeviceGetCount
#undef cuDeviceGet
#undef cuDeviceGetName
#undef cuDeviceGetAttribute
#undef cuCtxPushCurrent
#undef cuCtxPopCurrent
#undef cuGetErrorString
#define AJI_CU(f, ...) (aji_cuda_dl_load() ? g_cudl.f(__VA_ARGS__) : CUDA_ERROR_NOT_INITIALIZED)
#define cuInit(...)                AJI_CU(Init, __VA_ARGS__)
#define cuDeviceGetCount(...)      AJI_CU(DeviceGetCount, __VA_ARGS__)
#define cuDeviceGet(...)           AJI_CU(DeviceGet, __VA_ARGS__)
#define cuDeviceGetName(...)       AJI_CU(DeviceGetName, __VA_ARGS__)
#define cuDeviceGetAttribute(...)  AJI_CU(DeviceGetAttribute, __VA_ARGS__)
#define cuCtxPushCurrent(...)      AJI_CU(CtxPushCurrent, __VA_ARGS__)
#define cuCtxPopCurrent(...)       AJI_CU(CtxPopCurrent, __VA_ARGS__)
#define cuGetErrorString(e, s)     aji_cu_get_error_string((e), (s))

#endif
