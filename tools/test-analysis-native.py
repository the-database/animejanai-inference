"""Windows sm_80+ GPU check. Run in a fresh process with the approved model.

python tools/test-analysis-native.py <build-directory> <isnetis.onnx>
"""
import ctypes as c
import os
from pathlib import Path
import sys


class Frame(c.Structure):
    _fields_ = [(k, c.c_int) for k in ("width", "height", "format", "matrix", "range", "siting")] + [
        ("plane", c.c_void_p * 3), ("stride", c.c_ssize_t * 3)]


runtime, model = (Path(arg).resolve() for arg in sys.argv[1:])
os.environ.pop("AJI_NATIVE", None)
cuda = c.WinDLL("nvcuda.dll")
loaded = c.WinDLL("kernel32").GetModuleHandleW
loaded.restype = c.c_void_p
loaded.argtypes = [c.c_wchar_p]
context, pixels = c.c_void_p(), c.c_void_p()
assert cuda.cuInit(0) == 0
assert cuda.cuDevicePrimaryCtxRetain(c.byref(context), 0) == 0
assert cuda.cuCtxPushCurrent_v2(context) == 0
try:
    # A bright square on a dark field in limited-range BT.709 NV12.
    y = bytes(235 if 12 <= x < 52 and 12 <= row < 52 else 16
              for row in range(64) for x in range(64))
    image = y + bytes([128]) * 2048
    assert cuda.cuMemAlloc_v2(c.byref(pixels), c.c_size_t(len(image))) == 0
    assert cuda.cuMemcpyHtoD_v2(pixels, c.c_char_p(image), c.c_size_t(len(image))) == 0
    frame = Frame(64, 64, 1, 2, 1, 1, (pixels.value, pixels.value + len(y), 0), (64, 64, 0))
    crop = (c.c_int * 4)(0, 0, 64, 64)
    dll = c.CDLL(str(runtime / "aji_analysis.dll"))
    create = dll.aji_observer_create
    create.restype = c.c_void_p
    error = c.create_string_buffer(2048)
    colors = []
    for path in (None, str(model).encode()):
        observer = c.c_void_p(create(context, 32, 32, path, None, None, None, error, c.c_size_t(len(error))))
        assert observer, error.value.decode(errors="replace")
        try:
            bgra = (c.c_ubyte * (32 * 32 * 4))()
            mask = (c.c_uint16 * (32 * 32))() if path else None
            ms = c.c_double()
            assert dll.aji_observer_run(observer, c.byref(frame), crop, None, bgra, mask, c.byref(ms)) == 0
            assert not loaded("aji_analysis_trt.dll") and not loaded("nvinfer_11.dll")
            colors.append(bytes(bgra))
            if path:
                assert max(mask) > min(mask), "Mask has no spatial variation"
        finally:
            dll.aji_observer_destroy(observer)
    assert colors[0] == colors[1] and colors[0][:4] == bytes([0, 0, 0, 255])
    center = 4 * (16 * 32 + 16)
    assert colors[0][center:center + 4] == bytes([255] * 4)
    print("PASS matching CUDA samples and native mask without TensorRT")
finally:
    if pixels:
        cuda.cuMemFree_v2(pixels)
    cuda.cuCtxPopCurrent_v2(c.byref(context))
    cuda.cuDevicePrimaryCtxRelease_v2(0)
