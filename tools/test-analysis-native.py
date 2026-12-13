"""Windows sm_80+ GPU check. Run in a fresh process with the approved model.

python tools/test-analysis-native.py <runtime> <isnetis.onnx> [--compare-trt NV12 P010] [--reexport MODEL]
python tools/test-analysis-native.py <runtime> <isnetis.onnx> --compare-native BASELINE NV12 P010
"""
import argparse
from contextlib import contextmanager
import ctypes as c
import os
from pathlib import Path
from statistics import median, quantiles


class Frame(c.Structure):
    _fields_ = [(k, c.c_int) for k in ("width", "height", "format", "matrix", "range", "siting")] + [
        ("plane", c.c_void_p * 3), ("stride", c.c_ssize_t * 3)]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", type=Path)
parser.add_argument("model", type=Path)
comparison = parser.add_mutually_exclusive_group()
comparison.add_argument("--compare-trt", nargs=2, type=Path, metavar=("NV12", "P010"),
                        help="compare native and TensorRT on two 1920x1080 raw SDR clips")
comparison.add_argument("--compare-native", nargs=3, type=Path, metavar=("BASELINE", "NV12", "P010"),
                        help="require identical output to a baseline runtime on two 1920x1080 raw SDR clips")
parser.add_argument("--reexport", type=Path, help="also verify automatic fallback on a compatible re-export")
args = parser.parse_args()
if args.reexport and not args.compare_trt:
    parser.error("--reexport requires --compare-trt")
os.environ.pop("AJI_NATIVE", None)
cuda = c.WinDLL("nvcuda.dll")
loaded = c.WinDLL("kernel32").GetModuleHandleW
loaded.restype = c.c_void_p
loaded.argtypes = [c.c_wchar_p]
context, pixels = c.c_void_p(), c.c_void_p()


@contextmanager
def observer(dll, width, height, model, trt=False):
    create = dll.aji_observer_create
    create.restype = c.c_void_p
    path = str(model.resolve()).encode() if model else None
    error = c.create_string_buffer(2048)
    handle = c.c_void_p(create(context, width, height, path, None, None, None, error, c.c_size_t(len(error))))
    assert handle, error.value.decode(errors="replace")
    try:
        assert bool(loaded("aji_analysis_trt.dll")) == trt, "Unexpected observer backend"
        yield handle
        if not trt:
            assert not loaded("aji_analysis_trt.dll") and not loaded("nvinfer_11.dll")
    finally:
        dll.aji_observer_destroy(handle)


def frames():
    for fmt, path in enumerate(args.compare_trt or args.compare_native[1:], 1):
        stride = 1920 * fmt  # NV12 is 8-bit and P010 is stored in 16-bit words.
        size = stride * 1080
        frame = Frame(1920, 1080, fmt, 2, 1, 1, (pixels.value, pixels.value + size, 0), (stride, stride, 0))
        with path.open("rb") as f:
            assert path.stat().st_size > 0, f"Empty clip: {path}"
            while image := f.read(size * 3 // 2):
                assert len(image) == size * 3 // 2, f"Truncated frame: {path}"
                assert cuda.cuMemcpyHtoD_v2(pixels, c.c_char_p(image), c.c_size_t(len(image))) == 0
                yield frame


def samples(dll, model, trt=False, size=(96, 54)):
    width, height = size
    bgra = (c.c_ubyte * (width * height * 4))()
    crop = (c.c_int * 4)(0, 0, 1920, 1080)
    ms = c.c_double()
    timings, results = [], []
    with observer(dll, width, height, model, trt) as handle:
        for frame in frames():
            mask = (c.c_uint16 * (width * height))()
            warmup = 0 if results else 10
            for i in range(warmup + 10):
                assert dll.aji_observer_run(handle, c.byref(frame), crop, None, bgra, mask, c.byref(ms)) == 0
                if i >= warmup:
                    timings.append(ms.value)
            results.append((bytes(bgra), mask))
    backend = "TensorRT" if trt else "native"
    print(f"{backend} {model.name} gpu_ms n={len(timings)} median={median(timings):.3f} "
          f"p95={quantiles(timings, n=100, method='inclusive')[94]:.3f}")
    return results


def compare(native, reference):
    assert len(native) == len(reference)
    intersection = union = error = count = 0
    for (color, mask), (ref_color, ref_mask) in zip(native, reference):
        assert color == ref_color, "BGRA samples differ"
        for a, b in zip(mask, ref_mask):
            intersection += min(a, b) >= 32768
            union += max(a, b) >= 32768
            error += abs(a - b)
            count += 1
    assert 0 < union < count, "Use clips with both foreground and background"
    iou, mae = intersection / union, error / (65535 * count)
    print(f"{len(native)} frames, identical BGRA, pooled mask IoU={iou:.6f} MAE={mae:.6f}")
    assert iou >= 0.98 and mae <= 0.005, "Mask parity failed"


assert cuda.cuInit(0) == 0
assert cuda.cuDevicePrimaryCtxRetain(c.byref(context), 0) == 0
assert cuda.cuCtxPushCurrent_v2(context) == 0
try:
    # A bright square on a dark field in limited-range BT.709 NV12.
    y = bytes(235 if 12 <= x < 52 and 12 <= row < 52 else 16
              for row in range(64) for x in range(64))
    image = y + bytes([128]) * 2048
    capacity = 1920 * 1080 * 3 if args.compare_trt or args.compare_native else len(image)
    assert cuda.cuMemAlloc_v2(c.byref(pixels), c.c_size_t(capacity)) == 0
    assert cuda.cuMemcpyHtoD_v2(pixels, c.c_char_p(image), c.c_size_t(len(image))) == 0
    frame = Frame(64, 64, 1, 2, 1, 1, (pixels.value, pixels.value + len(y), 0), (64, 64, 0))
    crop = (c.c_int * 4)(0, 0, 64, 64)
    dll = c.CDLL(str(args.runtime.resolve() / "aji_analysis.dll"))
    colors = []
    for path in (None, args.model):
        with observer(dll, 32, 32, path) as handle:
            bgra = (c.c_ubyte * (32 * 32 * 4))()
            mask = (c.c_uint16 * (32 * 32))() if path else None
            ms = c.c_double()
            assert dll.aji_observer_run(handle, c.byref(frame), crop, None, bgra, mask, c.byref(ms)) == 0
            colors.append(bytes(bgra))
            if path:
                assert max(mask) > min(mask), "Mask has no spatial variation"
    assert colors[0] == colors[1] and colors[0][:4] == bytes([0, 0, 0, 255])
    center = 4 * (16 * 32 + 16)
    assert colors[0][center:center + 4] == bytes([255] * 4)
    print("PASS matching CUDA samples and native mask without TensorRT")
    if args.compare_native:
        baseline = c.CDLL(str(args.compare_native[0].resolve() / "aji_analysis.dll"))
        assert baseline._handle != dll._handle, "Supply two different observer builds"
        for size in ((96, 54), (320, 180)):
            print(f"{size[0]}x{size[1]} baseline then candidate")
            reference = samples(baseline, args.model, size=size)
            native = samples(dll, args.model, size=size)
            assert len(native) == len(reference)
            for i, ((color, mask), (ref_color, ref_mask)) in enumerate(zip(native, reference)):
                assert color == ref_color, f"BGRA differs on frame {i}"
                assert bytes(mask) == bytes(ref_mask), f"Mask differs on frame {i}"
            print(f"PASS {len(native)} frames with identical BGRA and 16-bit masks")
    elif args.compare_trt:
        native = samples(dll, args.model)
        if args.reexport:
            compare(native, samples(dll, args.reexport, trt=True))
        os.environ["AJI_NATIVE"] = "off"
        compare(native, samples(dll, args.model, trt=True))
finally:
    if pixels:
        cuda.cuMemFree_v2(pixels)
    cuda.cuCtxPopCurrent_v2(c.byref(context))
    cuda.cuDevicePrimaryCtxRelease_v2(0)
