"""Release benchmark: every model the native kernels run, on the video path (aji_trt, aji_vk, or
aji_dml), at fixed input sizes. Measures time per output frame and VRAM, and checks a candidate
build against a reference build (normally the last release) or against the committed baseline.

Each (case, size) runs in fresh processes, alternating builds (A B A B ...), so load placement
and clocks average out the same way for both. A process warms up, then times batches of frames
and reports medians. VRAM is the device memory the backend holds after warmup and while timing
(excluding the caller's device context and frame buffers).

For TensorRT and Vulkan, every case must log native execution. Without --trtexec, TensorRT
requests cached-only mode so a native refusal cannot start a builder from PATH. Cached TensorRT
fallbacks also fail. DirectML has no native kernels and times ONNX Runtime DirectML directly.

Typical release check (Windows, from the repo root):
  python bench/release_bench.py --reference <last release dir> --candidate build-win-release \
      --models <model dirs...> --cuda-runtime <cudart64_13.dll> --dll-dir <TensorRT dir>
Vulkan / DirectML check (Windows, no CUDA needed):
  python bench/release_bench.py --backend vulkan --candidate build-win-x64-vk --models <model dirs...>
Record a new baseline from the build being released with --write-baseline.
Uses only the Python standard library.
"""
import argparse
from contextlib import ExitStack
import ctypes as C
import datetime
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sanity'))
from temporal_workspace import Backend, Device, Frame, I, P, Params, S, bind, check, pixels  # noqa: E402

# name, kind, model file stem, scale. kind: video (single-frame chain model), temporal, rife.
CASES = [
    ('span-hd-balanced', 'video', '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16', 2),
    ('span-hd-performance', 'video', '2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16', 2),
    ('compact-sd', 'video', '2x_AnimeJaNai_SD_V1beta34_Compact_1x3xHxW_dyn-HW_strong_fp16_op21_dynamo', 2),
    ('span-s-2x', 'video', '2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16', 2),
    ('esrgan-2x', 'video', '2x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16', 2),
    ('esrgan-4x', 'video', '4x_MangaJaNai_1200p_V1_ESRGAN_70k_fp16', 4),
    ('fdat-m-2x', 'video', '2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16', 2),
    ('fdat-m-4x', 'video', '4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16', 4),
    ('fdat-xl-4x', 'video', '4x_IllustrationJaNai_V3detail_FDAT_XL_27k_fp16', 4),
    ('hat-l-4x', 'video', '4x_IllustrationJaNai_V3detail_HAT_L_28k_bf16', 4),
    ('dat2-4x', 'video', '4x_IllustrationJaNai_V3detail_DAT2_28k_bf16', 4),
    ('tfdat-2x', 'temporal', '2x_bndl_animefilm_v3_1x27xHxW_dyn-HW_fp16_op20', 2),
    ('temporalfix-s3', 'temporal', 'temporalfix_s3_v1_op18_fp16', 1),
    ('rife-4.26', 'rife', 'rife_v4.26', 1),
    ('rife-4.26-heavy', 'rife', 'rife_v4.26_heavy', 1),
    ('rife-4.22-lite', 'rife', 'rife_v4.22_lite', 1),
]
RIFE_CODES = {'rife_v4.26': 426, 'rife_v4.26_heavy': 4262, 'rife_v4.22_lite': 4221}
DEFAULT_SIZES = '640x480,1920x1080'


BACKENDS = ('tensorrt', 'vulkan', 'directml')
BACKEND_CONF = {'tensorrt': 'TensorRT', 'vulkan': 'Vulkan', 'directml': 'DirectML'}


def conf_text(kind, stem, backend_name='tensorrt'):
    native = 'off' if backend_name == 'directml' else 'on'
    lines = ['[global]', 'config_version=2', f'backend={BACKEND_CONF[backend_name]}', f'native={native}', 'logging=yes',
             '[slot_1]', 'profile_name=bench', 'chain_1_min_resolution=0x0', 'chain_1_max_resolution=0x0',
             'chain_1_min_fps=0', 'chain_1_max_fps=0']
    if kind == 'rife':
        lines += ['chain_1_rife=yes', f'chain_1_rife_model={RIFE_CODES[stem]}', 'chain_1_rife_ensemble=no',
                  'chain_1_rife_factor_numerator=2', 'chain_1_rife_factor_denominator=1',
                  'chain_1_rife_before_upscale=yes']
    elif stem.startswith('temporalfix'):
        lines += [f'chain_1_temporal_fix_model={stem}', 'chain_1_rife=no']
    else:
        lines += ['chain_1_model_1_resize_height_before_upscale=0',
                  'chain_1_model_1_resize_factor_before_upscale=100',
                  f'chain_1_model_1_name={stem}', 'chain_1_rife=no']
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- worker: one build, one case, one size

def backend(build, backend_name='tensorrt'):
    if backend_name == 'vulkan':
        return build / ('aji_vk.dll' if os.name == 'nt' else 'libaji_vk.so')
    if backend_name == 'directml':
        return build / 'aji_dml.dll'
    return build / ('aji_trt.dll' if os.name == 'nt' else 'libaji_trt.so')


def ran_native(log):
    detail = log.lower()
    return 'native kernels: ' in detail and 'native kernels not used' not in detail


def _guid(text):
    u = uuid.UUID(text)
    class GUID(C.Structure):
        _fields_ = [('Data1', C.c_uint32), ('Data2', C.c_uint16), ('Data3', C.c_uint16), ('Data4', C.c_ubyte * 8)]
    return GUID(u.fields[0], u.fields[1], u.fields[2], (C.c_ubyte * 8)(*u.bytes[8:]))


def _com_call(obj, slot, restype, *argtypes):
    vtbl = C.cast(obj, C.POINTER(C.POINTER(P))).contents
    fn = C.WINFUNCTYPE(restype, P, *argtypes)(vtbl[slot])
    return lambda *args: fn(obj, *args)


def _hr(hr, what):
    if hr < 0:
        raise RuntimeError(f'{what} failed: HRESULT 0x{hr & 0xffffffff:08x}')


class _D3D11TexDesc(C.Structure):
    _fields_ = [('Width', C.c_uint32), ('Height', C.c_uint32), ('MipLevels', C.c_uint32), ('ArraySize', C.c_uint32),
                ('Format', C.c_uint32), ('SampleCount', C.c_uint32), ('SampleQuality', C.c_uint32),
                ('Usage', C.c_uint32), ('BindFlags', C.c_uint32), ('CPUAccessFlags', C.c_uint32),
                ('MiscFlags', C.c_uint32)]


class _D3D11Mapped(C.Structure):
    _fields_ = [('pData', P), ('RowPitch', C.c_uint32), ('DepthPitch', C.c_uint32)]


class _DxgiMemInfo(C.Structure):
    _fields_ = [('Budget', C.c_uint64), ('CurrentUsage', C.c_uint64),
                ('AvailableForReservation', C.c_uint64), ('CurrentReservation', C.c_uint64)]


class _DxgiAdapterDesc1(C.Structure):
    _fields_ = [('Description', C.c_wchar * 128), ('VendorId', C.c_uint32), ('DeviceId', C.c_uint32),
                ('SubSysId', C.c_uint32), ('Revision', C.c_uint32), ('DedicatedVideoMemory', S),
                ('DedicatedSystemMemory', S), ('SharedSystemMemory', S), ('LuidLow', C.c_uint32),
                ('LuidHigh', C.c_int32), ('Flags', C.c_uint32)]


class D3D11Device:
    """Minimal D3D11 + DXGI device for aji_vk / aji_dml on Windows (stdlib ctypes only)."""
    _IID_IDXGIFACTORY1 = '770aae78-f26f-4dba-a829-253c83d1b387'
    _IID_IDXGIDEVICE = '54ec77fa-1377-44e6-8c32-88fd5f44c84c'
    _IID_IDXGIADAPTER3 = '645967a4-1392-4310-a798-8053ce3e93fd'

    def __init__(self, stack, adapter_index=-1):
        if os.name != 'nt':
            raise RuntimeError('D3D11 video path is Windows-only')
        dxgi = C.WinDLL('dxgi.dll')
        d3d11 = C.WinDLL('d3d11.dll')
        adapter = P()
        if adapter_index >= 0:
            create_fac = bind(dxgi, 'CreateDXGIFactory1', C.c_long, P, C.POINTER(P))
            fac = P()
            iid = _guid(self._IID_IDXGIFACTORY1)
            _hr(create_fac(C.byref(iid), C.byref(fac)), 'CreateDXGIFactory1')
            try:
                _hr(_com_call(fac, 12, C.c_long, C.c_uint32, C.POINTER(P))(adapter_index, C.byref(adapter)),
                    f'EnumAdapters1({adapter_index})')
            finally:
                _com_call(fac, 2, C.c_ulong)()
        self.dev = P()
        self.ctx = P()
        create_dev = bind(d3d11, 'D3D11CreateDevice', C.c_long,
                          P, C.c_uint32, P, C.c_uint32, P, C.c_uint32, C.c_uint32,
                          C.POINTER(P), P, C.POINTER(P))
        drv_type = 0 if adapter.value else 1  # UNKNOWN if adapter given, else HARDWARE
        try:
            _hr(create_dev(adapter, drv_type, None, 0, None, 0, 7, C.byref(self.dev), None, C.byref(self.ctx)),
                'D3D11CreateDevice')
        finally:
            if adapter.value:
                _com_call(adapter, 2, C.c_ulong)()
        stack.callback(lambda p=self.ctx: _com_call(p, 2, C.c_ulong)())
        stack.callback(lambda p=self.dev: _com_call(p, 2, C.c_ulong)())
        # Obtain IDXGIAdapter3 for local VRAM telemetry.
        dxgi_dev = P()
        iid_dev = _guid(self._IID_IDXGIDEVICE)
        _hr(_com_call(self.dev, 0, C.c_long, P, C.POINTER(P))(C.byref(iid_dev), C.byref(dxgi_dev)),
            'QueryInterface(IDXGIDevice)')
        raw_adapter = P()
        try:
            _hr(_com_call(dxgi_dev, 7, C.c_long, C.POINTER(P))(C.byref(raw_adapter)), 'IDXGIDevice::GetAdapter')
        finally:
            _com_call(dxgi_dev, 2, C.c_ulong)()
        self.adapter3 = P()
        iid_a3 = _guid(self._IID_IDXGIADAPTER3)
        try:
            _hr(_com_call(raw_adapter, 0, C.c_long, P, C.POINTER(P))(C.byref(iid_a3), C.byref(self.adapter3)),
                'QueryInterface(IDXGIAdapter3)')
        finally:
            _com_call(raw_adapter, 2, C.c_ulong)()
        stack.callback(lambda p=self.adapter3: _com_call(p, 2, C.c_ulong)())
        self._create_tex = _com_call(self.dev, 5, C.c_long, C.POINTER(_D3D11TexDesc), P, C.POINTER(P))
        self._map = _com_call(self.ctx, 14, C.c_long, P, C.c_uint32, C.c_uint32, C.c_uint32, C.POINTER(_D3D11Mapped))
        self._unmap = _com_call(self.ctx, 15, None, P, C.c_uint32)
        self._copy = _com_call(self.ctx, 47, None, P, P)
        self._flush = _com_call(self.ctx, 111, None)
        self._query_mem = _com_call(self.adapter3, 14, C.c_long, C.c_uint32, C.c_uint32, C.POINTER(_DxgiMemInfo))

    def _make_tex(self, w, h, dxgi_fmt, staging):
        desc = _D3D11TexDesc(
            Width=w, Height=h, MipLevels=1, ArraySize=1, Format=dxgi_fmt,
            SampleCount=1, SampleQuality=0,
            Usage=3 if staging else 0,
            BindFlags=0 if staging else 8,
            CPUAccessFlags=0x10000 if staging else 0,
            MiscFlags=0 if staging else (0x2 | 0x800),  # SHARED | SHARED_NTHANDLE
        )
        tex = P()
        _hr(self._create_tex(C.byref(desc), None, C.byref(tex)), f'CreateTexture2D({w}x{h})')
        return tex

    def frame(self, w, h, fmt, stack):
        dxgi_fmt = 104 if fmt == 2 else 103  # DXGI_FORMAT_P010 : DXGI_FORMAT_NV12
        tex = self._make_tex(w, h, dxgi_fmt, staging=False)
        stack.callback(lambda p=tex: _com_call(p, 2, C.c_ulong)())
        frame = Frame(w, h, fmt, 2, 1, 1)
        frame.planes[:] = (tex.value, 0, 0)
        frame.strides[:] = (0, 0, 0)
        return frame

    def upload(self, frame, data):
        w, h, fmt = frame.width, frame.height, frame.fmt
        bpp = 2 if fmt == 2 else 1
        row_bytes = w * bpp
        dxgi_fmt = 104 if fmt == 2 else 103
        stage = self._make_tex(w, h, dxgi_fmt, staging=True)
        try:
            mapped = _D3D11Mapped()
            _hr(self._map(stage, 0, 2, 0, C.byref(mapped)), 'Map(staging)')
            try:
                src = memoryview(data)
                pitch = mapped.RowPitch
                base = mapped.pData
                for y in range(h):
                    C.memmove(base + y * pitch, src[y * row_bytes:(y + 1) * row_bytes].tobytes(), row_bytes)
                uv_src_off = h * row_bytes
                uv_dst_base = base + h * pitch
                for y in range(h // 2):
                    s0 = uv_src_off + y * row_bytes
                    C.memmove(uv_dst_base + y * pitch, src[s0:s0 + row_bytes].tobytes(), row_bytes)
            finally:
                self._unmap(stage, 0)
            self._copy(P(frame.planes[0]), stage)
            self._flush()
        finally:
            _com_call(stage, 2, C.c_ulong)()

    def vram_used(self):
        info = _DxgiMemInfo()
        _hr(self._query_mem(0, 0, C.byref(info)), 'QueryVideoMemoryInfo')
        return info.CurrentUsage


class D3D11Backend:
    """aji_vk / aji_dml video backend wrapper over a caller-owned ID3D11Device."""
    def __init__(self, path, conf, model_dir, d3d11_dev, stack, slot=1):
        lib = C.CDLL(str(path.resolve()))
        self.error = bind(lib, 'aji_last_error', C.c_char_p, P)
        self.log = bind(lib, 'aji_current_log', C.c_char_p, P)
        self.configure = bind(lib, 'aji_configure', I, P, I, I, C.c_double, C.POINTER(I), C.POINTER(I))
        self.infer = bind(lib, 'aji_infer', I, P, C.POINTER(Frame), C.POINTER(Frame), P)
        self.radius = bind(lib, 'aji_temporal_radius', I, P)
        self.ingest = bind(lib, 'aji_ingest', I, P, C.POINTER(Frame), C.c_uint64, P)
        self.seq = bind(lib, 'aji_infer_seq', I, P, C.c_uint64, C.POINTER(Frame), P)
        self.rife = bind(lib, 'aji_infer_rife', I, P, C.POINTER(Frame), C.POINTER(Frame),
                         C.c_double, C.POINTER(Frame), P)
        self.flush = bind(lib, 'aji_flush', C.c_uint64, P, P)
        self.wait = bind(lib, 'aji_wait', I, P, C.c_uint64)
        params = Params(version=9, conf=os.fsencode(conf), models=os.fsencode(model_dir), slot=slot,
                        async_build=0, rife=os.fsencode(model_dir), d3d=d3d11_dev)
        self.ctx = P(bind(lib, 'aji_create', P, C.POINTER(Params))(C.byref(params)))
        if not self.ctx:
            raise RuntimeError(f'aji_create failed for {path.name}')
        stack.callback(bind(lib, 'aji_destroy', None, C.POINTER(P)), C.byref(self.ctx))

    def ok(self, rc):
        if rc:
            raise RuntimeError(f'aji status {rc}: {self.error(self.ctx)!r}')


def worker_d3d11(a):
    kind, stem, scale = a.kind, a.stem, a.scale
    w, h = a.width, a.height
    with ExitStack() as stack:
        if os.name == 'nt':
            for folder in {a.build, *a.dll_dir}:
                stack.enter_context(os.add_dll_directory(str(folder)))
        dev = D3D11Device(stack, a.adapter)
        count = {'video': 4, 'temporal': 9, 'rife': 8}[kind]
        ins = [dev.frame(w, h, 1, stack) for _ in range(count)]
        # DirectML and Windows aji_vk require output format to match input NV12.
        outs = [dev.frame(w * scale, h * scale, 1, stack) for _ in ins]
        for i, frame in enumerate(ins):
            dev.upload(frame, pixels(w, h, i, False))
        initial = dev.vram_used()
        peak = initial

        def sample():
            nonlocal peak
            peak = max(peak, dev.vram_used())

        conf = Path(stack.enter_context(TemporaryDirectory())) / 'bench.conf'
        conf.write_text(conf_text(kind, stem, a.backend), encoding='utf-8')
        api = D3D11Backend(backend(a.build, a.backend), conf, a.model_dir, dev.dev, stack, 1)
        ow, oh = I(), I()
        t0 = time.perf_counter()
        rc = api.configure(api.ctx, w, h, 24000 / 1001, C.byref(ow), C.byref(oh))
        configure_s = time.perf_counter() - t0
        log = lambda: api.log(api.ctx).decode(errors='replace')  # noqa: E731
        want = 0 if kind == 'rife' else 1
        if rc != want or (ow.value, oh.value) != (w * scale, h * scale):
            return {'error': f'configure returned {rc}, {ow.value}x{oh.value}: {api.error(api.ctx)!r}',
                    'log': log()}
        text = log()
        is_native = ran_native(text)
        if a.backend == 'vulkan' and not is_native:
            return {'error': 'native kernels not used', 'log': text}
        radius = api.radius(api.ctx)

        def sync():
            ticket = api.flush(api.ctx, None)
            if ticket:
                api.ok(api.wait(api.ctx, ticket))

        def issue(i):
            a_ = C.byref(ins[i % len(ins)])
            out = C.byref(outs[i % len(outs)])
            if kind == 'rife':
                api.ok(api.rife(api.ctx, a_, C.byref(ins[(i + 1) % len(ins)]), 0.5, out, None))
            elif kind == 'temporal':
                api.ok(api.ingest(api.ctx, a_, i, None))
                api.ok(api.seq(api.ctx, max(0, i - radius), out, None))
            else:
                api.ok(api.infer(api.ctx, a_, out, None))

        # Warm up: at least 8 frames (or 2 if a single frame is slow), up to 32 or ~1.5 s.
        n, start = 0, time.perf_counter()
        while n < 2 or (n < 8 and time.perf_counter() - start < 5.0) or (n < 32 and time.perf_counter() - start < 1.5):
            issue(n)
            sync()
            n += 1
        sample()
        probe_n = 1 if (time.perf_counter() - start) / max(n, 1) > 0.5 else 4
        last = time.perf_counter()
        for _ in range(probe_n):
            issue(n)
            n += 1
        sync()
        estimate_ms = (time.perf_counter() - last) * 1000 / probe_n
        batch = max(1, min(16, round(60 / max(estimate_ms, 0.01))))
        min_batches = 3 if estimate_ms > 500 else 8

        wall = []
        start = time.perf_counter()
        while len(wall) < min_batches or (time.perf_counter() - start < a.seconds and len(wall) < 200):
            t = time.perf_counter_ns()
            for _ in range(batch):
                issue(n)
                n += 1
            sync()
            wall.append((time.perf_counter_ns() - t) / (batch * 1e6))
            sample()
        m_fam = re.search(r';\s*Vulkan\s+(\w+)', text)
        res = {'wall_ms': median(wall), 'gpu_ms': median(wall), 'vram_mb': max(0.0, (peak - initial) / 2**20),
               'native': is_native, 'batch': batch, 'batches': len(wall), 'configure_s': configure_s,
               'output': [w * scale, h * scale]}
        if m_fam:
            res['vk_family'] = m_fam.group(1)
        return res


def worker(a):
    kind, stem, scale = a.kind, a.stem, a.scale
    w, h = a.width, a.height
    with ExitStack() as stack:
        if os.name == 'nt':
            for folder in {a.build, a.cuda_runtime.parent, *a.dll_dir}:
                stack.enter_context(os.add_dll_directory(str(folder)))
        dev = Device(a.cuda_runtime, stack)
        count = {'video': 4, 'temporal': 9, 'rife': 8}[kind]
        ins = [dev.frame(w, h, 1, stack) for _ in range(count)]
        out_fmt = 2 if kind == 'video' else 1
        outs = [dev.frame(w * scale, h * scale, out_fmt, stack) for _ in ins]
        for i, frame in enumerate(ins):
            dev.upload(frame, pixels(w, h, i, False))
        mem = bind(dev.lib, 'cudaMemGetInfo', I, C.POINTER(S), C.POINTER(S))
        free, total = S(), S()
        check(mem(C.byref(free), C.byref(total)))
        initial, low = free.value, free.value

        def sample():
            nonlocal low
            check(mem(C.byref(free), C.byref(total)))
            low = min(low, free.value)

        conf = Path(stack.enter_context(TemporaryDirectory())) / 'bench.conf'
        conf.write_text(conf_text(kind, stem), encoding='utf-8')
        api = Backend(backend(a.build), conf, a.model_dir, stack, 1,
                      a.trtexec, cached_only=a.trtexec is None)
        ow, oh = I(), I()
        t0 = time.perf_counter()
        rc = api.configure(api.ctx, w, h, 24000 / 1001, C.byref(ow), C.byref(oh))
        configure_s = time.perf_counter() - t0
        log = lambda: api.log(api.ctx).decode(errors='replace')  # noqa: E731
        want = 0 if kind == 'rife' else 1
        if rc != want or (ow.value, oh.value) != (w * scale, h * scale):
            return {'error': f'configure returned {rc}, {ow.value}x{oh.value}: {api.error(api.ctx)!r}',
                    'log': log()}
        text = log()
        if not ran_native(text):
            return {'error': 'native kernels not used', 'log': text}
        radius = api.radius(api.ctx)

        def issue(i):
            a_ = C.byref(ins[i % len(ins)])
            out = C.byref(outs[i % len(outs)])
            if kind == 'rife':
                api.ok(api.rife(api.ctx, a_, C.byref(ins[(i + 1) % len(ins)]), 0.5, out, dev.stream))
            elif kind == 'temporal':
                api.ok(api.ingest(api.ctx, a_, i, dev.stream))
                api.ok(api.seq(api.ctx, max(0, i - radius), out, dev.stream))
            else:
                api.ok(api.infer(api.ctx, a_, out, dev.stream))

        events = [P(), P()]
        for event in events:
            check(bind(dev.lib, 'cudaEventCreate', I, C.POINTER(P))(C.byref(event)))
            stack.callback(bind(dev.lib, 'cudaEventDestroy', I, P), event)
        record = bind(dev.lib, 'cudaEventRecord', I, P, P)
        done = bind(dev.lib, 'cudaEventSynchronize', I, P)
        elapsed = bind(dev.lib, 'cudaEventElapsedTime', I, C.POINTER(C.c_float), P, P)

        # Warm up: at least 8 frames, up to 32 or about 1.5 s.
        n, start = 0, time.perf_counter()
        while n < 8 or (n < 32 and time.perf_counter() - start < 1.5):
            issue(n)
            check(dev.sync(dev.stream))
            n += 1
        sample()
        last = time.perf_counter()
        for _ in range(4):
            issue(n)
            n += 1
        check(dev.sync(dev.stream))
        estimate_ms = (time.perf_counter() - last) * 1000 / 4
        batch = max(1, min(16, round(60 / max(estimate_ms, 0.01))))

        wall, gpu = [], []
        start = time.perf_counter()
        while len(wall) < 8 or (time.perf_counter() - start < a.seconds and len(wall) < 200):
            check(record(events[0], dev.stream))
            t = time.perf_counter_ns()
            for _ in range(batch):
                issue(n)
                n += 1
            check(record(events[1], dev.stream))
            check(done(events[1]))
            wall.append((time.perf_counter_ns() - t) / (batch * 1e6))
            ms = C.c_float()
            check(elapsed(C.byref(ms), *events))
            gpu.append(ms.value / batch)
            sample()
        return {'wall_ms': median(wall), 'gpu_ms': median(gpu), 'vram_mb': (initial - low) / 2**20,
                'native': True, 'batch': batch, 'batches': len(wall), 'configure_s': configure_s,
                'output': [w * scale, h * scale]}


# ---------------------------------------------------------------- driver

def find_models(roots):
    found = {}
    for root in roots:
        for path in root.rglob('*.onnx'):
            found.setdefault(path.stem, path)
    return found


def gpu_info(backend_name='tensorrt', adapter_index=-1):
    if backend_name == 'tensorrt':
        try:
            out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,power.limit,'
                                           'power.default_limit', '--format=csv,noheader'], text=True).splitlines()[0]
            name, driver, memory, power, default = (x.strip() for x in out.split(','))
            return {'name': name, 'driver': driver, 'memory': memory, 'power_limit': power, 'default_power_limit': default}
        except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
            return {}
    info = {'backend': backend_name, 'os': f'{platform.system()} {platform.version()}'}
    if os.name == 'nt':
        try:
            with ExitStack() as stack:
                dev = D3D11Device(stack, adapter_index)
                desc = _DxgiAdapterDesc1()
                _hr(_com_call(dev.adapter3, 10, C.c_long, C.POINTER(_DxgiAdapterDesc1))(C.byref(desc)), 'GetDesc1')
                info['name'] = desc.Description.strip()
                info['vendor'] = f'0x{desc.VendorId:04x}'
                info['device'] = f'0x{desc.DeviceId:04x}'
                info['memory'] = f'{round(desc.DedicatedVideoMemory / 2**20)} MiB'
            ps = subprocess.check_output(
                ['powershell', '-NoProfile', '-Command',
                 'Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress'],
                text=True, stderr=subprocess.DEVNULL)
            rows = json.loads(ps)
            if isinstance(rows, dict):
                rows = [rows]
            for row in rows:
                if row.get('Name', '').strip() == info.get('name'):
                    info['driver'] = row.get('DriverVersion', '').strip()
                    break
        except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError):
            pass
    if backend_name == 'vulkan' and os.environ.get('AJI_VK_FAMILY'):
        info['vk_family'] = os.environ['AJI_VK_FAMILY']
    return info


def run_worker(a, build, case, size, model):
    name, kind, stem, scale = case
    cmd = [sys.executable, '-I', __file__, '--worker', '--backend', a.backend, '--build', str(build),
           '--kind', kind, '--stem', stem, '--scale', str(scale), '--width', str(size[0]), '--height', str(size[1]),
           '--model-dir', str(model.parent), '--seconds', str(a.seconds)]
    if a.cuda_runtime:
        cmd += ['--cuda-runtime', str(a.cuda_runtime)]
    if a.adapter >= 0:
        cmd += ['--adapter', str(a.adapter)]
    for d in a.dll_dir:
        cmd += ['--dll-dir', str(d)]
    if a.trtexec:
        cmd += ['--trtexec', str(a.trtexec)]
    env = os.environ.copy()
    if a.vk_family:
        env['AJI_VK_FAMILY'] = a.vk_family
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = p.stdout.strip().splitlines()
    if not p.returncode and lines:
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    return {'error': f'worker exited {p.returncode}: {(p.stderr or p.stdout).strip()[-600:]}'}


def combine(runs):
    errors = [r for r in runs if 'error' in r]
    if errors:
        return {'error': errors[0]['error'], 'log': errors[0].get('log', '')[-3000:]}
    wall = [r['wall_ms'] for r in runs]
    m = median(wall)
    return {'ms': round(m, 3), 'gpu_ms': round(median(r['gpu_ms'] for r in runs), 3),
            'fps': round(1000 / m, 1), 'vram_mb': round(max(r['vram_mb'] for r in runs)),
            'spread_pct': round(100 * (max(wall) - min(wall)) / m, 2), 'runs_ms': [round(x, 3) for x in wall]}


def verdict(ref, cand, tol, vram_tol):
    """Return (status, notes) for a candidate against a reference result."""
    if 'error' in cand:
        return 'FAIL', 'candidate: ' + cand['error']
    if ref is None:
        return 'new', 'reference: not in baseline'
    if 'error' in ref:
        return 'FAIL', 'reference: ' + ref['error']
    limit = max(tol, ref.get('spread_pct', 0), cand.get('spread_pct', 0))
    dt = 100 * (cand['ms'] / ref['ms'] - 1)
    dv = cand['vram_mb'] - ref['vram_mb']
    notes = []
    if dt > limit:
        notes.append(f'{dt:+.1f}% time (limit {limit:.1f}%)')
    if dv > vram_tol:
        notes.append(f'{dv:+.0f} MB VRAM (limit +{vram_tol} MB)')
    return ('FAIL' if notes else 'ok'), '; '.join(notes)


def fmt_row(name, size, ref, cand, status='', note=''):
    def cell(r, key, f):
        return '-' if not r or 'error' in r else f.format(r[key])
    size_text = f'{size[0]}x{size[1]}'
    if not status:
        return (f'| {name} | {size_text} | {cell(cand, "ms", "{:.2f}")} | {cell(cand, "fps", "{:.1f}")} | '
                f'{cell(cand, "vram_mb", "{:.0f}")} | {cell(cand, "spread_pct", "{:.1f}%")} | '
                f'{cand.get("error", "") if cand else ""} |')
    dt = dv = '-'
    if ref is not None and 'error' not in ref and 'error' not in cand:
        dt = f'{100 * (cand["ms"] / ref["ms"] - 1):+.1f}%'
        dv = f'{cand["vram_mb"] - ref["vram_mb"]:+.0f}'
    return (f'| {name} | {size_text} | {cell(ref, "ms", "{:.2f}")} | {cell(cand, "ms", "{:.2f}")} | {dt} | '
            f'{cell(ref, "vram_mb", "{:.0f}")} | {cell(cand, "vram_mb", "{:.0f}")} | {dv} | {status} {note} |')


def header(paired):
    if paired:
        return ('| case | input | ref ms | cand ms | time | ref MB | cand MB | VRAM | result |\n'
                '|---|---|---|---|---|---|---|---|---|')
    return '| case | input | ms/frame | fps | VRAM MB | spread |  |\n|---|---|---|---|---|---|---|'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--backend', choices=BACKENDS, default='tensorrt',
                   help='backend to benchmark (default tensorrt)')
    p.add_argument('--candidate', type=Path, help='build dir (or unpacked release) holding the backend DLL/SO')
    p.add_argument('--reference', type=Path, help='build to compare against, normally the last release')
    p.add_argument('--models', type=Path, nargs='+', help='folders searched (recursively) for the model files')
    p.add_argument('--cuda-runtime', type=Path, help='cudart64_13.dll (or libcudart.so.13); required for --backend tensorrt')
    p.add_argument('--adapter', type=int, default=-1, help='DXGI adapter index for vulkan/directml (default: system default)')
    p.add_argument('--vk-family', choices=('cm16', 'sg16', 'plain'), help='force AJI_VK_FAMILY for --backend vulkan')
    p.add_argument('--dll-dir', type=Path, action='append', default=[], help='extra DLL folder (TensorRT / ORT)')
    p.add_argument('--trtexec', type=Path, help='allow building a fallback engine for diagnosis (fallback still fails the case)')
    p.add_argument('--sizes', default=DEFAULT_SIZES, help=f'input sizes, default {DEFAULT_SIZES}')
    p.add_argument('--cases', help='comma-separated case names (default all): ' + ', '.join(c[0] for c in CASES))
    p.add_argument('--runs', type=int, default=3, help='processes per build per case (default 3)')
    p.add_argument('--seconds', type=float, default=3.0, help='timed seconds per process (default 3)')
    p.add_argument('--tolerance', type=float, help='allowed slowdown in percent, raised to the measured '
                   'run-to-run spread when that is larger (default 3 against --reference, 5 against --baseline)')
    p.add_argument('--vram-tolerance', type=int, default=64, help='allowed extra VRAM in MB (default 64)')
    p.add_argument('--baseline', type=Path, help='compare the candidate with this baseline JSON instead of a '
                   'reference build (looser: different day, different process state)')
    p.add_argument('--write-baseline', type=Path, help='save the candidate results as a baseline JSON')
    p.add_argument('--label', help='version label stored with --write-baseline, e.g. v0.35.1')
    p.add_argument('--output', type=Path, help='save all results as JSON')
    # worker-only
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--build', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--kind', help=argparse.SUPPRESS)
    p.add_argument('--stem', help=argparse.SUPPRESS)
    p.add_argument('--scale', type=int, help=argparse.SUPPRESS)
    p.add_argument('--width', type=int, help=argparse.SUPPRESS)
    p.add_argument('--height', type=int, help=argparse.SUPPRESS)
    p.add_argument('--model-dir', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(a) if a.backend == 'tensorrt' else worker_d3d11(a)))
        return
    if not a.candidate or not a.models:
        p.error('--candidate and --models are required')
    if a.backend == 'tensorrt' and not a.cuda_runtime:
        p.error('--cuda-runtime is required for --backend tensorrt')
    if a.reference and a.baseline:
        p.error('use --reference or --baseline, not both')
    if a.tolerance is None:
        a.tolerance = 5.0 if a.baseline else 3.0
    if a.cuda_runtime:
        a.cuda_runtime = a.cuda_runtime.resolve(strict=True)
    a.dll_dir = [d.resolve(strict=True) for d in a.dll_dir]
    builds = {'candidate': a.candidate.resolve(strict=True)}
    if a.reference:
        builds = {'reference': a.reference.resolve(strict=True), **builds}
    for b in builds.values():
        if not backend(b, a.backend).is_file():
            p.error(f'{b} has no {backend(b, a.backend).name}')
    sizes = [tuple(int(v) for v in s.lower().split('x')) for s in a.sizes.split(',')]
    wanted = a.cases.split(',') if a.cases else [c[0] for c in CASES]
    unknown = set(wanted) - {c[0] for c in CASES}
    if unknown:
        p.error(f'unknown cases: {", ".join(sorted(unknown))}')
    cases = [c for c in CASES if c[0] in wanted]
    models = find_models([m.resolve(strict=True) for m in a.models])
    baseline = json.loads(a.baseline.read_text(encoding='utf-8')) if a.baseline else None
    info = gpu_info(a.backend, a.adapter)
    if a.vk_family:
        info['vk_family'] = a.vk_family
    if a.backend == 'tensorrt':
        print(f'# {info.get("name", "GPU")}, driver {info.get("driver", "?")}, power limit '
              f'{info.get("power_limit", "?")} (default {info.get("default_power_limit", "?")}), '
              f'{datetime.datetime.now().astimezone().isoformat(timespec="minutes")}', flush=True)
    else:
        fam = f', family {info["vk_family"]}' if 'vk_family' in info else ''
        print(f'# {info.get("name", "GPU")}, driver {info.get("driver", "?")}, backend {a.backend}{fam}, '
              f'{datetime.datetime.now().astimezone().isoformat(timespec="minutes")}', flush=True)
    print(f'# ' + ', '.join(f'{k} {v}' for k, v in builds.items()), flush=True)
    paired = a.reference is not None or baseline is not None
    print(header(paired), flush=True)
    results, failed = {}, False

    for size in sizes:
        for case in cases:
            name, kind, stem, scale = case
            key = f'{name}@{size[0]}x{size[1]}'
            model = models.get(stem)
            if model is None:
                entry = {'candidate': {'error': f'model {stem}.onnx not found under --models'}}
            else:
                runs = {k: [] for k in builds}
                for i in range(a.runs):
                    order = list(builds) if i % 2 == 0 else list(builds)[::-1]
                    for k in order:
                        r = run_worker(a, builds[k], case, size, model)
                        if k == 'candidate' and 'vk_family' in r and 'vk_family' not in info:
                            info['vk_family'] = r['vk_family']
                        runs[k].append(r)
                entry = {k: combine(v) for k, v in runs.items()}
            ref = entry.get('reference')
            if baseline is not None:
                ref = baseline['cases'].get(key)
            if paired:
                status, note = verdict(ref, entry['candidate'], a.tolerance, a.vram_tolerance)
                entry['status'] = status
                failed |= status == 'FAIL'
                print(fmt_row(name, size, ref, entry['candidate'], status, note), flush=True)
            else:
                failed |= 'error' in entry['candidate']
                print(fmt_row(name, size, None, entry['candidate']), flush=True)
            results[key] = entry
            if a.output:
                a.output.write_text(json.dumps({'gpu': info, 'builds': {k: str(v) for k, v in builds.items()},
                                                'results': results}, indent=2), encoding='utf-8')
    if a.write_baseline and failed:
        print(f'Baseline {a.write_baseline} was not written because one or more cases failed.', file=sys.stderr)
    elif a.write_baseline:
        cases_out = {}
        if a.write_baseline.exists():
            # Runs of the same label add to one baseline (e.g. one size at a time).
            old = json.loads(a.write_baseline.read_text(encoding='utf-8'))
            if old.get('label') == (a.label or ''):
                cases_out = old['cases']
        for key, entry in results.items():
            c = dict(entry['candidate'])
            c.pop('log', None)
            cases_out[key] = c
        path_desc = {'tensorrt': 'video (aji_trt), NV12 in',
                     'vulkan': 'video (aji_vk), NV12 in',
                     'directml': 'video (aji_dml), NV12 in'}[a.backend]
        a.write_baseline.write_text(json.dumps({
            'label': a.label or '', 'date': datetime.date.today().isoformat(), 'gpu': info,
            'method': {'runs': a.runs, 'seconds': a.seconds, 'path': path_desc,
                       'ms': 'median wall time per output frame, batches of frames in flight'},
            'cases': cases_out}, indent=2) + '\n', encoding='utf-8')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
