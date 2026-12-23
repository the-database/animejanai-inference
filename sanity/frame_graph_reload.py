"""Frame graphs across contexts that unload and reload the backend, as a player does per file.

The dispatcher frees the backend library when a context is destroyed, so a player that makes a
context per file (mpv) loads it anew each time while the CUDA runtime stays loaded. This creates
a context per size through the dispatcher, queues pipelined frames on a stream and destroys it,
for several rounds of sizes. libaji 0.33.0 crashed here within a few contexts (the runtime's
kernel-node calls resolved stale entries of an unloaded library). It passes when every context
captures an updatable graph, none falls back to staging and the process survives.
"""
import argparse
import ctypes as C
import os
from pathlib import Path
import random

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--dispatcher', type=Path, required=True, help='aji.dll / libaji.so, with the backend beside it')
p.add_argument('--cuda-runtime', type=Path, required=True)
p.add_argument('--conf', type=Path, required=True)
p.add_argument('--models', type=Path, required=True)
p.add_argument('--slot', type=int, default=1002)
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--frames', type=int, default=12)
p.add_argument('--expect-direct444', action='store_true',
               help='require direct YUV444P16 capture on an eligible HD Performance GPU')
a = p.parse_args()

P, I, S = C.c_void_p, C.c_int, C.c_size_t
log_fn = C.CFUNCTYPE(None, P, I, C.c_char_p)

class Params(C.Structure):
    _fields_ = [('version', C.c_uint32), ('context', P), ('conf', C.c_char_p), ('models', C.c_char_p),
                ('trtexec', C.c_char_p), ('environment', C.c_char_p), ('slot', I), ('rife', C.c_char_p),
                ('async_build', I), ('d3d', P), ('engine', C.c_char_p), ('width', I), ('height', I),
                ('log', log_fn), ('opaque', P)]

class Frame(C.Structure):
    _fields_ = [(name, I) for name in ('width', 'height', 'format', 'matrix', 'range', 'siting')] + [
        ('planes', P * 3), ('strides', C.c_ssize_t * 3)]

def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.argtypes, f.restype = args, result
    return f

def ck(rc):
    if rc:
        raise RuntimeError(f'CUDA error {rc}')

if os.name == 'nt':
    dirs = [os.add_dll_directory(str(d.resolve())) for d in {a.dispatcher.parent, a.cuda_runtime.parent}]
cuda, lib = C.CDLL(str(a.cuda_runtime.resolve())), C.CDLL(str(a.dispatcher.resolve()))
alloc = bind(cuda, 'cudaMalloc', I, C.POINTER(P), S)
free = bind(cuda, 'cudaFree', I, P)
fill = bind(cuda, 'cudaMemsetAsync', I, P, I, S, P)
sync = bind(cuda, 'cudaStreamSynchronize', I, P)
stream = P()
ck(bind(cuda, 'cudaStreamCreateWithFlags', I, C.POINTER(P), I)(C.byref(stream), 1))
create = bind(lib, 'aji_create', P, C.POINTER(Params))
configure = bind(lib, 'aji_configure', I, P, I, I, C.c_double, C.POINTER(I), C.POINTER(I))
infer = bind(lib, 'aji_infer', I, P, C.POINTER(Frame), C.POINTER(Frame), P)
flush = bind(lib, 'aji_flush', C.c_uint64, P, P)
wait = bind(lib, 'aji_wait', I, P, C.c_uint64)
last_error = bind(lib, 'aji_last_error', C.c_char_p, P)
destroy = bind(lib, 'aji_destroy', None, C.POINTER(P))
messages = []
callback = log_fn(lambda _, level, line: messages.append(line.decode(errors='replace')))

def geometry(w, h, fmt):
    row = w * (1 if fmt == 1 else 2)
    return [(row, h), (row, h // 2)] if fmt in (1, 2) else [(row, h)] * 3

def surface(w, h, fmt, k):
    frame = Frame(w, h, fmt, 1, 1, 1)
    for j, (row, rows) in enumerate(geometry(w, h, fmt)):
        pitch = (row + 255) // 256 * 256 + 256 * (k % 2)
        ptr = P()
        ck(alloc(C.byref(ptr), pitch * rows))
        ck(fill(ptr, 0x40 + 17 * k, pitch * rows, None))
        frame.planes[j], frame.strides[j] = ptr.value, pitch
    return frame

# NV12/P010 in; NV12, P010 and 16-bit 4:4:4 out (mpv's output); portrait and odd chroma heights.
sizes = [(1920, 1080), (1280, 720), (720, 480), (1080, 1920), (854, 480), (720, 1280), (640, 360),
         (1440, 1080), (960, 540), (1920, 800), (480, 854), (768, 576), (1280, 642)]
formats = [(1, 1), (2, 3), (1, 3), (2, 2)]
rng = random.Random(7)
contexts = 0
for rnd in range(a.rounds):
    for w, h in (sizes if rnd == 0 else rng.sample(sizes, len(sizes))):
        infmt, outfmt = formats[contexts % len(formats)]
        if (w, h) == (1920, 1080):
            outfmt = 3  # Cover direct 4K YUV444P16 output on HD Performance in every round.
        params = Params(version=9, slot=a.slot, log=callback, conf=os.fsencode(a.conf),
                        models=os.fsencode(a.models))
        start_log = len(messages)
        ctx = P(create(C.byref(params)))
        if not ctx:
            raise RuntimeError('aji_create failed')
        ow, oh = I(), I()
        if configure(ctx, w, h, 23.976, C.byref(ow), C.byref(oh)) != 1:
            raise RuntimeError(f'configure {w}x{h}: {last_error(ctx)}')
        ins = [surface(w, h, infmt, k) for k in range(4)]
        outs = [surface(ow.value, oh.value, outfmt, k) for k in range(4)]
        tickets = []
        for n in range(a.frames):
            if infer(ctx, C.byref(ins[n % 4]), C.byref(outs[(n * 3) % 4]), stream):
                raise RuntimeError(f'{w}x{h}: {last_error(ctx)}')
            tickets.append(flush(ctx, stream))
            while len(tickets) > 3:
                if wait(ctx, tickets.pop(0)):
                    raise RuntimeError(f'{w}x{h}: {last_error(ctx)}')
        for t in tickets:
            if wait(ctx, t):
                raise RuntimeError(f'{w}x{h}: {last_error(ctx)}')
        ck(sync(stream))
        destroy(C.byref(ctx))
        for frame in ins + outs:
            for ptr in frame.planes:
                if ptr:
                    ck(free(ptr))
        if a.expect_direct444 and (w, h) == (1920, 1080):
            if not any('direct YUV444P16' in m for m in messages[start_log:]):
                raise RuntimeError('expected direct YUV444P16 after reload')
        contexts += 1
        print(f'context {contexts}: {w}x{h} fmt {infmt}->{outfmt} ok', flush=True)

captures = sum('captured updatable frame graph' in m for m in messages)
fallbacks = sum('using staged fallback' in m for m in messages)
if captures != contexts or fallbacks:
    raise RuntimeError(f'{contexts} contexts: {captures} updatable captures, {fallbacks} staged fallbacks')
print(f'{contexts} contexts, each with an updatable frame graph; no fallback', flush=True)
