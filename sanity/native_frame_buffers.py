"""Compare a live HD FP16 context with a reference across shared and owned RGB buffers.
Run once per backend pair (aji_cuda and aji_trt) with the shipped HD V3.1 models.
"""
import argparse
from contextlib import ExitStack
import ctypes as C
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from temporal_workspace import Backend, Device, I, pixels, same


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--backend', type=Path, required=True)
    p.add_argument('--cuda-runtime', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    a = p.parse_args()
    balanced = '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16'
    performance = '2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16'
    # A 50% resize forces owned buffers. On HD Performance switch from
    # direct planar output back to P010, rotating the planes on graph replay.
    cases = [(balanced, 1920, 1080, 100, 1), (performance, 1920, 1080, 50, 1),
             (performance, 1918, 802, 100, 2), (balanced, 1442, 1058, 100, 1),
             (balanced, 1920, 1080, 50, 1), (performance, 1920, 1080, 100, 1)]
    with ExitStack() as stack:
        if os.name == 'nt':
            for path in {a.reference, a.backend, a.cuda_runtime}:
                stack.enter_context(os.add_dll_directory(str(path.resolve().parent)))
        dev = Device(a.cuda_runtime, stack)
        conf = Path(stack.enter_context(TemporaryDirectory())) / 'hd.conf'
        apis = []
        count = 0
        for model, w, h, pct, fmt in cases:
            conf.write_text('[global]\nconfig_version=2\nnative=on\nlogging=yes\n'
                            f'[slot_1]\nchain_1_model_1_name={model}\n'
                            f'chain_1_model_1_resize_factor_before_upscale={pct}\n')
            if not apis:
                apis = [Backend(lib, conf, a.models, stack) for lib in (a.reference, a.backend)]
            for api in apis:
                ow, oh = I(), I()
                rc = api.configure(api.ctx, w, h, 24, C.byref(ow), C.byref(oh))
                log = api.log(api.ctx).decode(errors='replace')
                if (rc != 1 or (ow.value, oh.value) != (w * pct // 50, h * pct // 50)
                        or model not in log or 'fused gate and projection' not in log or 'FP8' in log):
                    raise RuntimeError(f'configure {w}x{h}: {api.error(api.ctx)!r}\n{log}')
            with ExitStack() as surfaces:
                inputs = [dev.frame(w, h, fmt, surfaces) for _ in range(4)]
                for i, frame in enumerate(inputs):
                    dev.upload(frame, pixels(w, h, i, False, fmt))
                direct = model == performance and (w, h, pct) == (1920, 1080, 100)
                for out_fmt in ((2, 3, 2) if direct else (2,)):
                    with ExitStack() as buffers:
                        outputs = [[dev.frame(ow.value, oh.value, out_fmt, buffers) for _ in inputs] for _ in apis]
                        for offset in range(3):
                            for api, frames in zip(apis, outputs):
                                for i, out in enumerate(frames):
                                    inp = inputs[(i + offset) % len(inputs)]
                                    api.ok(api.infer(api.ctx, C.byref(inp), C.byref(out), dev.stream))
                            for left, right in zip(*outputs):
                                same(f'{model} {w}x{h} {pct}% format {out_fmt} frame {count}',
                                     dev.read(left), dev.read(right))
                                count += 1
    print(f'{a.backend.name}: {count} complete P010 and YUV444P16 outputs matched the reference')


if __name__ == '__main__':
    main()
