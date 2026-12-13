"""Release benchmark: every model the native CUDA kernels run, on the video path (aji_trt), at fixed
input sizes. Measures time per output frame and VRAM, and checks a candidate build against a
reference build (normally the last release) or against the committed baseline.

Each (case, size) runs in fresh processes, alternating builds (A B A B ...), so load placement
and clocks average out the same way for both. A process warms up, then times batches of frames
with CUDA events on its stream and with the wall clock, and reports medians. VRAM is the device
memory the backend holds after warmup and while timing (free memory before aji_create minus the
lowest free memory seen), so it excludes the CUDA context and the caller's frames.

Every case must log native execution. Without --trtexec, request cached-only mode so a
native refusal cannot start a builder from PATH. Cached TensorRT fallbacks also fail.

Typical release check (Windows, from the repo root):
  python bench/release_bench.py --reference <last release dir> --candidate build-win-release \
      --models <model dirs...> --cuda-runtime <cudart64_13.dll> --dll-dir <TensorRT dir>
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
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sanity'))
from temporal_workspace import Backend, Device, I, P, S, bind, check, pixels  # noqa: E402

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


def conf_text(kind, stem):
    lines = ['[global]', 'config_version=2', 'backend=TensorRT', 'native=on', 'logging=yes',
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

def backend(build):
    return build / ('aji_trt.dll' if os.name == 'nt' else 'libaji_trt.so')


def ran_native(log):
    detail = log.lower()
    return 'native kernels: ' in detail and 'native kernels not used' not in detail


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


def gpu_info():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,power.limit,'
                                       'power.default_limit', '--format=csv,noheader'], text=True).splitlines()[0]
        name, driver, memory, power, default = (x.strip() for x in out.split(','))
        return {'name': name, 'driver': driver, 'memory': memory, 'power_limit': power, 'default_power_limit': default}
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return {}


def run_worker(a, build, case, size, model):
    name, kind, stem, scale = case
    cmd = [sys.executable, '-I', __file__, '--worker', '--build', str(build), '--kind', kind, '--stem', stem,
           '--scale', str(scale), '--width', str(size[0]), '--height', str(size[1]),
           '--model-dir', str(model.parent), '--cuda-runtime', str(a.cuda_runtime),
           '--seconds', str(a.seconds)]
    for d in a.dll_dir:
        cmd += ['--dll-dir', str(d)]
    if a.trtexec:
        cmd += ['--trtexec', str(a.trtexec)]
    p = subprocess.run(cmd, capture_output=True, text=True)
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
    p.add_argument('--candidate', type=Path, help='build dir (or unpacked release) holding aji_trt.dll or libaji_trt.so')
    p.add_argument('--reference', type=Path, help='build to compare against, normally the last release')
    p.add_argument('--models', type=Path, nargs='+', help='folders searched (recursively) for the model files')
    p.add_argument('--cuda-runtime', type=Path, required=True, help='cudart64_13.dll (or libcudart.so.13)')
    p.add_argument('--dll-dir', type=Path, action='append', default=[], help='extra DLL folder (TensorRT)')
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
        print(json.dumps(worker(a)))
        return
    if not a.candidate or not a.models:
        p.error('--candidate and --models are required')
    if a.reference and a.baseline:
        p.error('use --reference or --baseline, not both')
    if a.tolerance is None:
        a.tolerance = 5.0 if a.baseline else 3.0
    a.cuda_runtime = a.cuda_runtime.resolve(strict=True)
    a.dll_dir = [d.resolve(strict=True) for d in a.dll_dir]
    builds = {'candidate': a.candidate.resolve(strict=True)}
    if a.reference:
        builds = {'reference': a.reference.resolve(strict=True), **builds}
    for b in builds.values():
        if not backend(b).is_file():
            p.error(f'{b} has no aji_trt')
    sizes = [tuple(int(v) for v in s.lower().split('x')) for s in a.sizes.split(',')]
    wanted = a.cases.split(',') if a.cases else [c[0] for c in CASES]
    unknown = set(wanted) - {c[0] for c in CASES}
    if unknown:
        p.error(f'unknown cases: {", ".join(sorted(unknown))}')
    cases = [c for c in CASES if c[0] in wanted]
    models = find_models([m.resolve(strict=True) for m in a.models])
    baseline = json.loads(a.baseline.read_text(encoding='utf-8')) if a.baseline else None
    info = gpu_info()
    print(f'# {info.get("name", "GPU")}, driver {info.get("driver", "?")}, power limit '
          f'{info.get("power_limit", "?")} (default {info.get("default_power_limit", "?")}), '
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
                        runs[k].append(run_worker(a, builds[k], case, size, model))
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
        a.write_baseline.write_text(json.dumps({
            'label': a.label or '', 'date': datetime.date.today().isoformat(), 'gpu': info,
            'method': {'runs': a.runs, 'seconds': a.seconds, 'path': 'video (aji_trt), NV12 in',
                       'ms': 'median wall time per output frame, batches of frames in flight'},
            'cases': cases_out}, indent=2) + '\n', encoding='utf-8')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
