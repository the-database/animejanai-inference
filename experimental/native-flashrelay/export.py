"""FlashRelay (github.com/Rift73/FlashRelay, MIT; flashrelay_arch.py vendored from commit 2b94794, v1 and v2)
for libaji's native path.

  python export.py OUT.onnx [--ckpt PATH] [--seed N] [--arch-version 1|2|12]
      Writes the folded weights (prepare_for_export) as named fp32 initializers of a stub ONNX
      (input -> Identity -> output) that native/flashrelay.cpp recognises by its parameter names.
      Without --ckpt the weights are seeded and every parameter is randomised (the stock init zeroes
      most residual branches, so a parity test on it would only check the bicubic skip); --strong
      gives every branch an O(1) share of the output, for parity tests. A checkpoint's version (v1 or v2) is
      detected; --arch-version (default 1) picks the seeded model's. A v2 export carries upstream's
      _flashrelay_schema marker, by which native/flashrelay.cpp runs v2. 12 is upstream e5c2fa6's schema (the contour
      head; flashrelay_contour_arch.py), also detected from a checkpoint, as is traiNNer-redux's colour path (chroma_path
      "only"; --chroma for a seeded model).
  python export.py OUT.onnx ... --ref IN.f16 W H OUT.f16
      Also writes the PyTorch fp32 reference output (TF32 off) for a raw fp16 NCHW RGB input.
  python export.py --make-input OUT.f16 W H [--seed N]
      A structured test image (gradients, lines, rings, noise) as raw fp16 NCHW RGB.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flashrelay_arch as base  # noqa: E402
import flashrelay_contour_arch as contour  # noqa: E402
from flashrelay_arch import normalize_state_dict  # noqa: E402


def randomise(model: torch.nn.Module, seed: int, strong: bool = False) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if strong:
                # every branch O(1): fan-in scaled noise on all matrices, gains and biases perturbed
                if p.dim() > 1:
                    p.add_(torch.randn(p.shape, generator=g) * (0.5 / math.sqrt(p[0].numel())))
                elif name.endswith("bias"):
                    p.add_(torch.randn(p.shape, generator=g) * 0.05)
                elif name.endswith("weight") or name.endswith("wn_gain"):
                    p.mul_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
                else:
                    p.add_(torch.randn(p.shape, generator=g) * 0.3)
                continue
            if p.dim() == 0 or p.numel() == 1:
                p.add_(torch.randn(p.shape, generator=g) * 0.3)
                continue
            if p.abs().max() == 0:
                # zero-initialised branches: small random weights (fan-in scaled for convs / linears)
                fan_in = p[0].numel() if p.dim() > 1 else 1
                std = 0.3 / math.sqrt(fan_in) if p.dim() > 1 else 0.02
                p.copy_(torch.randn(p.shape, generator=g) * std)
            else:
                p.mul_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
                if p.dim() == 1:
                    p.add_(torch.randn(p.shape, generator=g) * 0.02)
        for name, b in model.named_buffers():
            if name.endswith("dict_val_init"):
                b.add_(torch.randn(b.shape, generator=g) * (0.3 if strong else 0.02))


def build(ckpt: str | None, seed: int, strong: bool = False, arch_version: int = 1, chroma: bool = False) -> torch.nn.Module:
    torch.manual_seed(seed)
    if ckpt:
        if ckpt.endswith(".safetensors"):
            from safetensors.torch import load_file

            sd = load_file(ckpt)
        else:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            for k in ("params_ema", "params", "state_dict"):
                if isinstance(sd, dict) and k in sd:
                    sd = sd[k]
                    break
        sd = normalize_state_dict(sd)
        if "chroma.out.weight" in sd:  # traiNNer-redux's chroma_path "only" ("add" has the same tensors and isn't supported)
            m = contour.FlashRelay(chroma_path="only")
            m.load_state_dict(sd)
        else:
            m = (contour if "finish.context.coeff" in sd else base).FlashRelay.from_state_dict(sd)
    else:
        m = contour.FlashRelay(chroma_path="only" if chroma else "") if arch_version == 12 else base.flashrelay(2, arch_version=arch_version)
        randomise(m, seed, strong)
    m = copy.deepcopy(m).eval()
    m.prepare_for_export()
    return m


def write_onnx(m: torch.nn.Module, out: str) -> None:
    inits = []
    names = set()
    head = isinstance(m, contour.FlashRelay)
    for k, v in list(m.state_dict().items()):
        if v.dtype in (torch.int64, torch.long, torch.bool) or (head and k.startswith("finish.")):
            continue
        inits.append(numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=k))
        names.add(k)
    if head:
        # the contour head's effective kernels (its affine frames, DC attenuation and spectral bounds folded)
        f = m.finish
        cw, cb = f.context.kernel()
        qw, qb = f.kernels()
        for k, v in (
            ("contour.context.weight", cw), ("contour.context.bias", cb), ("contour.mix.weight", f.mix.weight), ("contour.mix.bias", f.mix.bias),
            ("contour.control.weight", qw), ("contour.control.bias", qb), ("contour.basis", f.sample.basis[1:]),
        ):
            inits.append(numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=k))
    if head and m.chroma is not None:
        inits.append(numpy_helper.from_array(np.ones(1, np.float32), name="_chroma_only"))
    for k in ("mean",) if head else ("perm_idx", "perm_sgn", "mean"):
        v = getattr(m, k)
        if k not in names:
            inits.append(numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=k))
    node = helper.make_node("Identity", ["input"], ["output"], name="flashrelay_stub")
    gr = helper.make_graph(
        [node],
        "flashrelay",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        initializer=inits,
    )
    model = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
    entry = model.metadata_props.add()
    entry.key, entry.value = "aji.arch", "flashrelay-x2"
    onnx.save(model, out)
    print(f"{out}: {len(inits)} tensors, {sum(int(np.prod(t.dims)) for t in inits) / 1e6:.3f}M values")


def make_input(path: str, w: int, h: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((3, h, w), np.float32)
    img[0] = 0.5 + 0.4 * np.sin(xx / 23.0) * np.cos(yy / 31.0)
    img[1] = (xx / max(w - 1, 1)) * 0.8 + 0.1
    img[2] = 0.5 + 0.45 * np.sin(np.hypot(xx - w * 0.6, yy - h * 0.4) / 5.0)
    for k in range(12):  # dark lines
        y0 = rng.integers(0, h)
        img[:, max(0, y0 - 1) : y0 + 1, :] *= 0.2
        x0 = rng.integers(0, w)
        img[:, :, max(0, x0 - 1) : x0 + 1] *= 0.3
    img += rng.normal(0, 0.03, img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    img.astype(np.float16).tofile(path)


def reference(m: torch.nn.Module, inp: str, w: int, h: int, out: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.from_numpy(np.fromfile(inp, np.float16).astype(np.float32).reshape(1, 3, h, w))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev).float()
    with torch.inference_mode():
        y = m(x.to(dev)).float().cpu()
        base = torch.nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    r = (y - base)
    print(f"reference {w}x{h}: out range [{y.min():.3f}, {y.max():.3f}], residual std {r.std() * 255:.2f} levels, finite {bool(torch.isfinite(y).all())}")
    y[0].numpy().astype(np.float16).tofile(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?")
    p.add_argument("--ckpt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--strong", action="store_true", help="random weights with every branch O(1) (parity tests)")
    p.add_argument("--arch-version", type=int, default=1, choices=(1, 2, 12), help="the seeded model's version (a checkpoint's is detected)")
    p.add_argument("--chroma", action="store_true", help="with --arch-version 12: a seeded model with the colour path")
    p.add_argument("--qk-scale", type=float, default=1.0, help="scale q / k content (a small value makes the position lanes dominate)")
    p.add_argument("--ref", nargs=4, metavar=("IN", "W", "H", "OUT"))
    p.add_argument("--make-input", nargs=3, metavar=("OUT", "W", "H"))
    a = p.parse_args()
    if a.make_input:
        make_input(a.make_input[0], int(a.make_input[1]), int(a.make_input[2]), a.seed)
        return
    m = build(a.ckpt, a.seed, a.strong, a.arch_version, a.chroma)
    print(f"FlashRelay v{getattr(m, 'arch_version', 12)}")
    if a.qk_scale != 1.0:
        with torch.no_grad():
            for mod in m.modules():
                if hasattr(mod, "qkvg"):
                    mod.qkvg.weight[:192] *= a.qk_scale
                    mod.qkvg.bias[:192] *= a.qk_scale
    if a.out:
        write_onnx(m, a.out)
    if a.ref:
        reference(m, a.ref[0], int(a.ref[1]), int(a.ref[2]), a.ref[3])


if __name__ == "__main__":
    main()
