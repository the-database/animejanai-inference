"""FlashRelayFull (traiNNer-redux; flashrelayfull_arch.py) for libaji's native path (native/flashrelay_full.cpp).

  python export_full.py OUT.onnx [--ckpt PATH] [--size s|m|l] [--scale 4] [--seed N] [--strong]
      Writes the folded weights (prepare_for_export) as named fp32 initializers of a stub ONNX. Without --ckpt the
      weights are seeded and randomised as in export.py (--strong: every branch an O(1) share, for parity tests).
      A checkpoint's width, depth and scale are read from its tensors.
  python export_full.py OUT.onnx ... --ref IN.f16 W H OUT.f16 [--ref ...]
      Also writes the PyTorch fp32 reference output for a raw fp16 NCHW RGB input (export.py --make-input makes one).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import randomise  # noqa: E402
from flashrelayfull_arch import FlashRelayFull  # noqa: E402

SIZES = {"s": (128, 1), "m": (192, 1), "l": (192, 2)}


def build(ckpt: str | None, size: str, scale: int, seed: int, strong: bool) -> FlashRelayFull:
    torch.manual_seed(seed)
    if ckpt:
        if ckpt.endswith(".safetensors"):
            from safetensors.torch import load_file

            sd = load_file(ckpt)
        else:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            for k in ("params_ema", "params", "state_dict"):
                if k in sd:
                    sd = sd[k]
                    break
        depth = ups = 0
        while f"groups.0.{depth}.conv.weight" in sd:
            depth += 1
        while f"upsampler.ups.{ups}.weight" in sd:
            ups += 1
        m = FlashRelayFull(scale=1 << ups, dim=sd["stem.weight"].shape[0], depth=depth)
        m.load_state_dict(sd)
    else:
        dim, depth = SIZES[size]
        m = FlashRelayFull(scale=scale, dim=dim, depth=depth)
        randomise(m, seed, strong)
    m.eval()
    m.prepare_for_export()
    return m


def write_onnx(m: FlashRelayFull, out: str, scale: int) -> None:
    tensors = {k: v for k, v in m.state_dict().items() if v.is_floating_point()}
    tensors["mean"] = m.mean
    inits = [numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=k) for k, v in tensors.items()]
    gr = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"], name="flashrelayfull_stub")],
        "flashrelayfull",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        initializer=inits,
    )
    model = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
    entry = model.metadata_props.add()
    entry.key, entry.value = "aji.arch", f"flashrelayfull-x{scale}"
    onnx.save(model, out)
    print(f"{out}: {len(inits)} tensors, {sum(v.numel() for v in tensors.values()) / 1e6:.3f}M values")


def reference(m: FlashRelayFull, inp: str, w: int, h: int, out: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.from_numpy(np.fromfile(inp, np.float16).astype(np.float32).reshape(1, 3, h, w))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev).float()
    with torch.inference_mode():
        y = m(x.to(dev)).float().cpu()
    base = torch.nn.functional.interpolate(x, size=y.shape[-2:], mode="bicubic", align_corners=False)
    print(f"reference {w}x{h}: out range [{y.min():.3f}, {y.max():.3f}], residual std {(y - base).std() * 255:.2f} levels, finite {bool(torch.isfinite(y).all())}")
    y[0].numpy().astype(np.float16).tofile(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--ckpt")
    p.add_argument("--size", choices=tuple(SIZES), default="m")
    p.add_argument("--scale", type=int, default=4, choices=(2, 4, 8))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--strong", action="store_true", help="random weights with every branch O(1) (parity tests)")
    p.add_argument("--ref", nargs=4, action="append", default=[], metavar=("IN", "W", "H", "OUT"))
    a = p.parse_args()
    m = build(a.ckpt, a.size, a.scale, a.seed, a.strong)
    write_onnx(m, a.out, 1 << len(m.upsampler.ups))
    for i, w, h, o in a.ref:
        reference(m, i, int(w), int(h), o)


if __name__ == "__main__":
    main()
