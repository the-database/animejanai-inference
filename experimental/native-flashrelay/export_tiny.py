"""FlashRelay tiny weights export for libaji's native path (as experimental/native-flashrelay/export.py).

  python export_tiny.py REPO CFG OUT.onnx [--seed N] [--strong] [--ckpt PATH] [--ref IN.f16 W H OUT.f32]
"""

from __future__ import annotations

import argparse
import copy
import math
import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

CF = {
    "C": dict(dim=64, depths=(4, 4, 4), synth_depth=3, exit_depth=2, far_heads=1),
    "E": dict(dim=64, depths=(4, 4, 4), synth_depth=3, exit_depth=2, far_heads=1, atd=False),
    "G": dict(dim=64, depths=(3, 3, 3), synth_depth=2, exit_depth=1, far_heads=1, atd=False),
}


def randomise(model: torch.nn.Module, seed: int, strong: bool) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if strong:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("cfg")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--strong", action="store_true")
    p.add_argument("--ckpt")
    p.add_argument("--ref", nargs=4)
    p.add_argument("--qk-gain", action="store_true", help="seeded model with the Q/K gain (a checkpoint's is detected)")
    p.add_argument("--full", action="store_true", help="full FlashRelay (traiNNer's flashrelay, v2) instead of tiny")
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from traiNNer.archs.flashrelay_arch import flashrelay
    from traiNNer.archs.flashrelay_tiny_arch import flashrelay_tiny

    torch.manual_seed(a.seed)
    sd = None
    if a.ckpt:
        from safetensors.torch import load_file

        sd = load_file(a.ckpt)
    qg = a.qk_gain or (sd is not None and any(k.endswith(".q_gain") for k in sd))
    m = flashrelay(2, arch_version=2, qk_gain=qg) if a.full else flashrelay_tiny(**CF[a.cfg], qk_gain=qg)
    if sd is not None:
        m.load_state_dict(sd)
    else:
        randomise(m, a.seed, a.strong)
        if qg:  # gains well away from 1 (the randomiser leaves them near it)
            gen = torch.Generator().manual_seed(a.seed + 7)
            with torch.no_grad():
                for n, prm in m.named_parameters():
                    if n.endswith("q_gain"):
                        prm.copy_(torch.randn(prm.shape, generator=gen) * 0.8)
    m = copy.deepcopy(m).eval().prepare_for_export()
    inits, names = [], set()
    for k, v in m.state_dict().items():
        if v.dtype in (torch.int64, torch.bool):
            continue
        inits.append(numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=k))
        names.add(k)
    for k in ("perm_idx", "perm_sgn", "mean"):
        if k not in names:
            inits.append(numpy_helper.from_array(getattr(m, k).detach().float().cpu().numpy().astype(np.float32), name=k))
    node = helper.make_node("Identity", ["input"], ["output"], name="flashrelay_tiny_stub")
    gr = helper.make_graph(
        [node],
        "flashrelay_tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        initializer=inits,
    )
    model = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
    e = model.metadata_props.add()
    e.key, e.value = "aji.arch", "flashrelay-x2" if a.full else "flashrelay-tiny-x2"
    onnx.save(model, a.out)
    print(f"{a.out}: {len(inits)} tensors")
    if a.ref:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        inp, w, h, out = a.ref[0], int(a.ref[1]), int(a.ref[2]), a.ref[3]
        x = torch.from_numpy(np.fromfile(inp, np.float16).astype(np.float32).reshape(1, 3, h, w))
        m = m.cuda().float()
        with torch.inference_mode():
            y = m(x.cuda()).float().cpu()
        base = torch.nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        print(f"reference {w}x{h}: residual std {(y - base).std() * 255:.2f} levels, finite {bool(torch.isfinite(y).all())}")
        y[0].numpy().astype(np.float32).tofile(out)


if __name__ == "__main__":
    main()
