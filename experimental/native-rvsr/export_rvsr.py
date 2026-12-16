"""traiNNer-redux RVSR (rvsr_arch.RVSR) weights export for libaji's native recurrent path (native/rvsr_lr.cpp).

  python export_rvsr.py REPO CFG.yml CKPT.safetensors OUT.onnx
      [--ref FRAMES.f16 W H N OUT.f32 [--resets 0,40] [--skips 5,6]]

The file is a stub graph that tells aji the model is temporal (an fp16 input of 3 (2 max(k, 1) + 1) channels for
look-ahead k) with the weights as named fp32 initializers:
  * the backbone: FlashRelay tiny as its prepared-for-export state dict (unprefixed, as export_tiny.py); other
    backbones (fdat_tiny) as their own SISR graph x_t -> y_t, which aji's native families split at the RVSR points;
  * the recurrent parts under "rvsr." (their state dict names), and rvsr._config: [version 1, lookahead, hidden,
    lookahead_channels, alignment (0 flow, 1 dcn), dcn_groups, dcn_max_residue, scale, memory (1 lr, 0 trunk),
    gate_kernel_size, flow_base_ch, fb_cue].
--ref writes forward_sequence's fp32 output for N frames fp16 [3][H][W] (W x H the picture; RVSR pads it), with
the given scene resets (frame 0 always starts one) and held frames (the skip mask), as fp32 [N][3][2H][2W].
"""

from __future__ import annotations

import argparse
import copy
import io
import sys

import numpy as np
import onnx
import torch
import yaml
from onnx import TensorProto, helper, numpy_helper


def build(repo: str, cfg: str, ckpt: str) -> torch.nn.Module:
    sys.path.insert(0, repo)
    from safetensors.torch import load_file
    from traiNNer.archs import build_network

    with open(cfg, encoding="utf-8") as f:
        opt = yaml.safe_load(f)["network_g"]
    if opt.get("type") != "rvsr":
        raise SystemExit(f"{cfg}: network_g type {opt.get('type')!r}, not rvsr")
    m = build_network(dict(opt))
    sd = load_file(ckpt)
    for pre in ("params_ema.", "params.", "module."):
        if all(k.startswith(pre) for k in sd):
            sd = {k[len(pre) :]: v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.eval()


def fp32(name: str, v: torch.Tensor) -> onnx.TensorProto:
    return numpy_helper.from_array(v.detach().float().cpu().numpy().astype(np.float32), name=name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("cfg")
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--ref", nargs=5, metavar=("FRAMES", "W", "H", "N", "OUT"))
    p.add_argument("--resets", default="")
    p.add_argument("--skips", default="")
    a = p.parse_args()
    m = build(a.repo, a.cfg, a.ckpt)
    if m.fb_cue:
        raise SystemExit("fb_cue is not supported natively")
    if m.memory != "lr":
        raise SystemExit("only memory 'lr' is supported natively")
    k = m.lookahead
    bb_name = type(m.backbone).__name__
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    extra_in, extra_out = [], []
    if hasattr(m.backbone, "rvsr_ctx"):  # FlashRelay tiny: its named weights
        bb = copy.deepcopy(m.backbone).eval().prepare_for_export()
        names = set()
        for n, v in bb.state_dict().items():
            if v.dtype in (torch.int64, torch.bool):
                continue
            inits.append(fp32(n, v))
            names.add(n)
        for n in ("perm_idx", "perm_sgn", "mean"):
            if n not in names and hasattr(bb, n):
                inits.append(fp32(n, getattr(bb, n)))
    else:  # its SISR graph, x_t -> y_t
        bb = copy.deepcopy(m.backbone).eval().float()
        buf = io.BytesIO()
        torch.onnx.export(
            bb,
            torch.rand(1, 3, 64, 64),
            buf,
            input_names=["x_t"],
            output_names=["y_t"],
            dynamic_axes={"x_t": {2: "h", 3: "w"}, "y_t": {2: "oh", 3: "ow"}},
            opset_version=17,
            dynamo=False,
        )
        g = onnx.load_from_string(buf.getvalue()).graph
        nodes.extend(g.node)
        inits.extend(g.initializer)
        extra_in.extend(g.input)
        extra_out.extend(g.output)
    for n, v in m.state_dict().items():
        if n.startswith("backbone.") or v.dtype in (torch.int64, torch.bool):
            continue
        inits.append(fp32("rvsr." + n, v))
    cfgv = [
        1,
        k,
        m.hidden_channels,
        m.lookahead_channels,
        1 if m.alignment == "dcn" else 0,
        m.dcn_groups,
        m.dcn_max_residue,
        m.upscale,
        1 if m.memory == "lr" else 0,
        m.gate_kernel_size,
        m.flow_net.enc1[0].out_channels,
        1 if m.fb_cue else 0,
    ]
    inits.append(numpy_helper.from_array(np.array(cfgv, np.float32), name="rvsr._config"))
    ch = 3 * (2 * max(k, 1) + 1)
    nodes.append(helper.make_node("Identity", ["input"], ["output"], name="rvsr_stub"))
    gr = helper.make_graph(
        nodes,
        "rvsr",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, ch, "h", "w"]), *extra_in],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, ch, "h", "w"]), *extra_out],
        initializer=inits,
    )
    model = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
    e = model.metadata_props.add()
    e.key, e.value = "aji.arch", "rvsr"
    e = model.metadata_props.add()
    e.key, e.value = "aji.rvsr", f"backbone {bb_name}, alignment {m.alignment}, lookahead {k}"
    onnx.save(model, a.out)
    print(f"{a.out}: {len(inits)} tensors, backbone {bb_name}, alignment {m.alignment}, lookahead {k}")

    if a.ref:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fr, w, h, n, out = a.ref[0], int(a.ref[1]), int(a.ref[2]), int(a.ref[3]), a.ref[4]
        x = torch.from_numpy(np.fromfile(fr, np.float16, count=n * 3 * h * w).astype(np.float32).reshape(1, n, 3, h, w))
        rm = torch.zeros(1, n, dtype=torch.bool)
        rm[0, 0] = True
        for t in filter(None, a.resets.split(",")):
            rm[0, int(t)] = True
        sk = torch.zeros(1, n, dtype=torch.bool)
        for t in filter(None, a.skips.split(",")):
            sk[0, int(t)] = True
        m = m.cuda().float()
        ys, st, chunk = [], None, 16
        with torch.inference_mode():  # in chunks (as val.py), the state carried, each reading k frames ahead
            for a0 in range(0, n, chunk):
                n_out = min(chunk, n - a0)
                a1 = min(n, a0 + n_out + k)
                y, st = m.forward_sequence(
                    x[:, a0:a1].cuda(),
                    state=st,
                    reset_mask=rm[:, a0:a1].cuda(),
                    skip_mask=sk[:, a0:a1].cuda(),
                    n_out=n_out,
                )
                ys.append(y.float().cpu())
        y = torch.cat(ys, dim=1)[0]
        print(f"reference {n} frames {w}x{h}: finite {bool(torch.isfinite(y).all())}")
        y.numpy().astype(np.float32).tofile(out)


if __name__ == "__main__":
    main()
