"""Export the physics-informed networks (mne_unet, unrolled and their _ra variants) to ONNX for the viewer.

    python -m cardiomag.inverse.onnx_export --bench runs/inverse/bench --out viewer/inv/nets

The exported graph takes the per-heart operators as inputs, so it works for any sensor array:
    b    (N, S)    field frames, each normalised by its rms (b / (||b|| / sqrt(S)))
    A    (S, 3K)   gain on the full source grid, pT per nA m, zero columns outside the heart
    Kw   (3K, S)   wMNE kernel (nets.HeartOps), zero rows outside the heart
    mask (K,)      heart voxels on the full grid (float 0/1)
and returns x (N, 3K) in the same normalised units (multiply by the frame rms). Checked against the
PyTorch model on a test heart before writing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import nets as N
from .grid import SourceGrid


def _g(x, shape):
    return x.reshape(-1, *shape, 3).permute(0, 4, 1, 2, 3)


def _f(v):
    return v.permute(0, 2, 3, 4, 1).reshape(v.shape[0], -1)


class Portable(nn.Module):
    """Same maths as nets.MNEUNet / nets.Unrolled with un-batched operators (dynamic N and S)."""

    def __init__(self, model, shape):
        super().__init__()
        self.m, self.shape = model, tuple(shape)

    def forward(self, b, A, Kw, mask):
        sh, m = self.shape, mask.reshape(1, 1, *self.shape)
        x = b @ Kw.transpose(0, 1)
        if isinstance(self.m, N.MNEUNet):
            bp = b @ A
            bp = bp / (bp.norm(dim=1, keepdim=True) + 1e-6) * (x.norm(dim=1, keepdim=True) + 1e-6)
            mm = m.expand(x.shape[0], 1, *sh)
            y = _g(x, sh) + self.m.unet(torch.cat([_g(x, sh), _g(bp, sh), mm], 1))
            return _f(y * m)
        L = (A ** 2).sum()
        for k in range(self.m.steps):
            r = x @ A.transpose(0, 1) - b
            g = (r @ A) / L * torch.exp(self.m.eta[k]) * 50.0
            mm = m.expand(x.shape[0], 1, *sh)
            y = _g(x, sh) + self.m.nets[k](torch.cat([_g(x, sh), _g(g, sh), mm], 1))
            x = _f(y * m)
        return x


def export(ckpt, out, grid, check=None):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = N.MODELS[c["name"]](c["S"], c["K3"]); model.load_state_dict(c["state"]); model.eval()
    port = Portable(model, grid.shape).eval()
    K = grid.n
    S = 64
    ex = (torch.randn(4, S), torch.randn(S, 3 * K), torch.randn(3 * K, S), torch.ones(K))
    torch.onnx.export(port, ex, str(out), input_names=["b", "A", "Kw", "mask"], output_names=["x"],
                      dynamic_axes={"b": {0: "N", 1: "S"}, "A": {0: "S"}, "Kw": {1: "S"}, "x": {0: "N"}},
                      opset_version=17, dynamo=False)
    if check is not None:                       # compare with the PyTorch model on real operators
        import onnxruntime as ort
        d, b = check
        ops = N.HeartOps(d, grid)
        with torch.no_grad():
            ref = model(torch.tensor(b), torch.tensor(ops.A)[None].expand(len(b), -1, -1),
                        torch.tensor(ops.Kw)[None].expand(len(b), -1, -1),
                        torch.tensor(ops.mask, dtype=torch.float32)[None].expand(len(b), -1), grid.shape).numpy()
        sess = ort.InferenceSession(str(out))
        got = sess.run(None, dict(b=b, A=ops.A, Kw=ops.Kw, mask=ops.mask.astype(np.float32)))[0]
        err = float(np.abs(got - ref).max() / np.abs(ref).max())
        return err
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/inverse/whole_grid64")
    ap.add_argument("--bench", default="runs/inverse/bench")
    ap.add_argument("--out", default="viewer/inv/nets")
    ap.add_argument("--models", default="mne_unet,unrolled,mne_unet_ra,unrolled_ra")
    a = ap.parse_args(argv)
    grid = SourceGrid.from_dict(json.load(open(Path(a.data) / "dataset.json"))["grid"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(Path(a.data) / "17.npz"))
    B = d["B"][0][40:56].astype(np.float32)
    b = (B / (np.linalg.norm(B, axis=1, keepdims=True) / np.sqrt(B.shape[1]) + 1e-6)).astype(np.float32)
    done = {}
    for m in a.models.split(","):
        ck = Path(a.bench) / "models" / m / "model.pt"
        if not ck.exists():
            print(f"  {m}: no checkpoint, skipped"); continue
        err = export(ck, out / f"{m}.onnx", grid, check=(d, b))
        meta = torch.load(ck, map_location="cpu", weights_only=False)
        done[m] = dict(file=f"{m}.onnx", array_range=meta.get("array_range"), check_rel_err=err)
        print(f"  {m}: {(out / f'{m}.onnx').stat().st_size / 1e6:.2f} MB, max rel. diff vs PyTorch {err:.1e}")
    json.dump(done, open(out / "nets.json", "w"), indent=1)


if __name__ == "__main__":
    main()
