"""Learned inverse solvers (PyTorch): sensor field b (S,) -> voxel currents x on the full source grid.

Training pairs come from cardiomag.inverse.simulate (heart-level split, noise added on the fly).
Each frame is normalised by the rms of its noisy field, s = ||b||/sqrt(S): the inverse map of a linear
forward model is 1-homogeneous, so the net works on b/s and its output is scaled back by s.

    mlp        direct regression b -> x (no physics; anatomy only through the output mask)
    mlp_pi     same network, physics-informed loss: + w_phys ||A x - b||^2 / ||b||^2
    mne_unet   learned post-processing: x0 = wMNE(b) (linear, per-heart operator), x = x0 + UNet3D([x0, A^T b, mask])
    unrolled   learned proximal gradient (physics in the architecture): x0 = wMNE(b), then K steps
               x <- x + CNN_k([x, eta_k A^T (A x - b), mask]); trained with the data and physics losses

A (S, 3K) is the per-heart point-dipole gain on the full grid (zero columns outside the heart mask), so
the physics-informed models use each test heart's own anatomy and sensor positions. mne_unet and unrolled
never see the sensors directly (only through A and the wMNE kernel), so they accept any array; the
"_ra" variants are trained on random arrays (see `random_array`) to make that work in practice.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

from .grid import SourceGrid, gain
from .solvers import depth_weights


# ------------------------------------------------------------------------------------------ data
class HeartOps:
    """Per-heart operators on the full grid: gain A (S,3K), wMNE kernel Kw (3K,S), mask (K,)."""

    def __init__(self, d, grid: SourceGrid, lam_rel=0.05, sensors=None, normals=None, model="primary"):
        self.mask = d["mask"].astype(bool)
        c = grid.centres()[self.mask]
        sensors = d["sensors"] if sensors is None else sensors
        normals = np.tile([0.0, 0.0, 1.0], (sensors.shape[0], 1)) if normals is None and sensors is not d["sensors"] \
            else (d["normals"] if normals is None else normals)
        Am = gain(c, sensors, normals, model) * 1e3                         # pT per nA m
        self.Am = Am
        S, K = Am.shape[0], grid.n
        cols = np.flatnonzero(np.repeat(self.mask, 3))
        self.A = np.zeros((S, 3 * K), np.float32)
        self.A[:, cols] = Am
        Dw = depth_weights(Am, 0.8) ** 2
        G = (Am * Dw) @ Am.T
        lam = lam_rel * np.trace(G) / S
        Kw = (Dw[:, None] * Am.T) @ np.linalg.inv(G + lam * np.eye(S))
        self.Kw = np.zeros((3 * K, S), np.float32)
        self.Kw[cols] = Kw
        self.cols = cols


# Random arrays for the "_ra" models (and the range the viewer allows): Bz grids, flat chest.
ARRAY_RANGE = dict(n=(4, 12), spacing_mm=(10.0, 40.0), standoff_mm=(5.0, 40.0), shift_mm=50.0,
                   centre_mm=(-20.0, 15.0))
DATA_STANDOFF_MM = 10.0     # the dataset's array (cardiomag.inverse.simulate.ARRAY)


def random_array(rng):
    R = ARRAY_RANGE
    return dict(nx=int(rng.integers(R["n"][0], R["n"][1] + 1)), ny=int(rng.integers(R["n"][0], R["n"][1] + 1)),
                spacing_mm=float(rng.uniform(*R["spacing_mm"])), standoff_mm=float(rng.uniform(*R["standoff_mm"])),
                centre_mm=(R["centre_mm"][0] + float(rng.uniform(-R["shift_mm"], R["shift_mm"])),
                           R["centre_mm"][1] + float(rng.uniform(-R["shift_mm"], R["shift_mm"]))))


def array_sensors(d, spec):
    """Sensor positions (S, 3) in m for a grid spec on heart d (flat chest: its skin plane is the dataset's
    sensor plane minus the dataset standoff)."""
    z_skin = float(d["sensors"][0, 2]) - DATA_STANDOFF_MM * 1e-3
    gx = (np.arange(spec["nx"]) - (spec["nx"] - 1) / 2) * spec["spacing_mm"] + spec["centre_mm"][0]
    gy = (np.arange(spec["ny"]) - (spec["ny"] - 1) / 2) * spec["spacing_mm"] + spec["centre_mm"][1]
    X, Y = np.meshgrid(gx, gy)
    return np.column_stack([X.ravel() * 1e-3, Y.ravel() * 1e-3, np.full(X.size, z_skin + spec["standoff_mm"] * 1e-3)])


def load_split(root, hearts, grid):
    """Lists of per-heart dicts (arrays) + HeartOps."""
    out = []
    for cid in hearts:
        f = Path(root) / f"{cid}.npz"
        if not f.exists():
            continue
        d = dict(np.load(f))
        d["cid"] = cid
        d["ops"] = HeartOps(d, grid)
        out.append(d)
    return out


class FrameSet:
    """All active frames of a set of hearts, as tensors on `device`. Noise is added per batch."""

    def __init__(self, hearts, device, grid, stride=1):
        Bs, Js, hid, peak = [], [], [], []
        for i, d in enumerate(hearts):
            K = grid.n
            for b in range(d["B"].shape[0]):
                B, Jm = d["B"][b], d["J"][b]
                e = (Jm ** 2).sum(1)
                act = e > 1e-4 * e.max()
                act[np.arange(act.size) % stride != 0] = False   # adjacent 4 ms frames are near-duplicates
                J = np.zeros((act.sum(), 3 * K), np.float32)
                J[:, d["ops"].cols] = Jm[act]
                Bs.append(B[act]); Js.append(J); hid += [i] * int(act.sum())
                peak += [np.abs(B).max()] * int(act.sum())
        self.B = torch.tensor(np.concatenate(Bs), device=device)
        self.J = torch.tensor(np.concatenate(Js), device=device)
        self.h = torch.tensor(hid, device=device)
        self.peak = torch.tensor(peak, device=device, dtype=torch.float32)
        self.frames = [torch.nonzero(self.h == i).squeeze(1) for i in range(len(hearts))]
        self.A = torch.tensor(np.stack([d["ops"].A for d in hearts]), device=device)      # (H,S,3K)
        self.Kw = torch.tensor(np.stack([d["ops"].Kw for d in hearts]), device=device)    # (H,3K,S)
        self.M = torch.tensor(np.stack([d["ops"].mask for d in hearts]), device=device, dtype=torch.float32)

    def __len__(self):
        return self.B.shape[0]


# ------------------------------------------------------------------------------------------ models
def _grid(x, shape):          # (N, 3K) -> (N, 3, X, Y, Z)
    return x.view(x.shape[0], *shape, 3).permute(0, 4, 1, 2, 3)


def _flat(v):                 # (N, 3, X, Y, Z) -> (N, 3K)
    return v.permute(0, 2, 3, 4, 1).reshape(v.shape[0], -1)


class MLP(nn.Module):
    def __init__(self, S, K3, hidden=1024, depth=3):
        super().__init__()
        layers, d = [], S
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, K3))
        self.net = nn.Sequential(*layers)

    def forward(self, b, A, Kw, mask, shape):
        x = self.net(b)
        return x * mask.repeat_interleave(3, dim=1)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                               nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())

    def forward(self, x):
        return self.c(x)


class UNet3D(nn.Module):
    """Two-level 3D U-Net for the ~17x14x15 grid (pads to even sizes)."""

    def __init__(self, cin, cout=3, w=32):
        super().__init__()
        self.e1, self.e2, self.mid = Block(cin, w), Block(w, 2 * w), Block(2 * w, 2 * w)
        self.d2, self.d1 = Block(4 * w, w), Block(2 * w, w)
        self.out = nn.Conv3d(w, cout, 1)

    def forward(self, x):
        sz = x.shape[2:]
        pad = []
        for s in reversed(sz):
            pad += [0, (-s) % 4]
        x = F.pad(x, pad)
        a = self.e1(x)
        b = self.e2(F.avg_pool3d(a, 2))
        m = self.mid(F.avg_pool3d(b, 2))
        u = self.d2(torch.cat([F.interpolate(m, size=b.shape[2:], mode="trilinear"), b], 1))
        u = self.d1(torch.cat([F.interpolate(u, size=a.shape[2:], mode="trilinear"), a], 1))
        y = self.out(u)
        return y[:, :, :sz[0], :sz[1], :sz[2]]


class MNEUNet(nn.Module):
    def __init__(self, S, K3, w=32):
        super().__init__()
        self.unet = UNet3D(7, 3, w)

    def forward(self, b, A, Kw, mask, shape):
        x0 = torch.bmm(Kw, b.unsqueeze(2)).squeeze(2)
        bp = torch.bmm(A.transpose(1, 2), b.unsqueeze(2)).squeeze(2)
        bp = bp / (bp.norm(dim=1, keepdim=True) + 1e-6) * (x0.norm(dim=1, keepdim=True) + 1e-6)
        m = mask.view(-1, 1, *shape)
        y = _grid(x0, shape) + self.unet(torch.cat([_grid(x0, shape), _grid(bp, shape), m], 1))
        return _flat(y * m)


class Unrolled(nn.Module):
    def __init__(self, S, K3, steps=3, w=16):
        super().__init__()
        self.steps = steps
        self.eta = nn.Parameter(torch.full((steps,), -2.0))
        self.nets = nn.ModuleList([UNet3D(7, 3, w) for _ in range(steps)])

    def forward(self, b, A, Kw, mask, shape):
        m = mask.view(-1, 1, *shape)
        x = torch.bmm(Kw, b.unsqueeze(2)).squeeze(2)
        # gradient step size normalised by ||A||^2 per heart (power-iteration free bound: Frobenius)
        L = (A ** 2).sum((1, 2)).view(-1, 1)
        for k in range(self.steps):
            r = torch.bmm(A, x.unsqueeze(2)).squeeze(2) - b
            g = torch.bmm(A.transpose(1, 2), r.unsqueeze(2)).squeeze(2) / L
            g = g * torch.exp(self.eta[k]) * 50.0
            y = _grid(x, shape) + self.nets[k](torch.cat([_grid(x, shape), _grid(g, shape), m], 1))
            x = _flat(y * m)
        return x


MODELS = {"mlp": MLP, "mlp_pi": MLP, "mne_unet": MNEUNet, "unrolled": Unrolled,
          "mne_unet_ra": MNEUNet, "unrolled_ra": Unrolled}
PHYS_W = {"mlp": 0.0, "mlp_pi": 1.0, "mne_unet": 0.0, "unrolled": 1.0, "mne_unet_ra": 0.0, "unrolled_ra": 1.0}
P_DATA_ARRAY = 0.25          # _ra training: share of batches on the dataset's own array (exact forward model)


# ------------------------------------------------------------------------------------------ training
def _batch(fs, idx, gen, noise=(0.002, 0.05)):
    """Noisy, normalised batch. Noise std log-uniform in `noise` x the beat's peak |B|."""
    b = fs.B[idx]
    lo, hi = math.log(noise[0]), math.log(noise[1])
    r = torch.exp(torch.rand(len(idx), 1, device=b.device, generator=gen) * (hi - lo) + lo)
    bn = b + torch.randn(b.shape, device=b.device, generator=gen) * r * fs.peak[idx].unsqueeze(1)
    s = bn.norm(dim=1, keepdim=True) / math.sqrt(b.shape[1]) + 1e-6
    return bn / s, fs.J[idx] / s, fs.h[idx]


def _ops_t(d, grid, sensors, device):
    o = HeartOps(d, grid, sensors=sensors)
    return (torch.tensor(o.A, device=device).unsqueeze(0), torch.tensor(o.Kw, device=device).unsqueeze(0))


def _batch_array(fs, hearts, grid, gen, rng, bs, device, spec=None, h=None, idx=None, noise=(0.002, 0.05)):
    """Batch from one heart on a (random) array; field from the grid forward model, B = A x."""
    if h is None:
        h = int(rng.integers(len(hearts)))
        fr = fs.frames[h]
        idx = fr[torch.randint(len(fr), (bs,), device=device, generator=gen)]
    spec = spec or random_array(rng)
    A, Kw = _ops_t(hearts[h], grid, array_sensors(hearts[h], spec), device)
    J = fs.J[idx]
    b = J @ A[0].T
    lo, hi = math.log(noise[0]), math.log(noise[1])
    r = torch.exp(torch.rand(len(idx), 1, device=device, generator=gen) * (hi - lo) + lo)
    bn = b + torch.randn(b.shape, device=device, generator=gen) * r * b.abs().max()
    s = bn.norm(dim=1, keepdim=True) / math.sqrt(b.shape[1]) + 1e-6
    n = len(idx)
    return bn / s, J / s, A.expand(n, -1, -1), Kw.expand(n, -1, -1), fs.M[h].unsqueeze(0).expand(n, -1)


def train_model(name, train_hearts, val_hearts, grid, out_dir, device="cpu", epochs=20, bs=64, lr=1e-3,
                seed=0, log=print):
    torch.manual_seed(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = FrameSet(train_hearts, device, grid, stride=2), FrameSet(val_hearts, device, grid, stride=4)
    S, K3 = tr.B.shape[1], tr.J.shape[1]
    # target scale: typical ||J|| / ||b|| so the net predicts O(1) values
    xs = float((tr.J.norm(dim=1) / (tr.B.norm(dim=1) / math.sqrt(S))).median())
    model = MODELS[name](S, K3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator(device=device).manual_seed(seed)
    wph = PHYS_W[name]
    ra = name.endswith("_ra")
    rng = np.random.default_rng(seed)
    hist, best, t0 = [], float("inf"), time.time()
    # fixed validation arrays for _ra models (plus the dataset array)
    vspecs = [random_array(np.random.default_rng(1000 + i)) for i in range(4)] if ra else []

    def step(bn, J, A, Kw, M):
        x = model(bn, A, Kw, M, grid.shape)
        if name in ("mlp", "mlp_pi"):
            x = x * xs
        loss_d = ((x - J) ** 2).sum(1).mean() / (J ** 2).sum(1).mean()
        loss = loss_d
        if wph:
            r = torch.bmm(A, x.unsqueeze(2)).squeeze(2) - bn
            loss = loss + wph * (r ** 2).sum(1).mean() / (bn ** 2).sum(1).mean()
        return loss, loss_d

    def run(fs, idx, train):
        bn, J, h = _batch(fs, idx, gen)
        A, Kw, M = fs.A[h], fs.Kw[h], fs.M[h]
        x = model(bn, A, Kw, M, grid.shape)
        if name in ("mlp", "mlp_pi"):         # the MLP predicts x/xs; physics-input models are in units already
            x = x * xs
        loss_d = ((x - J) ** 2).sum(1).mean() / (J ** 2).sum(1).mean()
        loss = loss_d
        if wph:
            r = torch.bmm(A, x.unsqueeze(2)).squeeze(2) - bn
            loss = loss + wph * (r ** 2).sum(1).mean() / (bn ** 2).sum(1).mean()
        return loss, loss_d

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device, generator=gen)
        tl = 0.0
        for i in range(0, len(tr), bs):
            if ra and rng.random() > P_DATA_ARRAY:
                loss, _ = step(*_batch_array(tr, train_hearts, grid, gen, rng, bs, device))
            else:
                loss, _ = run(tr, perm[i:i + bs], True)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * len(perm[i:i + bs])
        model.eval()
        with torch.no_grad():
            vl = []
            for i in range(0, len(va), 256):
                vl.append(run(va, torch.arange(i, min(i + 256, len(va)), device=device), False)[1].item())
            vl = float(np.mean(vl))
            if ra:          # mean over the dataset array and the fixed random validation arrays
                vg = torch.Generator(device=device).manual_seed(7)
                vr = []
                for sp_ in vspecs:
                    for hh in range(len(val_hearts)):
                        fr = va.frames[hh]
                        for j in range(0, len(fr), 256):
                            vr.append(step(*_batch_array(va, val_hearts, grid, vg, rng, 0, device, spec=sp_, h=hh,
                                                         idx=fr[j:j + 256]))[1].item())
                vl = 0.5 * (vl + float(np.mean(vr)))
        hist.append(dict(epoch=ep, train=tl / len(tr), val_rel_mse=vl))
        log(f"  [{name}] epoch {ep + 1}/{epochs} train {tl / len(tr):.4f} val rel-MSE {vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best:
            best = vl
            torch.save(dict(state=model.state_dict(), name=name, xs=xs, S=S, K3=K3,
                            array_range=ARRAY_RANGE if ra else None), out_dir / "model.pt")
    json.dump(dict(name=name, history=hist, best_val=best, n_train=len(tr), n_val=len(va), seconds=time.time() - t0),
              open(out_dir / "train.json", "w"), indent=2)
    return out_dir / "model.pt"


class NetSolver:
    """Wraps a trained net with the physics-solver interface (per heart, full-beat input)."""

    def __init__(self, ckpt, device="cpu"):
        c = torch.load(ckpt, map_location=device, weights_only=False)
        self.name, self.xs = c["name"], c["xs"]
        self.model = MODELS[self.name](c["S"], c["K3"]).to(device)
        self.model.load_state_dict(c["state"]); self.model.eval()
        self.device = device

    def setup(self, ops: HeartOps, grid: SourceGrid):
        self.ops, self.grid = ops, grid
        dv = self.device
        self.A = torch.tensor(ops.A, device=dv).unsqueeze(0)
        self.Kw = torch.tensor(ops.Kw, device=dv).unsqueeze(0)
        self.M = torch.tensor(ops.mask, device=dv, dtype=torch.float32).unsqueeze(0)
        return self

    @torch.no_grad()
    def solve(self, B, sigma=None):
        b = torch.tensor(B, device=self.device, dtype=torch.float32)
        s = b.norm(dim=1, keepdim=True) / math.sqrt(b.shape[1]) + 1e-6
        out = []
        for i in range(0, b.shape[0], 64):
            bb = b[i:i + 64] / s[i:i + 64]
            n = bb.shape[0]
            x = self.model(bb, self.A.expand(n, -1, -1), self.Kw.expand(n, -1, -1), self.M.expand(n, -1), self.grid.shape)
            if self.name in ("mlp", "mlp_pi"):
                x = x * self.xs
            out.append(x * s[i:i + 64])
        X = torch.cat(out).cpu().numpy()
        return X[:, self.ops.cols]                                           # (T, 3Km), like the physics solvers
