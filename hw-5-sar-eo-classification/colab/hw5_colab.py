"""Every network run of Homework 5 again, with seeds 0-4, on a Colab GPU.

The cells of the Colab notebook, in order. The data are rebuilt from
track2.zip the way hw5_q0_data.m builds them (same listing, numeric sort,
split and flags; the off-size SAR chips resampled with imresize's bicubic
kernel), the 64-by-64 inputs the way hw5_inputs.m makes them, and the
appearance labels of Q3 the way hw5_q3_labels.m makes them, from a sample
drawn with NumPy's generator instead of MATLAB's. The networks are trained
with hw5_torch.py, whose forward pass, losses and training step match
hw5_train_cnn.m to the printed digits in double precision
(hw5_port_reference.m).

Checks against hw5_data.mat: the zip's SHA-256, the split, the 653 chips
left out of training, the duplicate groups and every EO pixel are
identical, and so are all 64-by-64 inputs of the validation and test
chips. Of the 86,788 resampled SAR chips a few pixels differ by one gray
level, because imresize's compiled resampler adds the kernel terms in an
order that neither a matrix product nor a loop over the taps reproduces
exactly; MATLAB's own double-precision matrix model of imresize misses
the same way, 6 of 12.5 million pixels on 4000 real chips.

Run as a script it trains every configuration of Q1 and Q3 with seeds 0 to
4 and then the embedding test of Table 3.3 (embedding_test). The output of
the runs reported is in hw5_colab_log.txt; hw5_colab_summary.py turns it
into the means, standard deviations and paired t-tests of the report.
"""

import contextlib
import io
import math
import os
import re
import subprocess
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image

from hw5_torch import predict, train, view

URL = "https://codalab.lisn.upsaclay.fr/my/datasets/download/a1116336-5381-45ca-acd5-4d5d8129d2d4"
ZIP = "/content/track2.zip"
dev = torch.device("cuda")


# --- imresize, bicubic, as MATLAB computes it ---------------------------------

def cubic(x):
    a = np.abs(x); a2 = a * a; a3 = a2 * a
    return (1.5 * a3 - 2.5 * a2 + 1) * (a <= 1) + (-0.5 * a3 + 2.5 * a2 - 4 * a + 2) * ((a > 1) & (a <= 2))


def contributions(n, m):
    """contributions() of imresize.m: weights and 0-based indices of the
    kernel taps for n -> m samples, antialiased when shrinking."""
    scale = m / n
    if scale < 1:
        h = lambda x: scale * cubic(scale * x); width = 4 / scale
    else:
        h = cubic; width = 4.0
    x = np.arange(1, m + 1, dtype=float)
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - width / 2)
    P = int(np.ceil(width)) + 2
    ind = left[:, None] + np.arange(P)[None, :]
    w = h(u[:, None] - ind)
    w = w / w.sum(1, keepdims=True)
    aux = np.concatenate([np.arange(1, n + 1), np.arange(n, 0, -1)])
    ind = aux[np.mod(ind - 1, 2 * n).astype(int)] - 1
    keep = np.any(w != 0, axis=0)
    return w[:, keep], ind[:, keep]


def q8(z):
    """To uint8 as MATLAB does: round half away from zero and saturate."""
    return np.clip(np.floor(z + 0.5), 0, 255)


def resize_exact(X, m):
    """imresize(X, [m m], "bicubic") for uint8 X: rows first, each pass
    rounded to uint8, the taps added in order."""
    def along(Y, w, ind, axis):
        Y = np.moveaxis(Y.astype(np.float64), axis, -1)
        out = np.zeros(Y.shape[:-1] + (w.shape[0],))
        for k in range(w.shape[1]):
            out += w[:, k] * Y[..., ind[:, k]]
        return np.moveaxis(q8(out), -1, axis)
    w, ind = contributions(X.shape[-1], m)
    return along(along(X, w, ind, -2), w, ind, -1).astype(np.uint8)


def resize_gpu(X, m):
    """The same on the GPU, for the 64-by-64 network inputs."""
    w, ind = contributions(X.shape[-1], m)
    w = torch.tensor(w, device=dev); ind = torch.tensor(ind, device=dev)
    def along(Y, axis):
        Y = Y.movedim(axis, -1)
        out = torch.zeros(Y.shape[:-1] + (m,), dtype=torch.float64, device=dev)
        for k in range(w.shape[1]):
            out += w[:, k] * Y[..., ind[:, k]]
        return torch.clamp(torch.floor(out + 0.5), 0, 255).movedim(-1, axis)
    return along(along(X.double(), -2), -1).to(torch.uint8)


# --- hw5_q0_data ----------------------------------------------------------------

_files = None


def _read_chunk(lo_hi):
    lo, hi = lo_hi
    sar = np.zeros((hi - lo, 56, 56), np.uint8); eo = np.zeros((hi - lo, 32, 32), np.uint8)
    size = np.zeros(hi - lo, int)
    with zipfile.ZipFile(ZIP) as z:
        for k in range(lo, hi):
            s = np.array(Image.open(io.BytesIO(z.read("track2/SAR/" + _files[k]))))
            size[k - lo] = s.shape[0]
            sar[k - lo] = s if s.shape == (56, 56) else resize_exact(s, 56)
            eo[k - lo] = np.array(Image.open(io.BytesIO(z.read("track2/EO/" + _files[k]))))
    return lo, sar, eo, size


def build_data():
    if not os.path.exists(ZIP):
        subprocess.run(["wget", "-q", "-O", ZIP, URL], check=True)
    pat = re.compile(r"^track2/(SAR|EO)/train/(\d)/(\d+)/Gotcha(\d+)\.png$")
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if pat.match(n)]
    sarRel = sorted(n[len("track2/SAR/"):] for n in names if n.startswith("track2/SAR/"))
    eoRel = sorted(n[len("track2/EO/"):] for n in names if n.startswith("track2/EO/"))
    assert sarRel == eoRel
    parts = [r.split("/") for r in sarRel]
    label = np.array([int(p[1]) for p in parts]); track = np.array([int(p[2]) for p in parts])
    imageId = np.array([int(p[3][6:-4]) for p in parts])
    order = np.lexsort((imageId, track, label))      # class, track ID, image ID, as numbers
    label, track, imageId = label[order], track[order], imageId[order]
    files = [sarRel[i] for i in order]
    N = len(files)
    split = np.full(N, "train", dtype=object)
    for c in range(10):
        idx = np.flatnonzero(label == c)
        split[idx[-50:]] = "test"; split[idx[-100:-50]] = "val"

    global _files
    _files = files                                       # read by the forked workers
    SAR = np.zeros((N, 56, 56), np.uint8); EO = np.zeros((N, 32, 32), np.uint8); sarSize = np.zeros(N, int)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for lo, s, e, sz in ex.map(_read_chunk, [(lo, min(lo + 20000, N)) for lo in range(0, N, 20000)]):
            SAR[lo:lo + len(s)] = s; EO[lo:lo + len(e)] = e; sarSize[lo:lo + len(sz)] = sz

    _, sarGroup = np.unique(SAR.reshape(N, -1), axis=0, return_inverse=True)
    _, eoGroup = np.unique(EO.reshape(N, -1), axis=0, return_inverse=True)
    _, pairGroup = np.unique(np.stack([sarGroup.ravel(), eoGroup.ravel()], 1), axis=0, return_inverse=True)
    sarGroup = sarGroup.ravel(); pairGroup = pairGroup.ravel()
    glab = np.unique(np.stack([sarGroup, label], 1), axis=0)
    crossLabel = np.bincount(glab[:, 0], minlength=sarGroup.max() + 1)[sarGroup] > 1
    sd = np.concatenate([SAR[k:k + 20000].reshape(-1, 3136).astype(np.float64).std(1, ddof=1)
                         for k in range(0, N, 20000)])
    dropTrain = (split == "train") & (crossLabel | (sd < 1))
    return dict(SAR=SAR, EO=EO, label=label, track=track, imageId=imageId, files=files, split=split,
                sarSize=sarSize, pairGroup=pairGroup, dropTrain=dropTrain)


def build_inputs(D):
    """hw5_inputs: (N, 2, 64, 64) uint8 on the GPU, SAR then EO."""
    N = len(D["label"])
    X64 = torch.empty((N, 2, 64, 64), dtype=torch.uint8, device=dev)
    for k in range(0, N, 20000):
        X64[k:k + 20000, 0] = resize_gpu(torch.from_numpy(D["SAR"][k:k + 20000]).to(dev), 64)
        X64[k:k + 20000, 1] = resize_gpu(torch.from_numpy(D["EO"][k:k + 20000]).to(dev), 64)
    return X64


# --- hw5_q3_labels ----------------------------------------------------------------

def joint(sar, eo):
    """hw5_joint: each block standardized over the chip and scaled to unit length."""
    def block(P):
        B = P.reshape(P.shape[0], -1).double()
        B = B - B.mean(1, keepdim=True)
        return B / torch.clamp(B.std(1, unbiased=False, keepdim=True), min=1e-6) / math.sqrt(B.shape[1])
    return torch.cat([block(sar), block(eo)], 1)


def kd_labels(Zc, depth):
    """getKDTreeLabels: breadth-first median splits on the dimension of
    largest variance, <= going left, leaves numbered left to right."""
    leaf = torch.zeros(len(Zc), dtype=torch.long, device=Zc.device)
    queue = [torch.arange(len(Zc), device=Zc.device)]
    for _ in range(depth):
        nq = []
        for rows in queue:
            x = Zc[rows]
            d = int(torch.argmax(x.var(0)))
            left = x[:, d] <= torch.quantile(x[:, d], 0.5)
            nq += [rows[left], rows[~left]]
        queue = nq
    for l, rows in enumerate(queue, start=1):
        leaf[rows] = l
    return leaf


def appearance_targets(D, kd=16, per_class=2000, leaves=(2, 4, 8)):
    label = D["label"]
    trainIdx = np.flatnonzero((D["split"] == "train") & ~D["dropTrain"])
    y = label[trainIdx]
    rs = np.random.RandomState(0)
    sample = np.concatenate([rs.permutation(trainIdx[y == c])[:per_class] for c in range(10)])
    S = torch.from_numpy(D["SAR"]).to(dev); E = torch.from_numpy(D["EO"]).to(dev)
    s1 = torch.zeros(4160, dtype=torch.float64, device=dev)
    s2 = torch.zeros(4160, 4160, dtype=torch.float64, device=dev)
    m = 0
    for v in range(1, 9):
        for k in range(0, len(sample), 5000):
            idx = torch.from_numpy(sample[k:k + 5000]).to(dev)
            F_ = joint(view(S[idx], v), view(E[idx], v))
            s1 += F_.sum(0); s2 += F_.T @ F_; m += len(idx)
    mu = s1 / m
    C = (s2 - m * torch.outer(mu, mu)) / (m - 1); C = (C + C.T) / 2
    lam, V = torch.linalg.eigh(C)
    lam, order = torch.sort(lam, descending=True)
    A = V[:, order[:kd]]
    print(f"PCA: {kd} directions keep {100 * (lam[:kd].sum() / lam.sum()).item():.1f}% of the variance")
    nTr = len(trainIdx)
    Z = torch.zeros((nTr, kd, 8), dtype=torch.float64, device=dev)
    for v in range(1, 9):
        for k in range(0, nTr, 20000):
            idx = torch.from_numpy(trainIdx[k:k + 20000]).to(dev)
            Z[k:k + 20000, :, v - 1] = (joint(view(S[idx], v), view(E[idx], v)) - mu) @ A
    targets = {}
    leafOf = {}
    for L in leaves:
        lo = torch.zeros((nTr, 8), dtype=torch.long, device=dev)
        for c in range(10):
            rows = torch.from_numpy(np.flatnonzero(y == c)).to(dev)
            Zc = Z[rows].permute(2, 0, 1).reshape(-1, kd)      # view-major rows, as in MATLAB
            lo[rows] = kd_labels(Zc, int(math.log2(L))).reshape(8, len(rows)).T
        leafOf[L] = lo.cpu()
        t = torch.tensor(label * L + 1)[:, None].repeat(1, 8)
        t[torch.from_numpy(trainIdx)] = torch.tensor(y)[:, None] * L + leafOf[L]
        targets[f"L{L}"] = t
    g = torch.Generator().manual_seed(1)
    sh = leafOf[4].clone()
    for c in range(10):
        rows = torch.from_numpy(np.flatnonzero(y == c))
        v = sh[rows].flatten()
        sh[rows] = v[torch.randperm(len(v), generator=g)].reshape(len(rows), 8)
    t = torch.tensor(label * 4 + 1)[:, None].repeat(1, 8)
    t[torch.from_numpy(trainIdx)] = torch.tensor(y)[:, None] * 4 + sh
    targets["L4_random"] = t
    moved = (leafOf[4][:, 1:] != leafOf[4][:, :1]).double().mean().item()
    print(f"L = 4: a flip or rotation changes the leaf of {100 * moved:.1f}% of the chips")
    return targets


# --- hw5_run ----------------------------------------------------------------------

def train_indices(D, purge=False):
    label, track, split, pairGroup = D["label"], D["track"], D["split"], D["pairGroup"]
    keep = (split == "train") & ~D["dropTrain"]
    if purge:
        held = split != "train"
        key = label * 1_000_000 + track
        purged = np.isin(key, np.unique(key[held])) | np.isin(pairGroup, np.unique(pairGroup[held]))
        for c in range(10):
            inClass = keep & (label == c)
            if not np.any(inClass & ~purged):
                purged[inClass] = False                  # classes 6 and 8: no training track outside the held-out ones
        keep &= ~purged
    return torch.tensor(np.flatnonzero(keep))


def run_spec(D, X64, name, modality="both", purge=False, init=None, **opts):
    CH = {"both": [0, 1], "sar": [0], "eo": [1]}
    X = X64 if modality == "both" else X64[:, CH[modality]]
    labels = torch.tensor(D["label"]); track = torch.tensor(D["track"])
    testIdx = torch.tensor(np.flatnonzero(D["split"] == "test"))
    valIdx = torch.tensor(np.flatnonzero(D["split"] == "val"))
    tr = train_indices(D, purge)
    if init is not None:
        opts["InitialNet"] = torch.load(f"/content/runs/{init}.pt", weights_only=False)["net"]
    m = train(X, labels, tr, valIdx, track=track, **opts)
    pT, _, _ = predict(m["net"], X[testIdx.to(dev)], m["norm"], m["toClass"])
    pL, _, _ = predict(m["netLast"], X[testIdx.to(dev)], m["norm"], m["toClass"])
    pV, _, _ = predict(m["net"], X[valIdx.to(dev)], m["norm"], m["toClass"])
    pT, pL, pV = pT.cpu(), pL.cpu(), pV.cpu()
    R = dict(name=name, nTrain=len(tr), bestEpoch=m["bestEpoch"], history=m["history"],
             predTest=pT.argmax(1).numpy(), predTestLast=pL.argmax(1).numpy(), predVal=pV.argmax(1).numpy())
    if opts.get("Sampling") == "natural":
        prior = torch.bincount(labels[tr], minlength=10).double() / len(tr)
        R["predTestAdj"] = (pT / prior).argmax(1).numpy()
        R["predValAdj"] = (pV / prior).argmax(1).numpy()
    os.makedirs("/content/runs", exist_ok=True)
    torch.save(dict(net=m["net"], netLast=m["netLast"], R=R), f"/content/runs/{name}.pt")
    return R


def embedding_test(D, X64, seeds):
    """Table 3.3: 1-NN in the L2-normalized fc2 embedding against a gallery
    of up to 2000 training chips per class, with and without the gallery
    chips of the test chip's own track, for the Q1 network, PK sampling
    alone and PK with the class-positive triplet loss."""
    label, track, split = D["label"], D["track"], D["split"]
    labels = torch.tensor(label)
    trIdx = np.flatnonzero((split == "train") & ~D["dropTrain"])
    rs = np.random.RandomState(0)
    gallery = np.concatenate([rs.permutation(trIdx[label[trIdx] == c])[:2000] for c in range(10)])
    testIdx = np.flatnonzero(split == "test")
    valIdx = torch.tensor(np.flatnonzero(split == "val"))
    key = label * 1_000_000 + track
    same = torch.tensor(key[testIdx][:, None] == key[gallery][None, :])
    yTest, yG = labels[testIdx], labels[gallery]
    configs = [("q1_both", {}), ("q3_pk", dict(Sampling="pk")),
               ("q3_pk_triplet", dict(Sampling="pk", TripletWeight=0.5, Margin=0.2, TripletPositive="class"))]
    for s in seeds:
        for stem, o in configs:
            m = train(X64, labels, train_indices(D), valIdx, track=torch.tensor(track), Verbose=False, Seed=s, **o)
            pT, _, eT = predict(m["net"], X64[torch.tensor(testIdx, device=dev)], m["norm"], m["toClass"], embed=True)
            _, _, eG = predict(m["net"], X64[torch.tensor(gallery, device=dev)], m["norm"], m["toClass"], embed=True)
            Dist = torch.cdist(eT.float(), eG.float()).cpu()
            a_soft = float((pT.argmax(1).cpu() == yTest).double().mean())
            a_all = float((yG[Dist.argmin(1)] == yTest).double().mean())
            Dist[same] = float("inf")
            a_other = float((yG[Dist.argmin(1)] == yTest).double().mean())
            print(f"emb_{stem}_s{s}: softmax {100 * a_soft:.2f}%, 1-NN {100 * a_all:.2f}%, "
                  f"1-NN other vehicles {100 * a_other:.2f}%")


def q1_specs(seeds):
    out = []
    for s in seeds:
        for mod in ("both", "sar", "eo"):
            out.append((f"q1_{mod}_s{s}", dict(modality=mod, Seed=s)))
        out.append((f"q1_both_natural_s{s}", dict(Sampling="natural", Seed=s)))
        out.append((f"q1_both_purged_s{s}", dict(purge=True, Seed=s)))
        out.append((f"q1_both_track_s{s}", dict(Sampling="track", Seed=s)))
        out.append((f"q1_sar_from_eo_s{s}", dict(modality="sar", init=f"q1_eo_s{s}", Seed=s)))
    return out


def q3_specs(seeds):
    cfg = [("q3_pk", {}), ("q3_split_L2", dict(targets="L2")), ("q3_split_L4", dict(targets="L4")),
           ("q3_split_L8", dict(targets="L8")), ("q3_split_L4random", dict(targets="L4_random"))]
    for w in (0.5, 1):
        for mg in (0.2, 0.5):
            cfg.append((f"q3_triplet_L4_w{w:g}_m{mg:g}", dict(targets="L4", TripletWeight=w, Margin=mg)))
    cfg.append(("q3_triplet_class", dict(targets="L4", TripletWeight=0.5, Margin=0.2, TripletPositive="class")))
    cfg.append(("q3_pk_triplet", dict(TripletWeight=0.5, Margin=0.2, TripletPositive="class")))
    return [(f"{stem}_s{s}", dict(o, Sampling="pk", Seed=s)) for s in seeds for stem, o in cfg]


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    D = build_data()
    X64 = build_inputs(D)
    T = appearance_targets(D)
    results = {}
    for name, o in q1_specs(range(5)) + q3_specs(range(5)):
        o = dict(o)
        if isinstance(o.get("targets"), str):
            o["targets"] = T[o["targets"]]
        with contextlib.redirect_stdout(io.StringIO()):
            results[name] = run_spec(D, X64, name, Verbose=False, **o)
        y = D["label"][D["split"] == "test"]
        print(f"{name}: test {100 * np.mean(results[name]['predTest'] == y):.1f}%")
    embedding_test(D, X64, range(5))
