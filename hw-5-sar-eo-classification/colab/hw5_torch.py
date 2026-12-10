"""PyTorch port of hw5_train_cnn.m and hw5_predict_cnn.m for a Colab GPU.

The training recipe is the same as the MATLAB code, line for line where it
matters: TinyVGG of getTinyVGG.m with He initialization, softmax
cross-entropy over the training targets, weight decay 1e-4 added to the
weight gradients only, the global gradient norm clipped at 5, Adam with
beta1 = 0.9, beta2 = 0.999 and epsilon 1e-8 added after the bias
correction (as tinyvgg_nn.m, which is also what torch.optim.Adam does), a
per-epoch cosine learning rate from 1e-3 to 1e-4, minibatches of 64, a
random view of the D4 group per chip, per-channel normalization from the
training chips, and the checkpoint with the best validation accuracy, the
lower validation cross-entropy breaking a tie. The samplers are the same,
but draw from PyTorch's random numbers, so a run is not bit-identical to
its MATLAB twin.

Arrays follow the MATLAB layout where it matters: chips are (N, C, H, W)
with H the MATLAB row index, so hw5_view's flip of the columns and rot90
are flip of the last axis and torch.rot90 over (H, W).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVGG(nn.Module):
    """getTinyVGG.m: three 3x3 stride-2 convolutions with 16, 32 and 64
    filters and padding 1, each with a ReLU, then fully connected layers of
    256 and 128 with ReLU and a last one with n_out outputs."""

    def __init__(self, channels, n_out):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 16, 3, 2, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.fc1 = nn.Linear(8 * 8 * 64, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, n_out)
        for layer in [self.conv1, self.conv2, self.conv3, self.fc1, self.fc2, self.fc3]:
            fan_in = layer.weight[0].numel()
            gain = 1.0 if layer is self.fc3 else 2.0
            with torch.no_grad():
                layer.weight.normal_(0, math.sqrt(gain / fan_in))
                layer.bias.zero_()

    def forward(self, x):
        """Returns the logits (fc3) and the fc2 output before its ReLU,
        the embedding of the triplet loss."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(x.flatten(1)))
        e = self.fc2(x)
        return self.fc3(F.relu(e)), e


def view(x, v):
    """hw5_view: v > 4 flips the columns, then rot90 by (v - 1) mod 4."""
    if v > 4:
        x = torch.flip(x, dims=[-1])
    k = (v - 1) % 4
    return torch.rot90(x, k, dims=[-2, -1]) if k else x


def triplet_loss(e, target, cls, margin, positive):
    """getTripletLoss.m: batch-hard triplet loss on L2-normalized columns."""
    e = e / torch.sqrt((e * e).sum(1, keepdim=True) + 1e-12)
    n = e.shape[0]
    D = torch.sqrt(torch.clamp(2 - 2 * (e @ e.T), min=0) + 1e-12)
    same_class = cls[:, None] == cls[None, :]
    pos = (target[:, None] == target[None, :]) if positive == "target" else same_class
    pos = pos & ~torch.eye(n, dtype=torch.bool, device=e.device)
    neg = ~same_class
    d_pos = (D * pos).max(1).values
    d_neg = (D + 4 * (~neg)).min(1).values
    valid = pos.any(1) & neg.any(1)
    hinge = torch.clamp(margin + d_pos - d_neg, min=0)
    loss = (hinge * valid).sum() / max(int(valid.sum()), 1)
    if valid.any():
        h, dp, dn = hinge.detach(), d_pos.detach(), d_neg.detach()
        stats = [float((h[valid] > 0).float().mean()), float(dp[valid].mean()), float(dn[valid].mean())]
    else:
        stats = [0.0, 0.0, 0.0]
    return loss, stats


def draw(pool, n, gen):
    """iDraw: whole passes over pool without replacement, then the rest.
    The rest are k distinct elements drawn uniformly, like MATLAB's
    randperm(n, k), without shuffling a pool of millions."""
    reps = n // len(pool)
    out = [pool[torch.randperm(len(pool), generator=gen)] for _ in range(reps)]
    rest = n - reps * len(pool)
    if rest:
        if rest > 64 or len(pool) < 4096 * rest:
            # a full shuffle: large draws (class-balanced epochs) or small pools
            out.append(pool[torch.randperm(len(pool), generator=gen)[:rest]])
        else:
            # a few chips from a pool of millions (PK minibatches): draw until
            # all are distinct, which almost always takes one try
            while True:
                k = torch.randint(len(pool), (rest,), generator=gen)
                if len(torch.unique(k)) == rest:
                    break
            out.append(pool[k])
    return torch.cat(out) if out else pool[:0]


def batches(opts, S, gen):
    """iBatches: the minibatches of one epoch as (chip indices, views)."""
    B = opts["BatchSize"]
    n_per = opts["DrawsPerClass"]
    n_draw = 10 * n_per
    if opts["Sampling"] == "natural":
        order = S["trainIdx"][torch.randint(S["nTr"], (n_draw,), generator=gen)]
    elif opts["Sampling"] == "balanced":
        order = torch.cat([draw(S["trainIdx"][S["labels"] == c], n_per, gen) for c in range(10)])
        order = order[torch.randperm(len(order), generator=gen)]
    elif opts["Sampling"] == "track":
        parts = []
        for c in range(10):
            in_class = torch.nonzero(S["labels"] == c).flatten()
            _, g = torch.unique(S["track"][in_class], return_inverse=True)
            by_track = torch.argsort(g, stable=True)
            counts = torch.bincount(g)
            starts = torch.cumsum(counts, 0) - counts
            t = torch.randint(len(counts), (n_per,), generator=gen)
            pick = in_class[by_track[starts[t] + (torch.rand(n_per, generator=gen) * counts[t]).long()]]
            parts.append(S["trainIdx"][pick])
        order = torch.cat(parts)
        order = order[torch.randperm(len(order), generator=gen)]
    elif opts["Sampling"] == "pk":
        P, K = opts["PK"]
        out = []
        for _ in range(round(n_draw / B)):
            members = []
            for c in torch.randperm(10, generator=gen)[:P].tolist():
                ts = torch.nonzero(S["classOf"] == c).flatten()
                ts = ts[torch.randperm(len(ts), generator=gen)[:min(2, len(ts))]]
                for tg in ts.tolist():
                    pool = S["ord"][S["first"][tg]:S["last"][tg] + 1]
                    members.append(draw(pool, K * (3 - len(ts)), gen))
            m = torch.cat(members)
            out.append((S["trainIdx"][m % S["nTr"]], m // S["nTr"] + 1))
        return out
    else:
        raise ValueError(opts["Sampling"])
    if opts["Augment"]:
        views = torch.randint(1, 9, (len(order),), generator=gen)
    else:
        views = torch.ones(len(order), dtype=torch.long)
    return [(order[b:b + B], views[b:b + B]) for b in range(0, len(order), B)]


def make_batch(X, ids, views, norm):
    x = X[ids].float() / 255
    for v in range(2, 9):
        k = views == v
        if k.any():
            x[k] = view(x[k], v)
    return (x - norm[0]) / norm[1]


@torch.no_grad()
def predict(net, X, norm, to_class, embed=False):
    """hw5_predict_cnn: class probabilities, target probabilities and the
    L2-normalized fc2 embedding."""
    net.eval()
    ps, es = [], []
    for s in range(0, len(X), 512):
        z, e = net((X[s:s + 512].float() / 255 - norm[0]) / norm[1])
        ps.append(torch.softmax(z.double(), 1))
        if embed:
            es.append(e / torch.sqrt((e * e).sum(1, keepdim=True) + 1e-12))
    net.train()
    p_target = torch.cat(ps)
    p = p_target @ to_class.double()
    return p, p_target, (torch.cat(es) if embed else None)


def measure(net, X, y, norm, to_class):
    p, _, _ = predict(net, X, norm, to_class)
    py = p[torch.arange(len(y)), y]
    return float(-torch.log(torch.clamp(py, min=1e-30)).mean()), float((p.argmax(1) == y).double().mean())


def train(X, labels, train_idx, val_idx, targets=None, track=None, **kw):
    """hw5_train_cnn. X is the (N, C, 64, 64) uint8 tensor of every chip on
    the GPU, labels the N classes 0 to 9, targets an (N, 8) tensor of
    training targets 1 to T per view or None for the classes."""
    opts = dict(Epochs=30, Sampling="balanced", DrawsPerClass=2000, TripletWeight=0.0, TripletPositive="target",
                Margin=0.2, PK=(8, 4), BatchSize=64, LearnRate=1e-3, MinLearnRate=1e-4, WeightDecay=1e-4,
                ClipNorm=5.0, Augment=True, InitialNet=None, Seed=0, Verbose=True)
    opts.update(kw)
    dev = X.device
    labels = labels.to(dev)
    torch.manual_seed(opts["Seed"])
    gen = torch.Generator().manual_seed(opts["Seed"])
    if targets is None:
        targets = (labels + 1)[:, None].repeat(1, 8)
    targets = targets.to(dev).long()
    train_idx = train_idx.to(dev)
    tv = targets[train_idx]
    n_target = int(tv.max())
    cv = (labels[train_idx] + 1)[:, None].repeat(1, 8)
    class_of = torch.zeros(n_target, dtype=torch.long, device=dev)
    class_of[tv.flatten() - 1] = cv.flatten()
    # every target must occur and belong to one class
    pairs = torch.unique(torch.stack([tv.flatten(), cv.flatten()], 1), dim=0)
    assert len(pairs) == n_target and torch.equal(pairs[:, 0], torch.arange(1, n_target + 1, device=dev))
    to_class = torch.zeros(n_target, 10, device=dev)
    to_class[torch.arange(n_target), class_of - 1] = 1

    # Normalization over the training chips, in double precision.
    s1 = torch.zeros(X.shape[1], dtype=torch.float64, device=dev)
    s2 = torch.zeros_like(s1)
    for s in range(0, len(train_idx), 20000):
        x = X[train_idx[s:s + 20000]].double() / 255
        s1 += x.sum((0, 2, 3))
        s2 += (x * x).sum((0, 2, 3))
    count = len(train_idx) * X.shape[2] * X.shape[3]
    mean = s1 / count
    std = torch.sqrt(torch.clamp(s2 / count - mean ** 2, min=1e-6))
    norm = (mean.float()[None, :, None, None], std.float()[None, :, None, None])

    net = TinyVGG(X.shape[1], n_target).to(dev) if opts["InitialNet"] is None else opts["InitialNet"]
    weights = [p for n, p in net.named_parameters() if n.endswith("weight")]
    adam = torch.optim.Adam(net.parameters(), lr=opts["LearnRate"], betas=(0.9, 0.999), eps=1e-8)

    # Members of every target as (chip, view) pairs for the PK sampler,
    # numbered as in MATLAB: m = chip + nTr*(view - 1), 0-based here.
    nTr = len(train_idx)
    flat = tv.T.flatten()                      # view-major, as tv(:) in MATLAB
    st, ordr = torch.sort(flat, stable=True)
    first = torch.searchsorted(st, torch.arange(1, n_target + 1, device=dev))
    last = torch.searchsorted(st, torch.arange(1, n_target + 1, device=dev), right=True) - 1
    S = dict(trainIdx=train_idx.cpu(), nTr=nTr, labels=labels[train_idx].cpu(), ord=ordr.cpu(),
             first=first.cpu(), last=last.cpu(), classOf=(class_of - 1).cpu(),
             track=(track[train_idx.cpu()] if track is not None else None))

    X_val = X[val_idx.to(dev)]
    y_val = labels[val_idx.to(dev)]
    v0 = measure(net, X_val, y_val, norm, to_class)
    if opts["Verbose"]:
        print(f"initial validation CE {v0[0]:.4f}, accuracy {100 * v0[1]:.2f}%")
    history, iter_loss = [], []
    best = dict(acc=-1.0, ce=float("inf"), epoch=0, state=None)
    timer = time.time()
    E = opts["Epochs"]
    for epoch in range(1, E + 1):
        progress = min((epoch - 1) / max(1, E - 1), 1)
        lr = opts["MinLearnRate"] + 0.5 * (opts["LearnRate"] - opts["MinLearnRate"]) * (1 + math.cos(math.pi * progress))
        for g in adam.param_groups:
            g["lr"] = lr
        bl = batches(opts, S, gen)
        sums = np.zeros(8)
        seen = 0
        for b, (ids, views) in enumerate(bl, start=1):
            ids = ids.to(dev)
            views = views.to(dev)
            x = make_batch(X, ids, views, norm)
            tgt = targets[ids, views - 1]
            cls = labels[ids] + 1
            ramp = min(1.0, (epoch - 1 + b / len(bl)) / 2)
            z, e = net(x)
            ce = F.cross_entropy(z, tgt - 1)
            trip, tstats = triplet_loss(e, tgt, cls, opts["Margin"], opts["TripletPositive"])
            loss = ce + ramp * opts["TripletWeight"] * trip if opts["TripletWeight"] > 0 else ce
            adam.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for w in weights:
                    w.grad.add_(w, alpha=opts["WeightDecay"])
                g_norm = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in net.parameters())))
                factor = min(1.0, opts["ClipNorm"] / max(g_norm, 1e-20))
                for p in net.parameters():
                    p.grad.mul_(factor)
            adam.step()
            n = len(ids)
            acc = float((z.argmax(1) == tgt - 1).float().mean())
            sums += n * np.array([float(loss), float(ce), acc, float(trip), *tstats, g_norm])
            seen += n
            iter_loss.append(float(loss))
        v = measure(net, X_val, y_val, norm, to_class)
        history.append([epoch, *(sums / seen), v[0], v[1], lr, time.time() - timer])
        improved = v[1] > best["acc"] or (v[1] == best["acc"] and v[0] < best["ce"])
        if improved:
            best = dict(acc=v[1], ce=v[0], epoch=epoch, state={k: t.clone() for k, t in net.state_dict().items()})
        if opts["Verbose"]:
            print(f"epoch {epoch:2d} | loss {sums[0] / seen:.4f} | CE {sums[1] / seen:.4f} / {v[0]:.4f} | "
                  f"accuracy {100 * sums[2] / seen:.2f}% / {100 * v[1]:.2f}% | lr {lr:.3g} | {time.time() - timer:.0f} s"
                  + (" [best]" if improved else ""))
    last_state = {k: t.clone() for k, t in net.state_dict().items()}
    best_net = TinyVGG(X.shape[1], n_target).to(dev)
    best_net.load_state_dict(best["state"])
    return dict(net=best_net, netLast=net, lastState=last_state, bestEpoch=best["epoch"], bestVal=(best["ce"], best["acc"]),
                norm=norm, toClass=to_class, history=np.array(history), iterLoss=np.array(iter_loss),
                initialVal=v0, opts={k: v for k, v in opts.items() if k != "InitialNet"})
