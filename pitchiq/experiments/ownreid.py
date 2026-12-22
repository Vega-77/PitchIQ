"""A player re-ID trained on our own footage (session step 4.3, 2026-12-21).

    python -m pitchiq.experiments.ownreid crops <tag>    # one crop a second of every piece
    python -m pitchiq.experiments.ownreid train <name>   # a ResNet-50 on the TRAIN halves
    python -m pitchiq.experiments.ownreid embed <tag> --model <name>   # a look per piece
    python -m pitchiq.experiments.ownreid look <tag> --model <name>    # the look cue alone

Crops of the linker's pieces (idlink frags) are cut in one straight read of the video. Training
knows no names: crops of one piece are the same player, teammates on screen at the same moment
are not, and pieces that never share a moment say nothing. Where the shirt-number reader is sure
of a number, pieces of that team and number are one player too (`number_groups`), which is the
only link across minutes. ImageNet weights to start, so nothing here is research-only data.

Model own1 (six dev halves, 9000 steps, wb1 never trained on), look cue alone on wb1:
    named clips, nearest is the same person   94%   (detector look 60%, OSNet 70%)
    named clips, pair AUC                     0.87  (0.75, 0.83)
In the joiner (idlink group, cue 'reid' with Half(reid_file=...), opt-in) wb1's named pairs go
from 31/85 right at 6/699 wrong to 42/85 at 2/699 with reid_cut=0.1. Those settings were
compared on wb1 and wb2 has not been scored: see s4-3/ownreid/RESULT.md in the data folder.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from pitchiq.experiments.idlink import DATA, HELD_OUT, SAMPLE, _guard, _video, load_frags

OUT = DATA / 's4-3' / 'ownreid'
MIN_PIECE_S = 2.0  # shorter pieces hold too few crops to be an identity
PAD = 0.06  # of the box, each side
TRAIN = ('ww1', 'eb1', 'nb1', 'co2', 'pi2', 'wh2')  # dev halves; wb1 is where it is judged
SIZE = (192, 96)  # network input; players are 50-120 px tall in the video


def cover(F):
    """Per sample, the largest share of its box another piece's box hides at that moment."""
    f, box = F['s_f'], F['s_box']
    out = np.zeros(len(f), np.float32)
    frag = np.repeat(np.arange(len(F['win'])), np.diff(F['off']))
    slot = f // SAMPLE  # samples of two pieces can be up to two frames apart
    order = np.argsort(slot, kind='stable')
    cuts = np.flatnonzero(np.diff(slot[order])) + 1
    for g in np.split(order, cuts):
        if len(g) < 2:
            continue
        b = box[g]
        iw = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
        ih = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        inter[frag[g][:, None] == frag[g][None]] = 0
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        out[g] = inter.max(1) / np.maximum(area, 1)
    return out


def crops(tag, final=False):
    """One crop a second per piece seen >= MIN_PIECE_S, the least covered box of that second,
    at its own size, as JPEG -> crops_<tag>.bin and .npz (piece, frame, box, cover, offset)."""
    _guard(tag, final)
    _video(tag)
    import cv2

    from pitchiq.experiments import player_lab

    F = load_frags(tag)
    fps, off, cov = float(F['fps']), F['off'], cover(F)
    jobs = {}
    for i in np.flatnonzero(F['n_seen'] >= MIN_PIECE_S * fps):
        k = np.arange(off[i], off[i + 1])
        sec = ((F['s_f'][k] - F['s_f'][k[0]]) / fps).astype(int)
        for s in np.unique(sec):
            m = k[sec == s]
            j = int(m[np.argmin(cov[m])])
            jobs.setdefault(int(F['s_f'][j]), []).append((int(i), j))
    last = max(jobs)
    print(f'{tag}: {sum(map(len, jobs.values()))} crops, {player_lab.VIDEO}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(player_lab.VIDEO)
    piece, samp, pos, t0 = [], [], [0], time.time()
    with open(OUT / f'crops_{tag}.bin', 'wb') as fh:
        for f in range(last + 1):  # straight from frame 0: seeking lands on wrong frames
            if f % 9000 == 0:
                print(
                    f'  frame {f}/{last}, {len(piece)} crops, {time.time() - t0:.0f} s', flush=True
                )
            if not cap.grab():
                break
            if f not in jobs:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            H, W = img.shape[:2]
            for i, j in jobs[f]:
                x1, y1, x2, y2 = F['s_box'][j]
                px, py = PAD * (x2 - x1), PAD * (y2 - y1)
                c = img[
                    int(max(y1 - py, 0)) : int(min(y2 + py, H)),
                    int(max(x1 - px, 0)) : int(min(x2 + px, W)),
                ]
                if min(c.shape[:2]) < 6:
                    continue
                buf = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                fh.write(buf)
                piece.append(i)
                samp.append(j)
                pos.append(pos[-1] + len(buf))
    samp = np.asarray(samp)
    np.savez(
        OUT / f'crops_{tag}.npz',
        piece=np.asarray(piece, np.int32),
        frame=F['s_f'][samp],
        box=F['s_box'][samp],
        cover=cov[samp],
        pos=np.asarray(pos, np.int64),
    )
    print(
        f'{tag}: {len(piece)} crops, {pos[-1] / 1e6:.0f} MB, {time.time() - t0:.0f} s', flush=True
    )


def number_groups(tag, F, clash=0.03):
    """Player per piece from sure shirt-number reads, -1 unknown. A number whose pieces share
    the screen in more than `clash` of their pairs is a misread (8 stands for 3, 6 and 9) and
    is dropped."""
    from pitchiq.experiments.idlink import OUT as IDL
    from pitchiq.experiments.idlink import _crop_beliefs

    z = np.load(IDL / f'numbers_{tag}.npz')
    P = _crop_beliefs(z['dist'])
    ok, top = (z['leg'] >= 0.9) & (P.max(1) >= 0.9), P.argmax(1)
    d = {}
    for i in np.unique(z['frag'][ok]):
        k, c = np.unique(top[ok & (z['frag'] == i)], return_counts=True)
        if c.sum() >= 3 and c.max() >= 0.8 * c.sum() and F['team'][i] < 2:
            d.setdefault((int(F['team'][i]), int(k[c.argmax()])), []).append(int(i))
    out, kept = np.full(len(F['win']), -1), {}
    for key, v in d.items():
        a, b = F['first'][v], F['last'][v]
        both = np.minimum(b[:, None], b[None]) - np.maximum(a[:, None], a[None]) > 10
        iu = np.triu_indices(len(v), 1)
        if len(v) >= 3 and both[iu].mean() <= clash:
            out[v] = len(kept)
            kept[key] = len(v)
    return out, kept


class Crops:
    """One half's crops, kept as JPEG bytes in memory, with what is known of their pieces."""

    def __init__(self, tag, groups=True):
        z = np.load(OUT / f'crops_{tag}.npz')
        self.tag, self.pos, self.frame = tag, z['pos'], z['frame']
        self.buf = np.fromfile(OUT / f'crops_{tag}.bin', np.uint8)
        F = load_frags(tag)
        self.team, self.first, self.last = F['team'], F['first'], F['last']
        self.fps, self.n_piece = float(F['fps']), len(F['win'])
        clean = z['cover'] < 0.3
        self.of = {}
        for i in np.unique(z['piece']):
            k = np.flatnonzero(z['piece'] == i)
            self.of[int(i)] = k[clean[k]] if clean[k].sum() >= 2 else k
        self.group, self.kept = number_groups(tag, F) if groups else (np.full(self.n_piece, -1), {})

    def image(self, k):
        import cv2

        c = cv2.imdecode(self.buf[self.pos[k] : self.pos[k + 1]], cv2.IMREAD_COLOR)
        return cv2.resize(c, (SIZE[1], SIZE[0]), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]


def net(pretrained=False):
    """ResNet-50, last stride 1, average + max pooling, 512 numbers."""
    import torch
    import torchvision

    m = torchvision.models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
    m.layer4[0].conv2.stride = m.layer4[0].downsample[0].stride = (1, 1)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(*list(m.children())[:-2])
            self.head = torch.nn.Sequential(
                torch.nn.BatchNorm1d(2048), torch.nn.Linear(2048, 512, bias=False)
            )

        def forward(self, x):
            h = self.body(x)
            return torch.nn.functional.normalize(self.head(h.mean((2, 3)) + h.amax((2, 3))), dim=1)

    return Net()


def _norm(x):
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _augment(x):
    """Per crop: mirror, light, contrast, saturation, tint, blur by shrinking, shift, a hidden
    patch. The floodlights change a kit's tint across the pitch, so tint must not identify."""
    import torch
    import torch.nn.functional as nnf

    n, dev = len(x), x.device

    def u(a, b, *shape):
        return torch.rand(n, *shape, device=dev) * (b - a) + a

    flip = u(0, 1, 1, 1, 1) < 0.5
    x = torch.where(flip, x.flip(3), x)
    x = x * u(0.7, 1.35, 1, 1, 1) * u(0.9, 1.1, 3, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.75, 1.3, 1, 1, 1) + m
    g = x.mean(1, keepdim=True)
    x = ((x - g) * u(0.7, 1.3, 1, 1, 1) + g).clamp(0, 1)
    s = float(torch.rand(1) * 0.65 + 0.35)
    low = nnf.interpolate(x, scale_factor=s, mode='bilinear', antialias=True)
    low = nnf.interpolate(low, size=x.shape[2:], mode='bilinear')
    x = torch.where(u(0, 1, 1, 1, 1) < 0.5, low, x)
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0], th[:, 1, 1] = u(0.88, 1.1), u(0.88, 1.1)
    th[:, 0, 2], th[:, 1, 2] = u(-0.12, 0.12), u(-0.08, 0.08)
    x = nnf.grid_sample(x, nnf.affine_grid(th, x.shape, align_corners=False), align_corners=False)
    H, W = x.shape[2:]
    yy, xx = torch.arange(H, device=dev).view(1, H, 1), torch.arange(W, device=dev).view(1, 1, W)
    cy, cx, hh, hw = u(0, H, 1, 1), u(0, W, 1, 1), u(0.05, 0.2, 1, 1) * H, u(0.1, 0.35, 1, 1) * W
    hide = ((yy - cy).abs() < hh) & ((xx - cx).abs() < hw) & (u(0, 1, 1, 1) < 0.4)
    return torch.where(hide[:, None], u(0, 1, 3, 1, 1), x)


def _scenes(sets, rng, n_pair=2, per_scene=9, per_piece=4):
    """Crops to train on: `n_pair` pairs of moments, each a team's pieces on screen together. In
    a pair both moments hold the same player when a sure number links two pieces, so teammates
    of either moment are certain strangers to that player in the other. Returns (set, crop)
    pairs, the player of each crop, and which player pairs are certain strangers."""
    items, who, spans, base = [], [], [], 0
    for _ in range(n_pair):
        S = sets[rng.integers(len(sets))]
        g = np.unique(S.group[S.group >= 0])
        if len(g) and rng.random() < 0.7:
            mem = [i for i in np.flatnonzero(S.group == rng.choice(g)) if i in S.of]
            anchors = list(rng.choice(mem, min(2, len(mem)), replace=False))
        else:
            pool = S.pool
            anchors = [int(pool[rng.integers(len(pool))]) for _ in range(2)]
        for a in anchors:
            t = rng.uniform(S.first[a], S.last[a])
            live = S.pool[
                (S.team[S.pool] == S.team[a]) & (S.first[S.pool] <= t) & (S.last[S.pool] >= t)
            ]
            live = live[live != a]
            rng.shuffle(live)
            for i in [int(a), *map(int, live[: per_scene - 1])]:
                if any(q[0] is S and q[1] == i for q in spans[base:]):
                    continue
                spans.append((S, i))
                k = S.of[i]
                for c in rng.choice(k, per_piece, replace=len(k) < per_piece):
                    items.append((S, int(c)))
                    who.append(len(spans) - 1)
        base = len(spans)
    n = len(spans)
    same, apart = np.eye(n, dtype=bool), np.zeros((n, n), bool)
    for x in range(n):
        for y in range(n):
            (A, i), (B, j) = spans[x], spans[y]
            if x == y or A is not B or A.team[i] != A.team[j]:
                continue
            if A.group[i] >= 0 and A.group[i] == A.group[j]:
                same[x, y] = True
            elif min(A.last[i], A.last[j]) - max(A.first[i], A.first[j]) > 10:
                apart[x, y] = True
    s = same.astype(int)
    apart = ((s @ apart.astype(int) @ s) > 0) & ~same
    return items, np.asarray(who), same, apart


def _loss(e, pos, neg, temp=0.1):
    """Each same-player pair against all of the anchor's certain strangers."""
    import torch

    s = e @ e.T / temp
    nl = torch.logsumexp(s.masked_fill(~neg, -1e4), 1, keepdim=True)
    lp = torch.logaddexp(s, nl.expand_as(s)) - s
    w = (pos & neg.any(1, keepdim=True)).float()
    n = w.sum(1)
    return ((lp * w).sum(1) / n.clamp(min=1))[n > 0].mean()


def train(name, tags=TRAIN, steps=9000, lr=3e-4, seed=0, groups=True, every=1000):
    """-> <name>.pt. wb1 is scored on the way for the log only: the last step is the model."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import torch

    if set(tags) & HELD_OUT:
        raise SystemExit('a held-out half is never trained on')
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    sets = []
    for t in tags:
        S = Crops(t, groups)
        S.pool = np.array([i for i in S.of if S.team[i] < 2 and len(S.of[i]) >= 3])
        sets.append(S)
        print(f'{t}: {len(S.pool)} pieces, numbers {S.kept}', flush=True)
    dev = 'cuda'
    m = net(True).to(dev).train()
    head = [p for k, p in m.named_parameters() if k.startswith('head')]
    body = [p for k, p in m.named_parameters() if not k.startswith('head')]
    opt = torch.optim.AdamW(
        [dict(params=body, lr=lr / 3), dict(params=head, lr=lr)], weight_decay=5e-4
    )
    peak = [lr / 3, lr]
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, peak, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    q = queue.Queue(8)

    def feed(k):
        rng = np.random.default_rng([seed, k])
        with ThreadPoolExecutor(3) as ex:
            while True:
                items, who, same, apart = _scenes(sets, rng)
                ims = np.stack(list(ex.map(lambda c: c[0].image(c[1]), items)))
                q.put((ims, who, same, apart))

    for k in range(3):
        threading.Thread(target=feed, args=(k,), daemon=True).start()
    t0, run = time.time(), []
    for step in range(1, steps + 1):
        ims, who, same, apart = q.get()
        x = torch.from_numpy(ims).to(dev).permute(0, 3, 1, 2).float() / 255
        x = _norm(_augment(x))
        w = torch.from_numpy(who).to(dev)
        pos = torch.from_numpy(same).to(dev)[w][:, w] & ~torch.eye(len(w), dtype=bool, device=dev)
        neg = torch.from_numpy(apart).to(dev)[w][:, w]
        with torch.autocast('cuda'):
            e = m(x)
        loss = _loss(e.float(), pos, neg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        run.append(loss.item())
        if step % 200 == 0:
            print(
                f'step {step}/{steps} loss {np.mean(run[-200:]):.3f} {len(w)} crops '
                f'{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB',
                flush=True,
            )
        if step % every == 0 or step == steps:
            torch.save(m.state_dict(), OUT / f'{name}.pt')
            look('wb1', m)
            m.train()


def _embed(m, C, pieces, n_box=15, batch=256):
    """Unit look per piece: the mean of up to `n_box` crops spread over it, each with its
    mirror image."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    m.eval()
    ks, who = [], []
    for i in pieces:
        k = C.of[int(i)]
        k = k[np.linspace(0, len(k) - 1, min(n_box, len(k))).astype(int)]
        ks += list(k)
        who += [int(i)] * len(k)
    E = []
    with ThreadPoolExecutor(8) as ex, torch.no_grad(), torch.autocast('cuda'):
        for a in range(0, len(ks), batch):
            ims = np.stack(list(ex.map(C.image, ks[a : a + batch])))
            x = _norm(torch.from_numpy(ims).cuda().permute(0, 3, 1, 2).float() / 255)
            e = torch.nn.functional.normalize((m(x) + m(x.flip(3))).float(), dim=1)
            E.append(e.cpu().numpy())
    E, who = np.concatenate(E), np.asarray(who)
    out = np.stack([E[who == i].mean(0) for i in pieces])
    return out / np.linalg.norm(out, axis=1, keepdims=True), E, who


def load(name):
    import torch

    m = net()
    m.load_state_dict(torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True))
    return m.eval().cuda()


def embed(tag, name, final=False, min_s=5.0):
    """The look of every piece the joiner uses -> reid_<tag>_<name>.npz (as idlink reid)."""
    _guard(tag, final)
    F, C, t0 = load_frags(tag), Crops(tag, groups=False), time.time()
    ids = np.array([i for i in np.flatnonzero(F['n_seen'] >= min_s * F['fps']) if int(i) in C.of])
    emb, _, _ = _embed(load(name), C, ids)
    out = OUT / f'reid_{tag}_{name}.npz'
    np.savez(out, frag=ids, emb=emb.astype(np.float32), weights=name)
    print(f'{len(ids)} pieces in {time.time() - t0:.0f} s -> {out}', flush=True)


_LOOK = {}


def look(tag, m, final=False):
    """The look cue alone. Named clips: is the nearest other clip of that kit the same person,
    and the pair AUC (session step 3.5's measure). Sure-number pieces: the same two figures on
    a few hundred pieces (one team's, never two on screen together)."""
    from pitchiq.experiments.idlink import Half
    from pitchiq.experiments.idscore import truth

    _guard(tag, final)
    if tag not in _LOOK:
        H, C = Half(tag), Crops(tag)
        got = [(q, H.unit_of(q)) for q in truth([tag]) if q['v'] == 'named' and q['sure']]
        got = [(q, i) for q, i in got if i is not None and i in C.of]
        _LOOK[tag] = H, C, got
    H, C, got = _LOOK[tag]
    F = H.F
    sure = np.array([i for i in np.flatnonzero(C.group >= 0) if i in C.of])
    lab = np.array([i for _, i in got])
    ids = np.unique(np.r_[lab, sure])
    row = {int(i): k for k, i in enumerate(ids)}
    looks = {'own re-ID': _embed(m, C, ids)[0]}
    looks['detector'] = F['feat'][ids] / np.linalg.norm(F['feat'][ids], axis=1, keepdims=True)
    if np.isfinite(H.reid[ids]).all():
        looks['OSNet'] = H.reid[ids]

    def figures(E, unit, person, kit):
        D = 1 - E @ E.T
        over = np.minimum(F['last'][unit][:, None], F['last'][unit][None]) - np.maximum(
            F['first'][unit][:, None], F['first'][unit][None]
        )
        ok = (kit[:, None] == kit[None]) & (unit[:, None] != unit[None])
        same, iu = person[:, None] == person[None], np.triu(np.ones_like(ok), 1)
        has = (ok & same).any(1)
        hit = same[np.arange(len(D)), np.where(ok, D, np.inf).argmin(1)][has]
        p, n = D[ok & iu & same], D[ok & iu & ~same]
        auc = np.searchsorted(np.sort(n), p, side='right').mean() / len(n)
        far = D[ok & iu & same & (over < -60 * H.fps)]
        cut = np.quantile(n, 0.01)
        return 100 * hit.mean(), 1 - auc, 100 * (far < cut).mean()

    kit = np.array([q['kit'] for q, _ in got])
    who = np.array([q['person'] for q, _ in got])
    for k, E in looks.items():
        a = figures(E[[row[i] for i in lab]], lab, who, kit)
        b = figures(E[[row[i] for i in sure]], sure, C.group[sure], F['team'][sure])
        print(
            f'  {tag} {k:10} named clips: nearest right {a[0]:.0f}%, AUC {a[1]:.3f} | '
            f'number pieces: {b[0]:.0f}%, {b[1]:.3f}, pairs a minute apart matched at 1% '
            f'wrong {b[2]:.0f}%',
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='python -m pitchiq.experiments.ownreid', description=__doc__.split('\n')[0]
    )
    ap.add_argument('cmd', choices=['crops', 'train', 'embed', 'look'])
    ap.add_argument('tag', help='a half, or the name of the model to train')
    ap.add_argument('--model', default='own1')
    ap.add_argument('--steps', type=int, default=9000)
    ap.add_argument('--halves', nargs='+', default=list(TRAIN))
    ap.add_argument('--no-numbers', action='store_true', help='pieces only, no number links')
    ap.add_argument('--final', action='store_true')
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == 'crops':
        crops(a.tag, a.final)
    elif a.cmd == 'train':
        train(a.tag, tuple(a.halves), a.steps, groups=not a.no_numbers)
    elif a.cmd == 'embed':
        embed(a.tag, a.model, a.final)
    else:
        look(a.tag, load(a.model), a.final)
    return 0


if __name__ == '__main__':
    sys.exit(main())
