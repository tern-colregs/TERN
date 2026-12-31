"""
The black box: a small neural network that reads the scene itself, not the action plane.

Every other ship is one row of numbers: where it is and how it moves relative to the own ship. An attention layer turns the rows
of all ships into one vector, whatever their number (the design of SHINE, Martinez-Baselga et al. 2026, without its memory of
past steps: the agent has none either). A small network turns that vector into the decision. Two networks, trained on the
same crew records as the tables of the agent (supervised learning, no reward):
    WHEN   probability that the crew makes an opening turn at this step
    HOW    probability that the turn is to starboard, and the size of the turn
Training needs PyTorch (fit()); running a trained network does not (forward() is plain numpy).
"""
import pickle
import time

import numpy as np
import pandas as pd
from tern.core import plane as ap
from tern.config import BIG, NM, OUT
from tern.util import log, parallel, progress

N_MAX, WIDTH = 16, 64                      # ships read (the nearest ones); width of every hidden layer
R0, V0, T0 = 6 * NM, 10.0, 1800.0          # scales: distance (m), speed (m/s), time (s)
N_OWN, N_SHIP = 4, 8
NEG_PER_POS, VAL_SHARE, RATE, DECAY = 20, 0.15, 1e-3, 1e-5        # steps without a turn kept per step with one; share of the fit days that stops the training
OWN_NAMES = ["speed ahead", "speed to starboard", "course offset of the command", "speed ratio of the command"]
SHIP_NAMES = ["position ahead", "position to starboard", "relative velocity ahead", "relative velocity to starboard", "range",
              "DCPA if both go straight on", "TCPA if both go straight on", "large vessel"]


def scene(tg, ov, psi, cmd, typ):
    """The numbers the network reads, in the frame of the plan (ahead = along the planned course, starboard = to its right).
    tg = the other ships (mmsi, source, relative position, velocity, status), ov = velocity of the own ship (east, north),
    psi = planned course (rad), cmd = command in force (course offset in deg, speed ratio), typ(mmsi) = kind of ship.
    Returns (own, ships): own = OWN_NAMES, ships = one row of SHIP_NAMES per ship, nearest first, at most N_MAX."""
    c, s = np.cos(psi), np.sin(psi)
    o = np.array([ov[0] * s + ov[1] * c, ov[0] * c - ov[1] * s])
    own = np.array([o[0] / V0, o[1] / V0, cmd[0] / 30.0, cmd[1]], np.float32)
    rows = []
    for m, _, p, v, _ in tg:
        px, py = p[0] * s + p[1] * c, p[0] * c - p[1] * s
        wx, wy = (v[0] - ov[0]) * s + (v[1] - ov[1]) * c, (v[0] - ov[0]) * c - (v[1] - ov[1]) * s
        w2 = wx * wx + wy * wy
        t = -(px * wx + py * wy) / w2 if w2 > 1e-6 else 0.0
        d = np.hypot(px + wx * max(t, 0.0), py + wy * max(t, 0.0))
        rows.append((px / R0, py / R0, wx / V0, wy / V0, np.hypot(px, py) / R0, d / R0, float(np.clip(t / T0, -1.0, 2.0)), float(typ(m) in BIG)))
    rows.sort(key=lambda r: r[4])
    return own, np.array(rows[:N_MAX], np.float32).reshape(-1, N_SHIP)


def forward(W, own, ships):
    """Output of one network for one scene (numpy). W = its weights by the names of the layers:
    e1, e2 = the two layers that read one ship (together with the own ship), a = attention score of a ship,
    o1, o2 = the two layers that turn the weighted sum over the ships (and the own ship) into the output."""
    relu = lambda x: np.maximum(x, 0.0)
    x = np.concatenate([ships, np.repeat(own[None], len(ships), 0)], 1)
    h = relu(relu(x @ W["e1.weight"].T + W["e1.bias"]) @ W["e2.weight"].T + W["e2.bias"])
    a = (h @ W["a.weight"].T + W["a.bias"])[:, 0]
    a = np.exp(a - a.max())
    a /= a.sum()
    z = np.concatenate([(a[:, None] * h).sum(0), own])
    return relu(z @ W["o1.weight"].T + W["o1.bias"]) @ W["o2.weight"].T + W["o2.bias"], a


def scenes_day(args):
    """Scenes of the given steps of one day: rows of (ego, k, course offset, speed ratio, planned course in deg)."""
    day, rows = args
    D = ap.Day(day)
    typ = lambda m: str(D.typ.get(m) or "ship")
    out = []
    for ego, k, dp, u, psi in rows:
        o = D.own(int(ego), int(k))
        out.append(None if o is None else scene(D.targets(int(ego), int(k), o[0]), o[1], np.radians(psi), (float(dp), float(u)), typ))
    return day, out


def scenes(X, workers, name):
    """Scenes of the rows of X (columns date, ego, k, dp, u, psi). Returns arrays own (n, 4), ships (n, N_MAX, 8), mask (n, N_MAX);
    ok (n) = the scene exists and holds at least one ship."""
    X = X.reset_index(drop=True)
    own, ships, mask = np.zeros((len(X), N_OWN), np.float32), np.zeros((len(X), N_MAX, N_SHIP), np.float32), np.zeros((len(X), N_MAX), bool)
    tasks = [(d, list(zip(g["ego"], g["k"], g["dp"], g["u"], g["psi"]))) for d, g in X.groupby("date")]
    index = [g.index.to_numpy() for _, g in X.groupby("date")]
    for ii, (_, res) in zip(index, parallel(scenes_day, tasks, workers, name)):
        for i, r in zip(ii, res):
            if r is not None and len(r[1]):
                own[i], ships[i, :len(r[1])], mask[i, :len(r[1])] = r[0], r[1], True
    return own, ships, mask, mask.any(axis=1)


def _torch():
    try:
        import torch
    except ImportError as x:
        raise SystemExit("the network versions need PyTorch: pip install torch   (or take 'net' out of kinds and ablation in configs/method.json)") from x
    return torch


def _module(n_out):
    torch = _torch()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            L = torch.nn.Linear
            self.e1, self.e2, self.a, self.o1, self.o2 = L(N_SHIP + N_OWN, WIDTH), L(WIDTH, WIDTH), L(WIDTH, 1), L(WIDTH + N_OWN, WIDTH), L(WIDTH, n_out)

        def forward(self, own, ships, mask):
            x = torch.cat([ships, own[:, None, :].expand(-1, ships.shape[1], -1)], -1)
            h = torch.relu(self.e2(torch.relu(self.e1(x))))
            a = torch.softmax(self.a(h).squeeze(-1).masked_fill(~mask, -1e9), 1)
            return self.o2(torch.relu(self.o1(torch.cat([(a[..., None] * h).sum(1), own], -1))))
    return Net()


def _train(data, y, loss_fn, n_out, fit, name, batch, epochs, patience, seed=0):
    """Train one network. data = (own, ships, mask); fit = rows used for the weights, the others stop the training
    (the epoch with the smallest loss on them is kept). Returns the weights as numpy arrays and the two losses."""
    torch = _torch()
    torch.manual_seed(int(seed))
    T = [torch.as_tensor(a) for a in data] + [torch.as_tensor(np.asarray(y, np.float32))]
    tr, va = np.flatnonzero(fit), np.flatnonzero(~fit)
    net = _module(n_out)
    opt = torch.optim.Adam(net.parameters(), lr=RATE, weight_decay=DECAY)
    rng, best, state, wait, t0 = np.random.default_rng(int(seed)), np.inf, None, 0, time.time()
    log.info(f"NETWORK {name}: training on {len(tr)} rows, at most {epochs} epochs; it stops when the loss on the {len(va)} rows of the stop days "
             f"has not fallen for {patience} epochs")
    batches = max(1, len(tr) // batch)
    for ep in range(epochs):
        net.train()
        seen = time.time()
        for nb, b in enumerate(np.array_split(rng.permutation(tr), batches)):
            opt.zero_grad()
            loss_fn(net(T[0][b], T[1][b], T[2][b]), T[3][b]).backward()
            opt.step()
            if time.time() - seen > 2:                      # a long epoch: the bar moves inside it (screen only)
                progress(f"network {name}: epochs", ep + (nb + 1) / batches, epochs, t0, record=False, left="left at most",
                         note="" if not np.isfinite(best) else f"best loss on the stop days {best:.4f}")
                seen = time.time()
        net.eval()
        with torch.no_grad():
            lv = float(loss_fn(net(T[0][va], T[1][va], T[2][va]), T[3][va]))
        if lv < best - 1e-5:
            best, state, wait = lv, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
        progress(f"network {name}: epochs", ep + 1, epochs, t0, left="left at most", record=epochs <= 100 or (ep + 1) % 10 == 0,
                 note=f"loss on the stop days {lv:.4f}, best {best:.4f}, {wait} of {patience} epochs without a fall")
        if wait >= patience:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        lt = float(loss_fn(net(T[0][tr], T[1][tr], T[2][tr]), T[3][tr]))
    W = {k: v.numpy().astype(np.float64) for k, v in state.items()}
    i = int(tr[0])
    same = float(np.abs(forward(W, data[0][i], data[1][i][data[2][i]])[0] - net(T[0][i:i + 1], T[1][i:i + 1], T[2][i:i + 1]).detach().numpy()[0]).max())
    assert same < 1e-3, f"the numpy forward pass differs from PyTorch by {same}"
    log.info(f"NETWORK {name}: {len(tr)} rows for the weights, {len(va)} to stop; stopped after {ep + 1} epochs, loss {lt:.4f} / {best:.4f}; "
             f"{sum(v.size for v in W.values())} weights; {time.time() - t0:.0f} s")
    return W, dict(rows=int(len(tr)), rows_stop=int(len(va)), epochs=int(ep + 1), loss=lt, loss_stop=best, weights=int(sum(v.size for v in W.values())))


def fit(S, Tn, workers, seeds=(0,)):
    """Train the two networks on the fit days, once for every seed (start of the weights and order of the samples); the samples and the stop
    days are the same for all. Returns {seed: network}. S = the steps (with the label 'resolve' = opening turn at this step), Tn = the
    opening turns. The last VAL_SHARE of the fit days only stop the training; the validation days are never read."""
    torch = _torch()
    torch.set_num_threads(max(1, min(int(workers), 8)))
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "psi_plan"])
    E["date"] = E["date"].astype(str)
    days = sorted(S["date"].unique())
    late = set(days[int(len(days) * (1 - VAL_SHARE)):])
    rng = np.random.default_rng(0)
    # WHEN: every step with an opening turn and NEG_PER_POS times as many of the others
    pos, neg = np.flatnonzero(S["resolve"] == 1), np.flatnonzero(S["resolve"] == 0)
    q = min(1.0, NEG_PER_POS * len(pos) / max(len(neg), 1))
    X = S.iloc[np.sort(np.r_[pos, rng.choice(neg, int(round(q * len(neg))), replace=False)])].merge(E, on=["date", "enc"])
    X = X.assign(dp=X["cmd_dpsi"], u=X["cmd_u"], psi=X["psi_plan"])
    own, ships, mask, ok = scenes(X, workers, "scenes of the steps")
    X, own, ships, mask = X[ok].reset_index(drop=True), own[ok], ships[ok], mask[ok]
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    data_w, day_w = (own, ships, mask), ~X["date"].isin(late).to_numpy()
    shift = float(np.log(q))                                # the other steps were thinned by q: the odds of acting are q times smaller
    w = np.where(X["resolve"] == 1, 1.0, 1 / q)
    ref = ((X["mn"] >= 0.5) & (X["mn"] < 1.0)).to_numpy()
    # HOW: the opening turns; side (starboard = 1) and size (in units of 10 deg)
    H = Tn.merge(E, on=["date", "enc"]).assign(k=lambda d: d["k_d"], dp=lambda d: d["dp0"], u=lambda d: d["u0"], psi=lambda d: d["psi_plan"])
    own, ships, mask, ok = scenes(H, workers, "scenes of the turns")
    H, own, ships, mask = H[ok].reset_index(drop=True), own[ok], ships[ok], mask[ok]
    y = np.c_[H["stbd"].to_numpy(float), H["aturn"].to_numpy(float) / 10.0]
    how = lambda out, t: bce(out[:, 0], t[:, 0]) + torch.nn.functional.smooth_l1_loss(out[:, 1], t[:, 1])
    day_h, out = ~H["date"].astype(str).isin(late).to_numpy(), {}
    for seed in seeds:
        tag = f" (training {seed})" if len(seeds) > 1 else ""
        Ww, iw = _train(data_w, X["resolve"].to_numpy()[:, None], bce, 1, day_w, "WHEN" + tag, 256, 60, 6, seed)
        log.info(f"NETWORK WHEN{tag}: its probability for each of the {len(X)} steps (for the background rate)")
        p = 1 / (1 + np.exp(-(np.array([forward(Ww, o, s[m])[0][0] for o, s, m in zip(*data_w)]) + shift)))
        bg = float(np.average(p[ref], weights=w[ref]))
        Wh, ih = _train((own, ships, mask), y, how, 2, day_h, "HOW" + tag, 32, 300, 25, seed)
        log.info(f"NETWORK{tag}: steps without an opening turn thinned to {q:.3f}; background {bg * 100:.2f} per 100 steps (table: see WHEN)")
        out[int(seed)] = dict(when=Ww, how=Wh, shift=shift, bg=bg, info=dict(when=iw, how=ih, thinned=q, n_max=N_MAX, width=WIDTH, own=OWN_NAMES, ship=SHIP_NAMES,
                                                                             stop_days=len(late), fit_days=len(days) - len(late), seed=int(seed)))
    return out


def p_when(N, sc):
    """Probability of an opening turn at this step, the background taken off (as table H of the agent does)."""
    if sc is None or not len(sc[1]):
        return 0.0
    z = forward(N["when"], sc[0], sc[1])[0][0] + N["shift"]
    return max(float(1 / (1 + np.exp(-z))) - N["bg"], 0.0)


def how(N, sc):
    """(probability of starboard, size of the turn in deg) for this scene."""
    z = forward(N["how"], sc[0], sc[1])[0]
    return float(1 / (1 + np.exp(-z[0]))), float(np.clip(10.0 * z[1], 5.0, 60.0))


def step_logits(N, S, workers, name):
    """Logit of an opening turn (the thinning of the training sample taken off) for the steps S (columns date, enc, ego, k, cmd_dpsi,
    cmd_u), in the order of S. A step without a ship in its scene: -20 (probability 0)."""
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "psi_plan"])
    E["date"] = E["date"].astype(str)
    X = S[["date", "enc", "ego", "k", "cmd_dpsi", "cmd_u"]].merge(E, on=["date", "enc"], how="left").assign(dp=lambda d: d["cmd_dpsi"], u=lambda d: d["cmd_u"], psi=lambda d: d["psi_plan"])
    own, ships, mask, ok = scenes(X, workers, name)
    return np.array([forward(N["when"], o, s[m])[0][0] if g else -20.0 for o, s, m, g in zip(own, ships, mask, ok)]) + N["shift"]


def val_steps(S, workers, name="scenes of the validation steps"):
    """Probability of an opening turn (before the background is taken off) for the steps S, for the check of the parts."""
    N = pickle.load(open(OUT / "models.pkl", "rb"))["net"]
    return 1 / (1 + np.exp(-step_logits(N, S, workers, name)))


def val_turns(T, workers):
    """Probability of starboard and size (deg) for the turns T (columns date, enc, ego, k_d, dp0, u0)."""
    N = pickle.load(open(OUT / "models.pkl", "rb"))["net"]
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "psi_plan"])
    E["date"] = E["date"].astype(str)
    X = T[["date", "enc", "ego", "k_d", "dp0", "u0"]].merge(E, on=["date", "enc"], how="left").assign(k=lambda d: d["k_d"], dp=lambda d: d["dp0"], u=lambda d: d["u0"], psi=lambda d: d["psi_plan"])
    own, ships, mask, ok = scenes(X, workers, "scenes of the validation turns")
    out = np.array([how(N, (o, s[m])) if g else (np.nan, np.nan) for o, s, m, g in zip(own, ships, mask, ok)])
    return out[:, 0], out[:, 1]

