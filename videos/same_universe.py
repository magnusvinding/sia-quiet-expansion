"""Two ways to be non-grabby

Both panels show the same potential civilizations in a 2D model. On the left,
99.9% are non-expansionists. On the right, 99.9% are quiet expansionists.
Run `python3 same_universe.py` with the argument `test`, `render` or `end`.
"""

import argparse

MODEL = dict(mu0=10000.0, g=0.001, v=0.5, W=13.0, S=52.0)
W1 = MODEL["W"]


def panel_simulation():
    """Build the panel sampler for the video and the independent seed scan."""
    import ctypes
    import numpy as np
    from simcore import MU_PER_A, H_total, T_START, TT, U5, bp, build, cptr, dp, eta_of_t, ip

    A2 = MODEL["mu0"] / MU_PER_A[2]
    # ---------- labelled box simulation ----------
    _lb = build("box2d")
    _lb.box2d.argtypes = [
        ctypes.c_int,
        dp,
        dp,
        dp,
        bp,
        bp,
        bp,
        ctypes.c_double,
        ip,
        bp,
        ctypes.c_int,
        dp,
        dp,
        dp,
        bp,
        ip,
    ]
    _lb.box2d.restype = ctypes.c_int

    def make_events(seed):
        rng = np.random.default_rng(seed)
        n = rng.poisson(A2 * H_total * MODEL["S"] ** 2)
        t = T_START + TT * rng.random(n) ** (1 / 6)  # density proportional to (t-5)^5
        o = np.argsort(t)
        t = t[o]
        x = (rng.random(n) - 0.5) * MODEL["S"]
        y = (rng.random(n) - 0.5) * MODEL["S"]
        gfl = (rng.random(n) < MODEL["g"]).astype(np.uint8)
        need = ((np.abs(x) < MODEL["W"] / 2) & (np.abs(y) < MODEL["W"] / 2)).astype(np.uint8)
        return dict(t=t, u=eta_of_t(t) - U5, x=x, y=y, g=gfl, n=n, need=need)

    def run_panel(ev, mode):
        n = ev["n"]
        e = ev["g"].copy() if mode == "left" else np.ones(n, np.uint8)
        st = np.zeros(n, np.int32)
        sky = np.zeros(n, np.uint8)
        maxL = 40000
        Lx = np.zeros(maxL)
        Ly = np.zeros(maxL)
        Lu = np.zeros(maxL)
        Lg = np.zeros(maxL, np.uint8)
        Lev = np.zeros(maxL, np.int32)
        nL = _lb.box2d(
            n,
            cptr(ev["x"], dp),
            cptr(ev["y"], dp),
            cptr(ev["u"], dp),
            cptr(ev["g"], bp),
            cptr(e, bp),
            cptr(ev["need"], bp),
            MODEL["v"],
            cptr(st, ip),
            cptr(sky, bp),
            maxL,
            cptr(Lx, dp),
            cptr(Ly, dp),
            cptr(Lu, dp),
            cptr(Lg, bp),
            cptr(Lev, ip),
        )
        if nL == -2:
            raise ValueError("Invalid panel dimensions, speed or buffers")
        if nL < 0:
            raise RuntimeError("Too many launches for the panel buffer")
        return dict(status=st, Lx=Lx[:nL], Ly=Ly[:nL], Lu=Lu[:nL], Lg=Lg[:nL].astype(bool), nL=nL)

    return make_events, run_panel


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render two alternatives for the same potential civilizations."
    )
    parser.add_argument("mode", choices=("test", "render", "end"))
    mode = parser.parse_args(argv).mode
    import ctypes
    import os
    import time

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.integrate import cumulative_trapezoid

    from simcore import (
        prepare_render,
        C,
        F,
        FH,
        FPS,
        FW,
        MU_PER_A,
        OUT,
        SCN,
        U5,
        build,
        concat,
        cone_vol,
        cptr,
        dp,
        encode,
        eta_of_t,
        f32,
        hg,
        ip,
        kjma,
        launch_stats,
        mix,
        sig,
        stills,
        t0,
        tg,
        u0,
        ug,
    )

    prepare_render(needs_ffmpeg=mode != "test")
    make_events, run_panel = panel_simulation()
    MOVIE = OUT / "Two ways to be non-grabby.mp4"
    SEED = 3174
    A2 = MODEL["mu0"] / MU_PER_A[2]
    _AG = A2 * kjma(2, MODEL["v"])
    _ifull = int(np.searchsorted(_AG, 25.0))
    UCAP_R = float(ug[_ifull])  # conformal time by which the right-hand panel is certainly full

    # ---------- toy averages from a past-light-cone Monte Carlo ----------
    _lc = build("conemc")
    _lc.cone_mc.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ip,
        ctypes.c_uint64,
        ctypes.c_int,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ip,
    ]
    _w = hg * cone_vol(2)
    _cdf = cumulative_trapezoid(_w, tg, initial=0.0)
    _cdf /= _cdf[-1]
    UINV2 = np.ascontiguousarray(np.interp(np.linspace(0, 1, 400001), _cdf, ug))

    def cone_K(mu, nreal, seed):
        rng = np.random.default_rng(seed)
        N = np.ascontiguousarray(rng.poisson(mu, nreal).astype(np.int32))
        K = np.zeros(nreal, dtype=np.int32)
        if (
            _lc.cone_mc(
                2,
                nreal,
                cptr(N, ip),
                seed * 7919 + 13,
                len(UINV2),
                cptr(UINV2, dp),
                u0,
                MODEL["v"],
                cptr(K, ip),
            )
            != 0
        ):
            raise MemoryError("Cannot allocate the past-light-cone sample")
        return K

    _K = cone_K(MODEL["mu0"], 4000, 8000)
    TOY = dict(left=float(np.exp(-MODEL["g"] * MODEL["mu0"])), right=float(np.mean((1 - MODEL["g"]) ** _K)))
    TOY["ratio"] = TOY["right"] / TOY["left"]
    print(
        f"toy averages: empty skies {100 * TOY['left']:.4f}% (left) vs {100 * TOY['right']:.2f}% (right), ratio {TOY['ratio']:,.0f}; "
        f"E[K] {_K.mean():.1f} (exact {launch_stats(MODEL['mu0'], 2)['K']:.1f})"
    )

    P1 = 760
    S1 = P1 / W1
    T_BEG = 6.0  # the clock starts just before the first civilization in the frame (emergence is possible from 5.0)
    N_INTRO, N_RUN, N_END = (
        30,
        720,
        306,
    )  # a one-second opening hold; 720 frames for 6.0 to 13.8 Gyr (92.4 frames per Gyr)
    N_FADE = 26  # closing change of caption: 13 frames out, then 13 frames in
    LIFE = 0.12  # Gyr a civilisation's dot stays on screen after it arises (every civilisation is drawn)
    DOT_R = 2.0
    GYR_PER_FRAME = (t0 - T_BEG) / N_RUN
    PX_L, PX_R, PY = 40, 1120, 140

    def arrival(pan, n, ucap):
        s = n / W1
        xs = (-W1 / 2 + (np.arange(n) + 0.5) / s).astype(np.float32)
        Tc = np.full((n, n), np.inf, np.float32)
        own = np.full((n, n), -1, np.int32)
        v = MODEL["v"]
        for j in range(pan["nL"]):
            R = v * (ucap - pan["Lu"][j])
            if R <= 0:
                continue
            x0, y0 = pan["Lx"][j], pan["Ly"][j]
            ix0 = max(0, int(np.floor((x0 - R + W1 / 2) * s)))
            ix1 = min(n, int(np.ceil((x0 + R + W1 / 2) * s)) + 1)
            iy0 = max(0, int(np.floor((y0 - R + W1 / 2) * s)))
            iy1 = min(n, int(np.ceil((y0 + R + W1 / 2) * s)) + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            dx = xs[ix0:ix1][None, :] - np.float32(x0)
            dy = xs[iy0:iy1][:, None] - np.float32(y0)
            T = np.float32(pan["Lu"][j]) + np.sqrt(dx * dx + dy * dy) / np.float32(v)
            sub = Tc[iy0:iy1, ix0:ix1]
            m = T < sub
            sub[m] = T[m]
            own[iy0:iy1, ix0:ix1][m] = j
        return Tc, own

    def panel_fields(pan, ucap):
        P = P1
        Tc, own = arrival(pan, P, ucap)
        Tc2, own2 = arrival(pan, 2 * P, ucap)
        ok = (Tc2 <= u0) & (own2 >= 0)
        e = np.zeros((2 * P, 2 * P), bool)
        h = (own2[:, :-1] != own2[:, 1:]) & ok[:, :-1] & ok[:, 1:]
        e[:, :-1] |= h
        e[:, 1:] |= h
        w = (own2[:-1, :] != own2[1:, :]) & ok[:-1, :] & ok[1:, :]
        e[:-1, :] |= w
        e[1:, :] |= w
        e = cv2.dilate(e.astype(np.uint8), np.ones((2, 2), np.uint8))
        bmask = np.clip(e.reshape(P, 2, P, 2).mean((1, 3)).astype(np.float32) * 1.5, 0, 1)
        isg = np.zeros((P, P), np.float32)
        cl = own >= 0
        isg[cl] = pan["Lg"][own[cl]].astype(np.float32)
        xs = (-W1 / 2 + (np.arange(P) + 0.5) / S1).astype(np.float32)
        Tl = np.full((P, P), np.inf, np.float32)
        for j in np.where(pan["Lg"])[0]:
            dx = xs[None, :] - np.float32(pan["Lx"][j])
            dy = xs[:, None] - np.float32(pan["Ly"][j])
            np.minimum(Tl, np.float32(pan["Lu"][j]) + np.sqrt(dx * dx + dy * dy), out=Tl)
        terr = np.where(isg[..., None] > 0, f32(C["grabby"]), f32(C["quiet"])).astype(np.float32)
        edge = np.where(isg[..., None] > 0, f32(C["grabby_edge"]), f32(C["quiet_edge"])).astype(np.float32)
        return dict(Tc=Tc, isg=isg, bmask=bmask, Tl=Tl, terr=terr, edge=edge)

    t1 = time.time()
    ev1 = make_events(SEED)
    PAN = {m: run_panel(ev1, m) for m in ("left", "right")}
    FLD = {"left": panel_fields(PAN["left"], u0), "right": panel_fields(PAN["right"], UCAP_R)}
    inw = ev1["need"].astype(bool)
    gdis = ev1["g"].astype(bool)
    if not (ev1["t"][inw].min() >= T_BEG):
        raise ValueError(
            "Launch precedes animation start",
            "a potential civilization arises in the frame before the clock starts",
        )
    if not (not np.any(PAN["right"]["Lu"] > UCAP_R)):
        raise ValueError("Late launch in the right panel", "a launch after the split time on the right")

    def grabby_hit_time(m, x, y):
        """cosmic time at which grabby territory first touches a dot centred at (x, y); inf if it never does"""
        pan = PAN[m]
        v = MODEL["v"]
        best = np.full(len(x), np.inf)
        bestg = np.zeros(len(x), bool)
        for i0 in range(0, len(x), 8192):  # blocks of civilisations keep the arrays small
            si = slice(i0, i0 + 8192)
            for j0 in range(0, pan["nL"], 256):
                sl = slice(j0, j0 + 256)
                T = (
                    pan["Lu"][None, sl]
                    + np.hypot(x[si, None] - pan["Lx"][None, sl], y[si, None] - pan["Ly"][None, sl]) / v
                )
                k = np.argmin(T, axis=1)
                Tm = T[np.arange(len(T)), k]
                upd = Tm < best[si]
                best[si][upd] = Tm[upd]
                bestg[si][upd] = pan["Lg"][sl][k[upd]]
        u_hit = best - (DOT_R + 0.8) / S1 / v  # the front reaches the dot's edge slightly before its centre
        hit = bestg & (u_hit <= u0)
        return np.where(hit, np.interp(np.clip(u_hit, 0, u0), ug, tg), np.inf)

    def panel_events(m):
        st = PAN[m]["status"]
        kind = np.full(ev1["n"], -1)
        kind[(~gdis) & ((st == 0) | (st == 3))] = (
            0  # civilisation without a grabby disposition (every one drawn)
        )
        kind[(~gdis) & (st == 1)] = 1  # quiet launch
        kind[gdis & (st == 1)] = 2  # grabby launch
        kind[gdis & (st == 0)] = 3  # grabby-disposed, launch prevented inside quiet territory
        sel = inw & (kind >= 0)
        return dict(
            px=(ev1["x"][sel] + W1 / 2) * S1,
            py=(ev1["y"][sel] + W1 / 2) * S1,
            t=ev1["t"][sel],
            kind=kind[sel],
            tkill=grabby_hit_time(m, ev1["x"][sel], ev1["y"][sel]),
        )

    EVP = {m: panel_events(m) for m in ("left", "right")}
    # accounting of grabby-disposed potential civilisations in the window (the same set in both panels)
    GD_T = np.sort(ev1["t"][inw & gdis])
    NEVER_T = {m: np.sort(ev1["t"][inw & gdis & (PAN[m]["status"] == 2)]) for m in ("left", "right")}
    for m in ("left", "right"):
        k = EVP[m]["kind"]
        n2, n3, nn = int((k == 2).sum()), int((k == 3).sum()), len(NEVER_T[m])
        if not (n2 + n3 + nn == len(GD_T)):
            raise ValueError("Incomplete event partition", (m, n2, n3, nn, len(GD_T)))
        print(
            f"{m}: grabby-disposed in window {len(GD_T)} = launched {n2} + prevented {n3} + never arose {nn}; quiet launches {int((k == 1).sum())}; "
            f"empty skies today {100 * np.mean(FLD[m]['Tl'] > u0):.2f}% of window; grabby territory {100 * np.mean((FLD[m]['Tc'] <= u0) & (FLD[m]['isg'] > 0)):.2f}%"
        )
    print(f"simulation and fields in {time.time() - t1:.0f}s")

    def render_panel(m, t):
        f = FLD[m]
        e = EVP[m]
        u = float(eta_of_t(t)) - U5
        dc = (1.0 / S1) / MODEL["v"]
        dl = 1.0 / S1
        ac = np.clip((u - f["Tc"]) / dc + 0.5, 0, 1)
        img = f32(C["bg"]) + (f["terr"] - f32(C["bg"])) * ac[..., None]
        af = np.clip(1.0 - np.abs(u - f["Tc"]) / (1.4 * dc), 0, 1) * 0.9
        img += (f["edge"] - img) * af[..., None]
        img += (255.0 - img) * (f["bmask"] * ac)[..., None]
        notg = 1.0 - ac * f["isg"]
        al = np.clip((u - f["Tl"]) / dl + 0.5, 0, 1) * notg
        # light from grabby expansion: a stronger tint where it lies over quiet territory, and a clear leading edge
        img += (f32(C["grabby"]) - img) * ((0.36 + 0.17 * ac * (1.0 - f["isg"])) * al)[..., None]
        aln = np.clip(1.25 - np.abs(u - f["Tl"]) / (1.6 * dl), 0, 1) * notg
        img += (f32(C["light"]) - img) * aln[..., None]
        age = t - e["t"]
        # a civilisation's dot is removed the moment grabby territory reaches it
        vis = (e["kind"] == 0) & (age >= 0) & (age < LIFE) & (t < e["tkill"])
        if vis.any():
            mask = np.zeros((P1, P1), np.uint8)
            a = np.minimum(1.0, age[vis] / 0.02) * np.clip((LIFE - age[vis]) / (0.4 * LIFE), 0, 1)
            for x, y, aa in zip(e["px"][vis], e["py"][vis], a, strict=True):
                cv2.circle(
                    mask,
                    (int(round(x * 8)), int(round(y * 8))),
                    int(round(DOT_R * 8)),
                    int(255 * aa),
                    -1,
                    cv2.LINE_AA,
                    3,
                )
            img += (f32(C["dot"]) - img) * (mask.astype(np.float32) / 255.0)[..., None]
        out = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
        # every marker of a kind has one fixed size
        for kind, col, r0 in ((1, C["quiet_edge"], 4.2), (2, C["grabby_edge"], 5.6)):
            sel = (e["kind"] == kind) & (age >= 0)
            for x, y in zip(e["px"][sel], e["py"][sel], strict=True):
                c_ = (int(round(x * 8)), int(round(y * 8)))
                cv2.circle(out, c_, int(round((r0 + 1.7) * 8)), C["white"], -1, cv2.LINE_AA, 3)
                cv2.circle(out, c_, int(round(r0 * 8)), col, -1, cv2.LINE_AA, 3)
        selp = (e["kind"] == 3) & (age >= 0)
        for x, y in zip(e["px"][selp], e["py"][selp], strict=True):
            c_ = (int(round(x * 8)), int(round(y * 8)))
            cv2.circle(out, c_, int(round((5.6 + 1.8) * 8)), C["white"], -1, cv2.LINE_AA, 3)
            cv2.circle(out, c_, int(round(5.6 * 8)), C["grabby_edge"], 2, cv2.LINE_AA, 3)
        return out, dict(
            total=int(np.searchsorted(GD_T, t, side="right")),
            launched=int(((e["kind"] == 2) & (age >= 0)).sum()),
            prevented=int(selp.sum()),
            never=int(np.searchsorted(NEVER_T[m], t, side="right")),
            empty=float(np.mean(f["Tl"] > u)),
        )

    LEG_X = 836
    TITLE_L = "99.9% non-expansionists, 0.1% grabby"
    TITLE_R = "99.9% quiet expansionists, 0.1% grabby"

    def make_base():
        arr = np.full((FH, FW, 3), C["bg"], np.uint8)
        items = []
        y = 356
        for key in ("quiet", "grabby", "wash", "civ", "qlaunch", "glaunch", "prev"):
            cx, cy = LEG_X + 18, y + 16
            if key in ("quiet", "grabby"):
                cv2.rectangle(arr, (LEG_X, y + 2), (LEG_X + 36, y + 30), C[key], -1)
                cv2.rectangle(arr, (LEG_X, y + 2), (LEG_X + 36, y + 30), C[key + "_edge"], 2)
            elif key == "wash":
                cv2.rectangle(
                    arr,
                    (LEG_X, y + 2),
                    (LEG_X + 36, y + 30),
                    tuple(
                        int(round(0.64 * b + 0.36 * g_)) for b, g_ in zip(C["bg"], C["grabby"], strict=True)
                    ),
                    -1,
                )
                cv2.line(arr, (LEG_X, y + 2), (LEG_X, y + 30), C["light"], 3)
            elif key == "civ":
                cv2.circle(arr, (cx * 8, cy * 8), int(2.6 * 8), C["dot"], -1, cv2.LINE_AA, 3)
            elif key == "qlaunch":
                cv2.circle(arr, (cx * 8, cy * 8), int(7.2 * 8), C["quiet"], -1, cv2.LINE_AA, 3)
                cv2.circle(arr, (cx * 8, cy * 8), int(6.2 * 8), C["white"], -1, cv2.LINE_AA, 3)
                cv2.circle(arr, (cx * 8, cy * 8), int(4.6 * 8), C["quiet_edge"], -1, cv2.LINE_AA, 3)
            elif key == "glaunch":
                cv2.circle(arr, (cx * 8, cy * 8), int(8.6 * 8), C["grabby"], -1, cv2.LINE_AA, 3)
                cv2.circle(arr, (cx * 8, cy * 8), int(7.4 * 8), C["white"], -1, cv2.LINE_AA, 3)
                cv2.circle(arr, (cx * 8, cy * 8), int(5.8 * 8), C["grabby_edge"], -1, cv2.LINE_AA, 3)
            else:
                cv2.circle(arr, (cx * 8, cy * 8), int(6.2 * 8), C["grabby_edge"], 2, cv2.LINE_AA, 3)
            items.append((key, y))
            y += 66
        for x0 in (PX_L, PX_R):
            cv2.rectangle(arr, (x0 - 2, PY - 2), (x0 + P1 + 1, PY + P1 + 1), C["frame"], 2)
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        d.text(
            (PX_L, 12),
            "Same potential civilizations, two ways to be 99.9% non-grabby",
            font=F(44, "SemiBold"),
            fill=C["ink"],
        )
        for x0, s in ((PX_L, TITLE_L), (PX_R, TITLE_R)):
            if not (d.textlength(s, font=F(34, "SemiBold")) <= P1):
                raise ValueError("Caption exceeds the panel width")
            d.text((x0, 84), s, font=F(34, "SemiBold"), fill=C["ink"])
        lab = dict(
            quiet=["Quiet territory"],
            grabby=["Grabby territory"],
            wash=["Grabby expansion", "is visible here"],
            civ=["Civilizations", "as they arise"],
            qlaunch=["Quiet launch"],
            glaunch=["Grabby launch"],
            prev=["Grabby launch", "prevented"],
        )
        for key, y in items:
            for k, s in enumerate(lab[key]):
                d.text(
                    (LEG_X + 52, y + (1 if len(lab[key]) == 1 else -13) + 28 * k),
                    s,
                    font=F(25),
                    fill=C["ink2"],
                )
        d.text((960, 158), "Cosmic time", font=F(26), fill=C["ink2"], anchor="ma")
        d.text((960, 268), "billion years", font=F(26), fill=C["ink2"], anchor="ma")
        return np.asarray(im).copy()

    BASE = make_base()
    AVG_L = sig(100 * TOY["left"])  # per cent, two significant figures
    AVG_R = sig(100 * TOY["right"])
    RATIO = sig(TOY["ratio"])
    CAP = dict(
        intro="Both panels have the same potential civilizations, at the same places and times. One in 1,000 has a grabby disposition.",
        end1=f"Averaged over many runs of this 2D model, empty skies cover {AVG_L:g}% of space on the left and {AVG_R:g}% on the right.",
        end2=f"The quiet-expansion scenario therefore has about {RATIO:,.0f} times as many observers who see empty skies.",
    )
    print(CAP["end1"])
    print(CAP["end2"], f"| check: {AVG_R:g} / {AVG_L:g} = {AVG_R / AVG_L:,.0f}")

    def fit_font(d, s, size, weight, maxw):
        while d.textlength(s, font=F(size, weight)) > maxw:
            size -= 1
        return F(size, weight)

    def frame(t, end_alpha=0.0):
        fr = BASE.copy()
        L, cl = render_panel("left", t)
        R, cr = render_panel("right", t)
        fr[PY : PY + P1, PX_L : PX_L + P1] = L
        fr[PY : PY + P1, PX_R : PX_R + P1] = R
        im = Image.fromarray(fr)
        d = ImageDraw.Draw(im)
        d.text((960, 186), f"{t:.1f}", font=F(72, "SemiBold"), fill=C["ink"], anchor="ma")
        y1, y2 = PY + P1 + 12, PY + P1 + 52
        sl = f"Grabby-disposed: {cl['total']}  ·  launched: {cl['launched']}  ·  never arose: {cl['never']}"
        sr = f"Grabby-disposed: {cr['total']}  ·  launched: {cr['launched']}  ·  prevented: {cr['prevented']}"
        wide = "Grabby-disposed: 888  ·  launched: 888  ·  never arose: 888"
        if len(NEVER_T["right"]):
            sr += f"  ·  never arose: {cr['never']}"
            wide = "Grabby-disposed: 888  ·  launched: 8  ·  prevented: 888  ·  never arose: 8"
        fnt = fit_font(d, wide, 29, "Regular", P1)
        d.text((PX_L, y1), sl, font=fnt, fill=C["ink2"])
        d.text((PX_R, y1), sr, font=fnt, fill=C["ink2"])
        for x0, c_ in ((PX_L, cl), (PX_R, cr)):
            pct = 100 * c_["empty"]
            s = f"{pct:.0f}%" if pct >= 0.5 or pct == 0 else "<1%"
            d.text((x0, y2), "Empty skies: ", font=F(36, "SemiBold"), fill=C["ink"])
            w = d.textlength("Empty skies: ", font=F(36, "SemiBold"))
            d.text((x0 + w, y2), s, font=F(36, "Bold"), fill=C["ink"])
            w += d.textlength(s, font=F(36, "Bold"))
            d.text((x0 + w, y2 + 7), "  of space", font=F(28), fill=C["ink2"])
        # one caption throughout the run; at the end it fades out completely before the two closing lines fade in
        a_out = float(np.clip(1 - 2 * end_alpha, 0, 1))
        a_in = float(np.clip(2 * end_alpha - 1, 0, 1))
        if a_out > 0:
            d.text((960, 1022), CAP["intro"], font=F(28), fill=mix(C["ink2"], a_out), anchor="ma")
        if a_in > 0:
            d.text((960, 1003), CAP["end1"], font=F(29, "Medium"), fill=mix(C["ink"], a_in), anchor="ma")
            d.text((960, 1040), CAP["end2"], font=F(29, "Medium"), fill=mix(C["ink"], a_in), anchor="ma")
        return np.asarray(im)

    def end_frames():
        last = None
        for k in range(N_END):
            if last is None or k < N_FADE:
                last = frame(t0, end_alpha=min(1.0, (k + 1) / N_FADE))
            yield last

    if mode == "test":
        # check: at no frame may a visible dot overlap grabby territory
        for m in ("left", "right"):
            f, e = FLD[m], EVP[m]
            worst = 0
            ix = np.clip(e["px"].astype(int), 0, P1 - 1)
            iy = np.clip(e["py"].astype(int), 0, P1 - 1)
            for k in range(N_RUN + 1):
                t = min(T_BEG + k * GYR_PER_FRAME, t0)
                u = float(eta_of_t(t)) - U5
                age = t - e["t"]
                vis = (e["kind"] == 0) & (age >= 0) & (age < LIFE) & (t < e["tkill"])
                worst = max(worst, int((vis & (f["isg"][iy, ix] > 0) & (f["Tc"][iy, ix] <= u)).sum()))
            print(f"{m}: most dots inside grabby territory in any frame: {worst}")
        tg_ = EVP["right"]["t"][EVP["right"]["kind"] == 2]
        tmid = float(tg_.min() + 1.2) if len(tg_) else 10.0
        for k, (tt_, kw) in enumerate([(tmid, {}), (11.8, {}), (t0, dict(end_alpha=1.0))]):
            Image.fromarray(frame(tt_, **kw)).save(SCN / f"same_universe_test_{k}.png")
        print(f"test frames written (first at {tmid:.1f} Gyr)")
    elif mode == "render":
        t1 = time.time()
        intro = frame(T_BEG)
        nA = encode((intro for _ in range(N_INTRO)), SCN / "same_universe_intro.mp4")
        nB = encode(
            (frame(min(T_BEG + (k + 1) * GYR_PER_FRAME, t0)) for k in range(N_RUN)),
            SCN / "same_universe_run.mp4",
        )

        nC = encode(end_frames(), SCN / "same_universe_end.mp4")
        concat(
            [SCN / "same_universe_intro.mp4", SCN / "same_universe_run.mp4", SCN / "same_universe_end.mp4"],
            MOVIE,
        )
        print(
            f"{MOVIE.stem}: {nA}+{nB}+{nC} frames = {(nA + nB + nC) / FPS:.1f}s, rendered in {time.time() - t1:.0f}s, {os.path.getsize(MOVIE) / 1e6:.1f} MB"
        )
        print(stills(MOVIE, [1.0, 10.5, 18.0, 35.0], "same_universe"))
    elif mode == "end":
        # only the closing scene is drawn again; the other two scene files are joined as they are
        nC = encode(end_frames(), SCN / "same_universe_end.mp4")
        concat(
            [SCN / "same_universe_intro.mp4", SCN / "same_universe_run.mp4", SCN / "same_universe_end.mp4"],
            MOVIE,
        )
        print(
            f"{MOVIE.stem}: closing scene {nC} frames; expected total {(N_INTRO + N_RUN + N_END) / FPS:.2f}s, {os.path.getsize(MOVIE) / 1e6:.1f} MB"
        )


if __name__ == "__main__":
    main()
