"""Sweep video: the same 3D universe as the emergence rate rises (slice through the territories today, plus charts).
Usage: python3 emergence_rate.py test | intro | sweep <first> <last> <tag> | end | concat <tag> [<tag> ...]
The sweep has N_HEAD re-timed opening frames followed by frames at the first render's timing from lmu 4.7 on."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the emergence-rate illustration.")
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("test", "intro", "end"):
        modes.add_parser(name)
    sweep = modes.add_parser("sweep")
    sweep.add_argument("start", type=int)
    sweep.add_argument("stop", type=int)
    sweep.add_argument("tag")
    modes.add_parser("concat").add_argument("tags", nargs="+")
    args = parser.parse_args(argv)
    mode = args.mode
    if mode == "sweep" and not 0 <= args.start < args.stop:
        parser.error("sweep requires 0 <= start < stop")
    import ctypes
    import os
    import time

    import cv2
    import matplotlib
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.integrate import cumulative_trapezoid

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    from simcore import (
        C,
        F,
        FH,
        font_path,
        prepare_render,
        FPS,
        FW,
        MU_PER_A,
        OUT,
        SCN,
        T_START,
        TT,
        WORK,
        bp,
        build,
        concat,
        cptr,
        dp,
        encode,
        fp,
        ip,
        kjma,
        launch_stats,
        mix,
        sig,
        tg,
        u0,
        ug,
    )

    prepare_render(needs_ffmpeg=mode != "test")
    MOVIE = OUT / "Turning up the emergence rate.mp4"
    MODEL = dict(v=0.5, W=24.0, P=860, SS=2)
    MU_A = MU_PER_A[3]

    # ---------- simulation library ----------
    _l3 = build("sim3d")
    D, c_int = ctypes.c_double, ctypes.c_int
    _l3.sim3d.argtypes = [c_int, fp, fp, fp, dp, D, D, D, D, D, c_int, c_int, c_int, ip, ip, c_int, ip]
    _l3.sim3d.restype = c_int
    _l3.raster.argtypes = [c_int, ip, fp, fp, fp, dp, D, D, D, c_int, D, fp, ip]
    _l3.raster.restype = c_int
    _l3.colorize.argtypes = [c_int, ip, bp, bp, bp]
    _l3.colorize.restype = None

    # ---------- fixed set of would-be launch sites for the whole sweep ----------
    G3 = kjma(3, MODEL["v"])
    Hg = (tg - T_START) ** 6 / (6 * TT**5)
    THR, CM = 20.0, 2.2

    def fill_info(A):
        AG = A * G3
        i = len(tg) - 1 if AG[-1] <= THR else int(np.searchsorted(AG, THR))
        return A * Hg[i], float(ug[i])

    LT = np.linspace(-1.6, 10.1, 1600)
    _fi = np.array([fill_info(10**log_mu / MU_A) for log_mu in LT])
    SC, UF = _fi[:, 0], _fi[:, 1]
    S_MAX = fill_info(10**10 / MU_A)[0] * 1.001
    rng = np.random.default_rng(2026)
    edges = np.concatenate([[0.0], np.geomspace(SC[0] * 0.5, S_MAX, 110)])
    xs_, ys_, zs_, ss_ = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        M = CM * MODEL["v"] * float(np.interp(a, SC, UF))
        hx = MODEL["W"] / 2 + M
        n = rng.poisson((2 * hx) ** 2 * (2 * M) * (b - a))
        xs_.append(((rng.random(n) * 2 - 1) * hx).astype(np.float32))
        ys_.append(((rng.random(n) * 2 - 1) * hx).astype(np.float32))
        zs_.append(((rng.random(n) * 2 - 1) * M).astype(np.float32))
        ss_.append(a + (b - a) * rng.random(n))
    PS = np.concatenate(ss_)
    o = np.argsort(PS)
    PS = PS[o]
    PXs = np.ascontiguousarray(np.concatenate(xs_)[o])
    PYs = np.ascontiguousarray(np.concatenate(ys_)[o])
    PZs = np.ascontiguousarray(np.concatenate(zs_)[o])
    PR = np.sqrt(PXs.astype(np.float64) ** 2 + PYs.astype(np.float64) ** 2 + PZs.astype(np.float64) ** 2)
    PREQ = (
        np.maximum(np.abs(PZs), np.maximum(np.abs(PXs), np.abs(PYs)) - MODEL["W"] / 2) / (CM * MODEL["v"])
    ).astype(np.float32)

    NPX = MODEL["P"] * MODEL["SS"]
    _Tb = np.zeros(NPX * NPX, np.float32)
    _own = np.zeros(NPX * NPX, np.int32)
    _rgb = np.zeros(NPX * NPX * 3, np.uint8)
    MAXCELL = 7_500_000
    _head = np.zeros(MAXCELL, np.int32)
    _nxt = np.zeros(len(PS), np.int32)
    MAXL = 1_500_000
    _Lidx = np.zeros(MAXL, np.int32)
    PALE, PALE_EDGE = (228, 233, 239), (176, 186, 198)
    PAL = (
        np.array([C["bg"], C["quiet"], PALE, (255, 255, 255), C["quiet_edge"], PALE_EDGE], np.uint8)
        .ravel()
        .copy()
    )
    _TAU = tg - T_START
    LMU_F = np.linspace(-1.6, 10.1, 1171)
    _ls = [launch_stats(10**log_mu) for log_mu in LMU_F]
    K_F = np.array([s_["K"] for s_ in _ls])
    NL_F = np.array([s_["n_launch"] for s_ in _ls])

    def sim_frame(lmu):
        A = 10**lmu / MU_A
        s_cut, uF = fill_info(A)
        n0 = int(np.searchsorted(PS, s_cut))
        keep = np.flatnonzero(PREQ[:n0] <= uF)
        x = PXs[keep]
        y = PYs[keep]
        z = PZs[keep]
        n = len(keep)
        u = np.interp((6 * TT**5 * PS[keep] / A) ** (1 / 6), _TAU, ug)
        M = CM * MODEL["v"] * uF
        hx = MODEL["W"] / 2 + M
        dens = float(np.interp(lmu, LMU_F, NL_F))
        g = float(
            np.clip(1.25 * dens ** (-1 / 3), ((2 * hx) ** 2 * 2 * M / (MAXCELL * 0.95)) ** (1 / 3), 8.0)
        )
        nx = int(np.ceil(2 * hx / g)) + 1
        nz = int(np.ceil(2 * M / g)) + 1
        if not (nx * nx * nz <= MAXCELL):
            raise ValueError("Spatial grid exceeds native capacity")
        nL = _l3.sim3d(
            n,
            cptr(x, fp),
            cptr(y, fp),
            cptr(z, fp),
            cptr(u, dp),
            MODEL["v"],
            -hx,
            -hx,
            -M,
            g,
            nx,
            nx,
            nz,
            cptr(_head, ip),
            cptr(_nxt, ip),
            MAXL,
            cptr(_Lidx, ip),
        )
        if nL < 0:
            raise RuntimeError("Too many launches for the simulation buffer")
        L = _Lidx[:nL]
        flag = np.ascontiguousarray((PR[keep[L]] <= u0 - u[L]).astype(np.uint8))
        status = _l3.raster(
            nL,
            cptr(_Lidx, ip),
            cptr(x, fp),
            cptr(y, fp),
            cptr(z, fp),
            cptr(u, dp),
            MODEL["v"],
            min(uF, u0),
            u0,
            NPX,
            MODEL["W"],
            cptr(_Tb, fp),
            cptr(_own, ip),
        )
        if status:
            raise ValueError("Invalid raster dimensions, speed or launch data")
        _l3.colorize(NPX, cptr(_own, ip), cptr(flag, bp), cptr(PAL, bp), cptr(_rgb, bp))
        return cv2.resize(_rgb.reshape(NPX, NPX, 3), (MODEL["P"], MODEL["P"]), interpolation=cv2.INTER_AREA)

    # ---------- chart data: K and relative SIA weights ----------
    LMU_MC = np.round(np.arange(-1, 6.0001, 0.25), 2)
    with np.load(WORK / "coneK_3d_v05.npz") as _npz:
        KS = {float(log_mu): _npz[f"lmu_{log_mu:+.2f}"].astype(float) for log_mu in LMU_MC}
    FANO_HI = 2.7

    def LKF(log_mu):
        return float(np.interp(log_mu, LMU_F, np.log10(K_F)))

    def EqK(lmu, q):
        """share of potential observers with empty skies, E[q^K]"""
        if q <= 0:
            return float(np.exp(-(10.0**lmu)))
        lq = np.log(q)
        Kex = 10 ** LKF(lmu)
        if lmu <= 6.0 + 1e-9:
            lo = LMU_MC[LMU_MC <= lmu + 1e-9].max()
            hi = LMU_MC[LMU_MC >= lmu - 1e-9].min()

            def sf(log_mu):
                return np.log(
                    np.mean(np.exp(lq * (KS[float(log_mu)] - KS[float(log_mu)].mean())))
                )  # spread of K around its mean

            w = 0.0 if hi == lo else (lmu - lo) / (hi - lo)
            return float(np.exp((1 - w) * sf(lo) + w * sf(hi) + lq * Kex))
        return float(np.exp(lq * Kex + 0.5 * lq**2 * FANO_HI * Kex))

    QS = [0.0, 0.9, 0.99, 0.999, 0.9999, 0.99999]
    QLAB = ["q = 0", "90%", "99%", "99.9%", "99.99%", "99.999%"]
    QCOL = ["#D95A26", "#5B9BD8", "#3D85CE", "#2B6CB3", "#1D5290", "#12396A"]
    LC = np.linspace(-1, 10, 441)
    LK = np.interp(LC, LMU_F, np.log10(K_F))
    LW = {
        q: np.array([np.log10(max(np.e * 10.0**log_mu * EqK(log_mu, q), 1e-300)) for log_mu in LC])
        for q in QS
    }
    LENV = np.log10(np.e) + LC

    # ---------- chart layers ----------
    for w_ in ("Regular", "Medium", "SemiBold", "Bold"):
        fm.fontManager.addfont(font_path(w_))

    def hexc(c):
        return "#%02x%02x%02x" % tuple(c)

    CW, CH, DPI = 930, 770, 100

    def ptx(p):
        return p * 72 / DPI

    SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def sup(n):
        return "10" + str(int(n)).translate(SUP)

    AX1 = dict(rect=[0.105, 0.70, 0.875, 0.235], xl=(-1.0, 10.15), yl=(-1.2, 10.6))
    AX2 = dict(rect=[0.105, 0.115, 0.875, 0.47], xl=(-1.0, 10.15), yl=(-2.0, 11.0))

    def to_px(A_, lx, ly):
        r = A_["rect"]
        return (
            (r[0] + (lx - A_["xl"][0]) / (A_["xl"][1] - A_["xl"][0]) * r[2]) * CW,
            CH - (r[1] + (ly - A_["yl"][0]) / (A_["yl"][1] - A_["yl"][0]) * r[3]) * CH,
        )

    def ang(A_, slope):
        r = A_["rect"]
        return float(
            np.degrees(
                np.arctan2(
                    slope * r[3] * CH / (A_["yl"][1] - A_["yl"][0]), r[2] * CW / (A_["xl"][1] - A_["xl"][0])
                )
            )
        )

    def flank(q, ly):
        w = LW[q]
        i = int(np.argmax(w))
        return float(LC[i + int(np.argmax(w[i:] < ly))]) if w[i:].min() < ly else None

    LY_LAB = -1.2
    _fl = [-1.0] + [flank(q, LY_LAB) for q in QS]
    LABELS = [
        dict(
            ax=1,
            x=3.2,
            y=4.2,
            s="would-be launches (μ)",
            rot=ang(AX1, 1.0),
            ha="center",
            va="bottom",
            size=21,
            color="#5A5A56",
        ),
        dict(
            ax=1,
            x=5.9,
            y=1.2,
            s="actual launches (K)",
            rot=0,
            ha="left",
            va="center",
            size=21,
            color="#1D5290",
        ),
        dict(
            ax=1,
            x=7.45,
            y=0.5 * (7.45 + float(np.interp(7.45, LC, LK))) - 0.45,
            s="blocked by earlier expansionists",
            rot=ang(AX1, 0.68),
            ha="center",
            va="bottom",
            size=20,
            color="#6B6B6B",
        ),
        dict(
            ax=2,
            x=2.6,
            y=float(np.log10(np.e)) + 2.6 + 0.7,
            s="all quiet (q = 100%)",
            rot=ang(AX2, 1.0),
            ha="center",
            va="bottom",
            size=21,
            color="#5A5A56",
        ),
    ]
    for i_, q_ in enumerate(QS):
        lx_, ly_ = (0.5 * (_fl[i_] + _fl[i_ + 1]), LY_LAB) if _fl[i_ + 1] is not None else (8.9, 6.9)
        LABELS.append(
            dict(
                ax=2,
                x=lx_,
                y=ly_,
                s=QLAB[i_],
                rot=0,
                ha="center",
                va="center",
                size=21,
                color=QCOL[i_],
                weight="semibold",
                leader=(ly_ + 0.55, float(np.interp(lx_, LC, LW[q_])) - 0.25),
            )
        )

    def make_chart(mode):
        """mode: 'axes' (frame only), 'curves' (frame and curves), or an integer k (frame, curves and label k)"""
        ink, ink2, bg = hexc(C["ink"]), hexc(C["ink2"]), hexc(C["bg"])
        with plt.rc_context(
            {
                "font.family": "Inter",
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 1.3,
                "axes.edgecolor": ink2,
            }
        ):
            fig = plt.figure(figsize=(CW / DPI, CH / DPI), dpi=DPI, facecolor=bg)
            ax1 = fig.add_axes(AX1["rect"])
            ax2 = fig.add_axes(AX2["rect"])
            for ax, A_ in ((ax1, AX1), (ax2, AX2)):
                ax.set_facecolor(bg)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlim(10 ** A_["xl"][0], 10 ** A_["xl"][1])
                ax.set_ylim(10 ** A_["yl"][0], 10 ** A_["yl"][1])
                ax.set_xticks([10.0**k for k in range(0, 11, 2)])
                ax.set_xticklabels([sup(k) for k in range(0, 11, 2)])
                ax.set_yticks([1, 1e5, 1e10])
                ax.set_yticklabels(["1", sup(5), sup(10)])
                ax.minorticks_off()
                ax.tick_params(labelsize=ptx(21), length=5, width=1.3, colors=ink2, direction="out")
                ax.grid(True, which="major", color="#E7E7E2", lw=1.0)
                ax.set_axisbelow(True)
            ax1.tick_params(labelbottom=False)
            ax1.set_title(
                "Launches in our past light cone (expected numbers)",
                loc="left",
                fontsize=ptx(25),
                color=ink,
                pad=9,
            )
            ax2.set_title(
                "Observers who see empty skies, by quiet fraction q",
                loc="left",
                fontsize=ptx(25),
                color=ink,
                pad=9,
            )
            ax2.set_xlabel(
                "Would-be launches in our past light cone, μ", fontsize=ptx(23), color=ink2, labelpad=6
            )
            ax2.text(
                10**-0.75,
                10**9.9,
                "relative number: 1 = the all-grabby peak",
                fontsize=ptx(20),
                color=ink2,
                ha="left",
                va="center",
            )
            if mode != "axes":
                x = 10**LC
                ax1.fill_between(x, 10**LK, x, where=LC > 0.3, color="#EFEFEA", lw=0, zorder=1)
                ax1.plot(x, x, color="#6B6B6B", lw=2.4, ls=(0, (4, 2.5)), zorder=3)
                ax1.plot(x, 10**LK, color="#1D5290", lw=3.4, zorder=4, solid_capstyle="round")
                ax2.plot(x, 10**LENV, color="#6B6B6B", lw=2.4, ls=(0, (4, 2.5)), zorder=3)
                for i, q in enumerate(QS):
                    ax2.plot(
                        x,
                        10 ** np.maximum(LW[q], -30),
                        color=QCOL[i],
                        lw=3.4,
                        zorder=5 + i,
                        solid_capstyle="round",
                    )
            if isinstance(mode, int):
                L = LABELS[mode]
                ax = ax1 if L["ax"] == 1 else ax2
                if "leader" in L:
                    ax.plot(
                        [10 ** L["x"]] * 2,
                        [10 ** L["leader"][0], 10 ** L["leader"][1]],
                        color=L["color"],
                        lw=1.4,
                        zorder=4,
                    )
                ax.text(
                    10 ** L["x"],
                    10 ** L["y"],
                    L["s"],
                    rotation=L["rot"],
                    rotation_mode="anchor",
                    ha=L["ha"],
                    va=L["va"],
                    fontsize=ptx(L["size"]),
                    color=L["color"],
                    fontweight=L.get("weight", "normal"),
                    zorder=20,
                    bbox=dict(facecolor=bg, edgecolor="none", pad=1.5) if "leader" in L else None,
                )
            fig.canvas.draw()
            arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            plt.close(fig)
        return arr

    CH_AX = make_chart("axes")
    CH_CUR = make_chart("curves")
    X_LATE = to_px(AX2, 9.25, 0)[0]
    PATCH = []
    for k in range(len(LABELS)):
        Lk = make_chart(k)
        ys, xs = np.nonzero(np.any(Lk != CH_CUR, axis=2))
        x0, x1, y0, y1 = (
            max(xs.min() - 2, 0),
            min(xs.max() + 3, CW),
            max(ys.min() - 2, 0),
            min(ys.max() + 3, CH),
        )
        PATCH.append(
            dict(box=(x0, y0, x1, y1), img=Lk[y0:y1, x0:x1].astype(np.float32), trig=min(x1 + 4, X_LATE))
        )

    # ---------- layout ----------
    PX2, PY2, P2 = 40, 78, MODEL["P"]
    CX, CY = 955, 212
    SC2 = P2 / MODEL["W"]

    def make_base():
        arr = np.full((FH, FW, 3), C["bg"], np.uint8)
        cv2.rectangle(arr, (PX2 - 2, PY2 - 2), (PX2 + P2 + 1, PY2 + P2 + 1), C["frame"], 2)
        yc = PY2 + P2 + 12
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        x = PX2
        for fill, edge, lab in (
            (C["quiet"], C["quiet_edge"], "launched in our past light cone"),
            (PALE, PALE_EDGE, "launched outside it"),
            (C["bg"], C["frame"], "unclaimed"),
        ):
            d.rectangle([x, yc + 2, x + 34, yc + 28], fill=fill, outline=edge, width=2)
            d.text((x + 46, yc), lab, font=F(24), fill=C["ink2"])
            x += 46 + d.textlength(lab, font=F(24)) + 32
        if not (x - 32 < CX):
            raise ValueError("Caption extends beyond the panel", x)
        d.text((PX2, 10), "Turning up the emergence rate", font=F(44, "SemiBold"), fill=C["ink"])
        d.text((CX + 10, 102), "Would-be launches in our past light cone (μ)", font=F(29), fill=C["ink2"])
        d.text((CX + 10, 146), "Actual launches, which must all be quiet (K)", font=F(29), fill=C["ink2"])
        return np.asarray(im).copy()

    BASE = make_base()

    def fmt_mu(x):
        if x < 0.995:
            return f"{x:.2f}"
        if x < 9.95:
            return f"{x:.1f}"
        if x < 999.5:
            return f"{sig(x):.0f}"
        if x < 999500:
            return f"{sig(x):,.0f}"
        if x < 9.95e6:
            return f"{x / 1e6:.1f} million"
        if x < 999.5e6:
            return f"{sig(x / 1e6):.0f} million"
        if x < 9.95e9:
            return f"{x / 1e9:.1f} billion"
        return f"{sig(x / 1e9):.0f} billion"

    def fmt_K(x):
        if x < 9.95:
            return f"{x:.1f}" if x >= 0.995 else f"{x:.2f}"
        if x < 999.5:
            return f"{x:.0f}"
        return f"{sig(x, 3):,.0f}"

    C1 = -0.1  # the opening caption stays up while the first territories appear
    CAPS = [
        (
            C1,
            0.7,
            "Few civilizations: most of space is unclaimed, and nearly every would-be launch goes ahead.",
        ),
        (
            0.7,
            4.5,
            "Space fills up, and early expansionists block more and more of the later would-be launches.",
        ),
        (
            4.5,
            None,
            "Each tenfold rise in civilizations now multiplies the launches that must all be quiet by only 2 to 3.",
        ),
    ]
    CAP_INTRO = "Same universe in every frame, with civilizations made steadily more common: μ rises from 0.1 to 10 billion."
    CAP_END = [
        "At μ = 10 billion, only about 300,000 launches have to be quiet.",
        "With q = 99.999%, about 5% of potential observers still see empty skies, 1.3 billion times as many as at the all-grabby peak.",
    ]

    # sweep timing: slow through the first decades, where the picture changes most and the first two captions are read
    _lg = np.linspace(-1, 10, 11001)

    def _sched(slow, ramp_end, fast=2.4):
        """cumulative time (s) along lmu: `slow` seconds per decade up to lmu 0.7, easing to `fast` by `ramp_end`"""
        spd = slow + (fast - slow) * (
            0.5 - 0.5 * np.cos(np.pi * np.clip((_lg - 0.7) / (ramp_end - 0.7), 0, 1))
        )
        return cumulative_trapezoid(spd, _lg, initial=0.0)

    # tail: from lmu 4.7 on, the frames are those of the first render (4.0 s per decade easing to 2.4 by lmu 1.7), so scene files b and c stay valid
    _tc0 = _sched(4.0, 1.7)
    _n0 = int(round(_tc0[-1] * FPS))
    _old = np.interp((np.arange(_n0) + 1) / _n0 * _tc0[-1], _tc0, _lg)
    _old[-1] = 10.0
    K_TAIL = 516
    # head: a short opening hold, then 5.76 s per decade so that the two opening captions keep their reading time; 2.4 s per decade from lmu 1.2
    _tc = _sched(5.76, 1.2)
    _T_head = float(np.interp(_old[K_TAIL - 1], _lg, _tc))
    N_HEAD = int(round(_T_head * FPS))
    LMU_FRAMES = np.concatenate(
        [np.interp((np.arange(N_HEAD) + 1) / N_HEAD * _T_head, _tc, _lg), _old[K_TAIL:]]
    )
    if not (np.all(np.diff(LMU_FRAMES) > 0) and LMU_FRAMES[-1] == 10.0):
        raise ValueError("Incorrect abundance sweep")
    N_INTRO, N_SWEEP, N_END = 30, len(LMU_FRAMES), 246
    N_FADE = 26  # closing change of caption: 13 frames out, then 13 frames in
    FADE_S = 0.4  # captions fade over 0.4 s, one fully out before the next comes in
    _tf = np.concatenate([[0.0], (np.arange(N_SWEEP) + 1) / FPS])
    _lf = np.concatenate([[-1.0], LMU_FRAMES])

    def T_OF(log_mu):
        return float(np.interp(log_mu, _lf, _tf))  # time into the sweep at which lmu is reached

    def cap_alpha(lmu, lo, hi):
        t = T_OF(lmu)
        a = 1.0
        if lo is not None:
            a *= float(np.clip((t - T_OF(lo)) / FADE_S, 0, 1))
        if hi is not None:
            a *= float(np.clip((T_OF(hi) - t) / FADE_S, 0, 1))
        return a

    if not (cap_alpha(float(LMU_FRAMES[N_HEAD - 1]), 4.5, None) == 1.0):
        raise ValueError(
            "Final caption did not finish fading in"
        )  # the last caption is fully in before the reused frames begin
    _memo = {}

    def rgbh(h):
        return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))

    Y_AX = [
        int(to_px(AX1, 0, AX1["yl"][1])[1]),
        int(to_px(AX1, 0, AX1["yl"][0])[1]),
        int(to_px(AX2, 0, AX2["yl"][1])[1]),
        int(to_px(AX2, 0, AX2["yl"][0])[1]),
    ]

    def frame(lmu, intro=False, end_alpha=0.0, labels_full=0.0):
        fr = BASE.copy()
        if _memo.get("lmu") != lmu:
            _memo.update(lmu=lmu, img=sim_frame(lmu).copy())
        pic = np.ascontiguousarray(_memo["img"].copy())
        c0 = (int(P2 / 2 * 8), int(P2 / 2 * 8))
        cv2.circle(pic, c0, int(9.5 * 8), C["white"], -1, cv2.LINE_AA, 3)
        cv2.circle(pic, c0, int(6.5 * 8), (20, 20, 20), -1, cv2.LINE_AA, 3)
        bar = int(round(5 * SC2))
        cv2.line(pic, (24, P2 - 30), (24 + bar, P2 - 30), C["white"], 9, cv2.LINE_AA)
        cv2.line(pic, (24, P2 - 30), (24 + bar, P2 - 30), C["ink"], 4, cv2.LINE_AA)
        fr[PY2 : PY2 + P2, PX2 : PX2 + P2] = pic
        # chart: curves are revealed up to the current mu; each label fades in whole once the sweep line has passed it
        xi = int(round(to_px(AX2, lmu, 0)[0]))
        ch = CH_AX.copy()
        ch[:, : xi + 1] = CH_CUR[:, : xi + 1]
        for p in PATCH:
            a = max(float(np.clip((xi - p["trig"]) / 30.0, 0, 1)), labels_full)
            if a > 0:
                x0, y0, x1, y1 = p["box"]
                reg = ch[y0:y1, x0:x1].astype(np.float32)
                ch[y0:y1, x0:x1] = np.clip(reg + (p["img"] - reg) * a, 0, 255).astype(np.uint8)
        for ya, yb in ((Y_AX[0], Y_AX[1]), (Y_AX[2], Y_AX[3])):
            cv2.line(ch, (xi, ya), (xi, yb), (120, 120, 116), 2, cv2.LINE_AA)

        def dot(A_, ly, col, r=7.0):
            if A_["yl"][0] <= ly <= A_["yl"][1]:
                x_, y_ = to_px(A_, lmu, ly)
                c_ = (int(round(x_ * 8)), int(round(y_ * 8)))
                cv2.circle(ch, c_, int((r + 2.2) * 8), C["white"], -1, cv2.LINE_AA, 3)
                cv2.circle(ch, c_, int(r * 8), col, -1, cv2.LINE_AA, 3)

        dot(AX1, lmu, (107, 107, 107), 6.0)
        dot(AX1, float(np.interp(lmu, LC, LK)), rgbh("#1D5290"))
        for i, q in enumerate(QS):
            dot(AX2, float(np.interp(lmu, LC, LW[q])), rgbh(QCOL[i]))
        fr[CY : CY + CH, CX : CX + CW] = ch
        im = Image.fromarray(fr)
        d = ImageDraw.Draw(im)
        d.text(
            (PX2 + P2 / 2 + 14, PY2 + P2 / 2 - 40),
            "us",
            font=F(30, "Bold"),
            fill=C["ink"],
            stroke_width=4,
            stroke_fill=C["white"],
        )
        d.text(
            (PX2 + 24, PY2 + P2 - 70),
            "5 billion light-years",
            font=F(24, "Medium"),
            fill=C["ink"],
            stroke_width=4,
            stroke_fill=C["white"],
        )
        d.text(
            (PX2 + 18, PY2 + 14),
            "Slice through the 3D model, today",
            font=F(24, "Medium"),
            fill=C["ink"],
            stroke_width=4,
            stroke_fill=C["white"],
        )
        mu = 10**lmu
        Kv = 10 ** LKF(lmu)
        for y_, s_ in ((98, fmt_mu(mu)), (142, fmt_K(Kv))):
            d.text((CX + CW - 12, y_), s_, font=F(34, "SemiBold"), fill=C["ink"], anchor="ra")
        # at the end the running caption fades out completely before the two closing lines fade in
        a_out = float(np.clip(1 - 2 * end_alpha, 0, 1))
        a_in = float(np.clip(2 * end_alpha - 1, 0, 1))
        if a_out > 0:
            ai = 1.0 if intro else cap_alpha(lmu, None, C1)
            if ai > 0.02:
                d.text((960, 1026), CAP_INTRO, font=F(28), fill=mix(C["ink2"], ai * a_out), anchor="ma")
            if not intro:
                for lo, hi, s_ in CAPS:
                    a = cap_alpha(lmu, lo, hi) * a_out
                    if a > 0.02:
                        d.text((960, 1026), s_, font=F(28), fill=mix(C["ink2"], a), anchor="ma")
        if a_in > 0:
            d.text((960, 1004), CAP_END[0], font=F(29, "SemiBold"), fill=mix(C["ink"], a_in), anchor="ma")
            d.text((960, 1040), CAP_END[1], font=F(29, "SemiBold"), fill=mix(C["ink"], a_in), anchor="ma")
        return np.asarray(im)

    t1 = time.time()
    if mode == "test":
        print(
            f"points {len(PS):,}; sweep {N_SWEEP} frames = {N_SWEEP / FPS:.1f}s; total {(N_INTRO + N_SWEEP + N_END) / FPS:.1f}s"
        )
        print(
            "checks: K(1e10) = %.0f; share with empty skies at q=99.999%% = %.2f%%; weight = %.3g; weight(1e4, 99.9%%) = %.0f (post: 8,158)"
            % (
                10 ** LKF(10),
                100 * EqK(10, 0.99999),
                np.e * 1e10 * EqK(10, 0.99999),
                np.e * 1e4 * EqK(4, 0.999),
            )
        )
        print(
            f"  frames: intro {N_INTRO}, sweep {N_SWEEP} (re-timed head {N_HEAD} to lmu {LMU_FRAMES[N_HEAD - 1]:.3f}, then {N_SWEEP - N_HEAD} from lmu {LMU_FRAMES[N_HEAD]:.3f}), end {N_END}"
        )
        print(
            f"  step at the join: {LMU_FRAMES[N_HEAD - 1] - LMU_FRAMES[N_HEAD - 2]:.5f}, {LMU_FRAMES[N_HEAD] - LMU_FRAMES[N_HEAD - 1]:.5f}, {LMU_FRAMES[N_HEAD + 1] - LMU_FRAMES[N_HEAD]:.5f} decades per frame"
        )
        print(f"  intro caption on screen for {N_INTRO / FPS + T_OF(C1):.2f}s")
        for lo, hi, s_ in CAPS:
            print(
                f"  caption '{s_[:28]}...' on screen for {T_OF(10.0 if hi is None else hi) - T_OF(lo):.2f}s (from {N_INTRO / FPS + T_OF(lo):.2f}s)"
            )
        for log_mu in (-0.9, 0.0, 0.7, 1.2, 4.5):
            print(f"  lmu {log_mu:+.1f} reached at {N_INTRO / FPS + T_OF(log_mu):.2f}s")
        for k, (log_mu, kw) in enumerate(
            [
                (-0.6, {}),
                (0.3, {}),
                (10.0, dict(end_alpha=0.5, labels_full=0.5)),
                (10.0, dict(end_alpha=1.0, labels_full=1.0)),
            ]
        ):
            Image.fromarray(frame(log_mu, **kw)).save(SCN / f"emergence_rate_test_{k}.png")
        print(f"test frames written in {time.time() - t1:.0f}s")
    elif mode == "intro":
        f0 = frame(-1.0, intro=True)
        print("intro frames:", encode((f0 for _ in range(N_INTRO)), SCN / "emergence_rate_intro.mp4"))
    elif mode == "sweep":
        i0, i1, tag = args.start, min(args.stop, N_SWEEP), args.tag
        if i0 >= i1:
            parser.error(f"start must be below {N_SWEEP}")
        n = encode(
            (frame(float(LMU_FRAMES[k])) for k in range(i0, i1)), SCN / f"emergence_rate_sweep_{tag}.mp4"
        )
        print(f"sweep {tag}: frames {i0}..{i1 - 1} ({n}) in {time.time() - t1:.0f}s")
    elif mode == "end":

        def end_frames():
            last = None
            for k in range(N_END):
                if last is None or k < N_FADE:
                    a = min(1.0, (k + 1) / N_FADE)
                    last = frame(10.0, end_alpha=a, labels_full=a)
                yield last

        print("end frames:", encode(end_frames(), SCN / "emergence_rate_end.mp4"))
    elif mode == "concat":
        parts = (
            [SCN / "emergence_rate_intro.mp4"]
            + [SCN / f"emergence_rate_sweep_{t}.mp4" for t in args.tags]
            + [SCN / "emergence_rate_end.mp4"]
        )
        concat(parts, MOVIE)
        print(
            f"Turning up the emergence rate written: {os.path.getsize(MOVIE) / 1e6:.1f} MB; expected {(N_INTRO + N_SWEEP + N_END) / FPS:.1f}s"
        )


if __name__ == "__main__":
    main()
