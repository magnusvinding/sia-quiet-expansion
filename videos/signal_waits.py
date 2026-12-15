#!/usr/bin/env python3
"""
"Two rules for going loud" (Appendix B of "SIA favors quiet expansion").

What this script does
  1. Flat LCDM cosmology with the post's parameters (H0 = 67.4, matter 0.315, radiation 9.2e-5).
  2. A 2D toy version of the post's model: would-be launches arrive as a Poisson process with Hanson et al.'s
     shape from 5.0 Gyr, expand at 0.5c, and launch only outside territory that is already claimed. The launch
     rate is tuned so that the whole 59-Gly map is claimed by 5.8 Gyr.
  3. The wait, starting at 5.8 Gyr: the "heard from" radius is the comoving distance light has covered since
     then, the "reply received" radius is half of it, and the "could still reach the center" radius is the
     comoving distance that light leaving at that date can ever cover. The left panel goes loud when the first
     meets the third (16.8 Gyr), the right panel when the second meets the third (23.8 Gyr).
  4. Draws the 1920x1080, 30 fps frames, encodes them scene by scene with ffmpeg and joins the scenes.

Requirements
  Python 3.12 with numpy, scipy, opencv-python and Pillow; a C compiler and ffmpeg (with libx264) on the PATH;
  the Inter font as .otf files (Regular, Medium, SemiBold). If Inter is not in /usr/share/fonts/opentype/inter/,
  set the environment variable INTER_FONT_DIR to the folder that holds Inter-Regular.otf and the others.

Usage
  python3 signal_waits.py [output.mp4]
  Takes about two minutes on two cores. Scratch files go to the folder "scenes/signal_waits/".
"""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render two rules for going loud.")
    parser.add_argument("output", type=Path, nargs="?", help="optional MP4 output path")
    parser.add_argument("--test", action="store_true", help="write one preview PNG without encoding a video")
    args = parser.parse_args(argv)
    import os
    import time
    import ctypes
    import subprocess
    import numpy as np
    import cv2
    from scipy.integrate import cumulative_trapezoid
    from PIL import Image, ImageDraw

    from simcore import F, build, prepare_render, SCN, OUT as output_dir

    prepare_render(("Regular", "Medium", "SemiBold"))
    WORK = SCN / "signal_waits"
    WORK.mkdir(parents=True, exist_ok=True)
    OUT = args.output.resolve() if args.output else output_dir / "Two rules for going loud.mp4"
    if not args.test:
        OUT.parent.mkdir(parents=True, exist_ok=True)
    # ================= 1. cosmology: time in Gyr, comoving distance in Gly (c = 1) =================
    H0 = 67.4 / 977.79222
    Om, Orad = 0.315, 9.2e-5
    OL = 1 - Om - Orad
    a_ = np.logspace(-8, 4, 400001)
    E_ = np.sqrt(Orad / a_**4 + Om / a_**3 + OL)
    t = np.concatenate([[0], cumulative_trapezoid(1 / (a_ * H0 * E_), a_)]) + (a_[0] ** 2) / (
        2 * H0 * np.sqrt(Orad)
    )  # cosmic time
    eta = np.concatenate(
        [[0], cumulative_trapezoid(1 / (a_ * a_ * H0 * E_), a_)]
    )  # conformal time = comoving light distance
    eta_inf = eta[-1] + 1 / (a_[-1] * H0 * np.sqrt(OL))  # its limit in the far future
    t0 = float(np.interp(1.0, a_, t))  # today

    def eta_of_t(x):
        return np.interp(x, t, eta)

    def t_of_eta(x):
        return np.interp(x, eta, t)

    # ================= 2. the 2D toy model =================
    TS, TC, V = 5.0, 5.8, 0.5  # earliest launch date, claim date, expansion speed (the post's default)
    E0 = float(eta_of_t(TS))

    def erel(T):
        return eta_of_t(T) - E0

    LG, PAD = 29.5, 2.0
    HALF = LG + 0.7 + PAD  # map half-width in Gly; simulated half-width
    ETA_C = float(erel(TC))
    EMAX = ETA_C + 0.2
    lib = build("qsim")
    dp, fp, ip, bp = (
        ctypes.POINTER(c) for c in (ctypes.c_double, ctypes.c_float, ctypes.c_int, ctypes.c_ubyte)
    )

    def P_(a, T):
        return a.ctypes.data_as(T)

    lib.simulate.restype = ctypes.c_int
    lib.simulate.argtypes = [
        ctypes.c_int,
        dp,
        dp,
        dp,
        fp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        bp,
    ]
    lib.raster.restype = None
    lib.raster.argtypes = [ctypes.c_int, dp, dp, dp] + [ctypes.c_double] * 5 + [ctypes.c_int, fp, fp, ip]

    def raster(L, hw, n, emax, cx0=0.0, cy0=0.0):
        """first and second arrival time (conformal, from 5.0 Gyr) and first arrival's launch index on an n x n grid"""
        t1 = np.empty((n, n), np.float32)
        t2 = np.empty((n, n), np.float32)
        own = np.empty((n, n), np.int32)
        lib.raster(
            len(L[0]),
            P_(L[0], dp),
            P_(L[1], dp),
            P_(L[2], dp),
            V,
            emax,
            cx0 - hw,
            cy0 + hw,
            2 * hw / n,
            n,
            P_(t1, fp),
            P_(t2, fp),
            P_(own, ip),
        )
        return t1, t2, own

    def sample_launches():
        """Find the lowest rate that claims the map shortly before the claim date."""
        # Keep one set of would-be launches for all trial rates, then release it
        # before rendering. The Poisson rate follows Hanson et al.'s shape.
        rng = np.random.default_rng(20261212)
        T_END, A_MAX = 5.85, 5e8
        NC = rng.poisson(A_MAX * (2 * HALF) ** 2 * (T_END - TS) ** 6 / (6 * (t0 - TS) ** 5))
        ct = np.sort(TS + (T_END - TS) * rng.random(NC) ** (1 / 6))
        cx = rng.uniform(-HALF, HALF, NC)
        cy = rng.uniform(-HALF, HALF, NC)
        cu = rng.random(NC).astype(np.float32)
        ce = erel(ct).astype(np.float64)
        GCELL = V * float(erel(T_END)) * 1.001
        act = np.zeros(NC, np.uint8)

        def run(rate):
            """A site with a mark below rate/A_MAX launches if still unclaimed."""
            count = lib.simulate(
                NC, P_(cx, dp), P_(cy, dp), P_(ce, dp), P_(cu, fp), rate / A_MAX, V, HALF, GCELL, P_(act, bp)
            )
            if count < 0:
                raise MemoryError("Cannot allocate the launch simulation grid")
            k = act.astype(bool)
            return np.ascontiguousarray(cx[k]), np.ascontiguousarray(cy[k]), np.ascontiguousarray(ce[k])

        def claimed_by_target(rate):
            em = float(erel(TC - 0.02))
            return float(raster(run(rate), LG + 0.5, 3200, em)[0].max()) <= em

        assert claimed_by_target(A_MAX), "raise A_MAX"
        lo, hi = np.log(1.5e8), np.log(A_MAX)
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            if claimed_by_target(np.exp(mid)):
                hi = mid
            else:
                lo = mid
        rate = float(np.exp(hi))
        return rate, run(rate)

    tic = time.time()
    A, (Lx, Ly, Le) = sample_launches()
    # follow an early expansionist near the middle, and centre the map on it
    near = np.hypot(Lx, Ly) < 0.4
    FOC = int(np.flatnonzero(near)[np.argmin(Le[near])])
    Lx = np.ascontiguousarray(Lx - Lx[FOC])
    Ly = np.ascontiguousarray(Ly - Ly[FOC])
    L3 = (Lx, Ly, Le)
    LD = np.hypot(Lx, Ly)
    Lt = t_of_eta(Le + E0)
    NL = len(Lx)
    print(
        f"toy model: rate A = {A:.3g} per Gly^2 per Gyr, {NL:,} launches, {int(((np.abs(Lx) < LG) & (np.abs(Ly) < LG)).sum()):,} in the map ({time.time() - tic:.0f} s)",
        flush=True,
    )

    # ================= 3. drawing =================
    FW, FH, FPS = 1920, 1080, 30
    P, PX_L, PX_R, PY = 760, 40, 1120, 150
    SS = 2
    NP = P * SS
    S = P / (2 * LG)
    HWA = 1.5
    SA = P / (2 * HWA)
    BG, INK, INK2, FRAME, WHITE = (
        (252, 252, 252),
        (30, 30, 30),
        (88, 88, 84),
        (196, 196, 186),
        (255, 255, 255),
    )
    QUIET, HEARD, REPLY, FADED, LOUD = (
        (181, 213, 241),
        (121, 173, 224),
        (52, 112, 184),
        (233, 235, 236),
        (242, 162, 125),
    )
    QEDGE, LINE_HEARD, LINE_REPLY, BLUE_TXT, LOUD_TXT = (
        (61, 133, 206),
        (28, 88, 160),
        (12, 48, 104),
        (28, 88, 160),
        (176, 66, 20),
    )

    def mix(c, a, bg=BG):
        return tuple(int(round(b + (x - b) * a)) for x, b in zip(c, bg))

    def clip01(x):
        return float(min(1.0, max(0.0, x)))

    AA = cv2.LINE_AA

    # ---- the wait: radii (Gly, today's distances), drawn for messages and arrivals at light speed ----
    def heard(T):
        return float(eta_of_t(T) - eta_of_t(TC))

    def reach(T):
        return float(eta_inf - eta_of_t(T))

    C0 = reach(TC)
    T1 = float(t_of_eta(eta_of_t(TC) + C0 / 2))
    T2 = float(t_of_eta(eta_of_t(TC) + 2 * C0 / 3))

    # ---- territories ----
    jit = np.random.default_rng(5).uniform(-1, 1, NL).astype(np.float32)

    def cellcols(base, amp):
        return np.clip(np.array(base, np.float32)[None, :] * (1 + amp * jit[:, None]), 0, 255)

    COL = dict(
        quiet=cellcols(QUIET, 0.06),
        heard=cellcols(HEARD, 0.06),
        reply=cellcols(REPLY, 0.06),
        faded=cellcols(FADED, 0.03),
        loud=cellcols(LOUD, 0.07),
    )
    WG_MAIN, ST_MAIN = 1.0, 0.35

    def grout(own, wg, st):
        e = np.zeros(own.shape, np.uint8)
        e[:, :-1] |= own[:, :-1] != own[:, 1:]
        e[:-1, :] |= own[:-1, :] != own[1:, :]
        if wg <= 1.0:
            return (e.astype(np.float32) * st)[..., None]
        return (np.clip(1 - cv2.distanceTransform(1 - e, cv2.DIST_L2, 3) / wg, 0, 1) * st)[..., None]

    t1m, t2m, ownm = raster(L3, LG, NP, EMAX)
    assert ownm.min() >= 0
    gm = grout(ownm, WG_MAIN, ST_MAIN)
    IMG = {k: np.clip(COL[k][ownm] * (1 - gm) + 255 * gm + 0.5, 0, 255).astype(np.uint8) for k in COL}
    LOUD1 = cv2.resize(IMG["loud"], (P, P), interpolation=cv2.INTER_AREA)
    QUIET1 = cv2.resize(IMG["quiet"], (P, P), interpolation=cv2.INTER_AREA)
    Dmap = np.ascontiguousarray(LD[ownm].astype(np.float32))
    del t1m, t2m, gm
    t1a, t2a, owna = raster(L3, HWA, NP, EMAX)
    PIXA = 2 * HWA / NP
    assert owna.min() >= 0
    ga = grout(owna, 3.0, 1.0)
    BASEA = np.clip(COL["quiet"][owna] * (1 - ga) + 255 * ga + 0.5, 0, 255).astype(np.uint8)
    del t2a, ga
    TW = float(t_of_eta(float(t1a.max()) + E0)) + 0.005  # the opening window is fully claimed

    def markers(pan, hw, en, alpha=1.0, pop=1e-9):
        sc = P / (2 * hw)
        tgt = pan if alpha >= 0.99 else pan.copy()
        if alpha > 0.01:
            for launch in np.flatnonzero((np.abs(Lx) < hw * 1.03) & (np.abs(Ly) < hw * 1.03) & (Le <= en)):
                if launch == FOC:
                    continue
                a = clip01((en - Le[launch]) / pop)
                c = (int(round((Lx[launch] + hw) * sc * 8)), int(round((hw - Ly[launch]) * sc * 8)))
                cv2.circle(tgt, c, int(6.4 * 8 * a), WHITE, -1, AA, 3)
                cv2.circle(tgt, c, int(4.6 * 8 * a), QEDGE, -1, AA, 3)
            if tgt is not pan:
                cv2.addWeighted(tgt, alpha, pan, 1 - alpha, 0, pan)
        if Le[FOC] <= en:
            a = clip01((en - Le[FOC]) / pop)
            c = (P * 4, P * 4)
            cv2.circle(pan, c, int(10 * 8 * a), WHITE, -1, AA, 3)
            cv2.circle(pan, c, int(6.5 * 8 * a), INK, -1, AA, 3)

    def growth_panel(T, pop):
        en = float(erel(T))
        age = (en - t1a) * (V / PIXA)
        cl = age >= 0
        img = BASEA.copy()
        img[cl & (age < 4.0)] = QEDGE
        img[~cl] = 255
        pan = np.ascontiguousarray(cv2.resize(img, (P, P), interpolation=cv2.INTER_AREA))
        markers(pan, HWA, en, 1.0, pop)
        return pan

    def zoom_panel(hw, T, ma=0.0):
        z = np.log(hw / HWA) / np.log(LG / HWA)
        t1z, _, ownz = raster(L3, hw, NP, EMAX)
        en = float(erel(T))
        g = grout(ownz, 3.0 + (WG_MAIN - 3.0) * z, 1.0 + (ST_MAIN - 1.0) * z)
        img = np.clip(COL["quiet"][ownz] * (1 - g) + 255 * g + 0.5, 0, 255).astype(np.uint8)
        img[t1z > en] = 255
        pan = np.ascontiguousarray(cv2.resize(img, (P, P), interpolation=cv2.INTER_AREA))
        markers(pan, hw, en, ma)
        return pan

    def compose_state(mode, Rh, Rr):
        dst = IMG["quiet"].copy()
        cv2.copyTo(IMG["heard"], cv2.compare(Dmap, float(Rh), cv2.CMP_LT), dst)
        if mode == "two":
            cv2.copyTo(IMG["reply"], cv2.compare(Dmap, float(Rh / 2), cv2.CMP_LT), dst)
        cv2.copyTo(IMG["faded"], cv2.compare(Dmap, float(Rr), cv2.CMP_GE), dst)
        return cv2.resize(dst, (P, P), interpolation=cv2.INTER_AREA)

    def ring(pan, r_px, color, th=3, dashed=False, alpha=1.0):
        if r_px < 2 or alpha <= 0.01:
            return
        tgt = pan if alpha >= 0.99 else pan.copy()
        c = (P * 4, P * 4)
        r = int(round(r_px * 8))
        if not dashed:
            cv2.circle(tgt, c, r, WHITE, th + 4, AA, 3)
            cv2.circle(tgt, c, r, color, th, AA, 3)
        else:
            for col, thick, frac in ((WHITE, th + 4, 0.66), (color, th, 0.58)):
                for k in range(64):
                    a0 = 360 * k / 64 - (frac - 0.58) * 180 / 64
                    cv2.ellipse(tgt, c, (r, r), 0, a0, a0 + 360 / 64 * frac, col, thick, AA, 3)
        if tgt is not pan:
            cv2.addWeighted(tgt, alpha, pan, 1 - alpha, 0, pan)

    DONE = dict(
        one="Heard from all who could still reach the center",
        two="Replies in from all who could still reach the center",
    )

    def main_panel(mode, T, k, a_dash=1.0):
        """k = frames since this panel's rule was met (-1 before that)"""
        Tf = T1 if mode == "one" else T2
        pills = []
        if k < 0:
            Rh, Rr = heard(T), reach(T)
            pan = compose_state(mode, Rh, Rr)
            if a_dash < 0.999:
                cv2.addWeighted(pan, a_dash, QUIET1, 1 - a_dash, 0, pan)
            a_h = 1.0 if mode == "one" else clip01(1 - (Rh - Rr) * S / 8)
            ring(pan, Rh * S, LINE_HEARD, 3, alpha=a_h)
            if mode == "two":
                ring(pan, Rh / 2 * S, LINE_REPLY, 3)
            ring(pan, Rr * S, INK, 3, dashed=True, alpha=a_dash)
            pills.append((P / 2, max(24, P / 2 - Rr * S - 26), "Could still reach the center", a_dash))
            pills.append((P / 2, P / 2 + Rh * S + 26, "Heard from", a_h * clip01((Rh * S - 40) / 12)))
            if mode == "two":
                pills.append(
                    (P / 2, P / 2 + Rh / 2 * S + 26, "Reply received", clip01((Rh / 2 * S - 72) / 12))
                )
        else:
            Rm = reach(Tf)
            aL = min(1.0, k / 18)
            if aL < 1:
                pan = compose_state(mode, heard(Tf), Rm)
                cv2.addWeighted(LOUD1, aL, pan, 1 - aL, 0, pan)
            else:
                pan = LOUD1.copy()
            aR = 1.0 if k < 84 else clip01(1 - (k - 84) / 15)
            aold = clip01(1 - k / 5)
            ytop = max(24, P / 2 - Rm * S - 26)
            ring(pan, Rm * S, LINE_HEARD if mode == "one" else LINE_REPLY, 3, alpha=aR)
            ring(pan, Rm * S, INK, 3, dashed=True, alpha=aR)
            pills += [
                (P / 2, ytop, "Could still reach the center", aold),
                (P / 2, P / 2 + Rm * S + 26, "Heard from" if mode == "one" else "Reply received", aold),
                (P / 2, ytop, DONE[mode], clip01((k - 5) / 7) * aR),
            ]
        cv2.circle(pan, (P * 4, P * 4), 10 * 8, WHITE, -1, AA, 3)
        cv2.circle(pan, (P * 4, P * 4), int(6.5 * 8), INK, -1, AA, 3)
        return pan, pills

    # ---- frame furniture ----
    LEG_X, SC_Y = 822, 712
    TL0, TL1, TLA, TLB, TLY = 40, 1880, 5.0, 28.0, 952

    def tlx(T):
        return TL0 + (T - TLA) / (TLB - TLA) * (TL1 - TL0)

    EVENTS = [
        (TC, "virtually all space claimed"),
        (t0, "today"),
        (T1, "left panel goes loud"),
        (T2, "right panel goes loud"),
    ]
    SCALE_TXT = {
        0.5: "500 million light-years",
        1: "1 billion light-years",
        2: "2 billion light-years",
        5: "5 billion light-years",
        10: "10 billion light-years",
    }
    SCALE_TXT = {k_: v_ + chr(10) + "(today" + chr(8217) + "s distances)" for k_, v_ in SCALE_TXT.items()}

    def scale_len(sc):
        return next((Lc for Lc in (10, 5, 2, 1) if Lc * sc <= 172), 0.5)

    TITLE = "Same universe, two rules for going loud"
    NOTE = ["Drawn for light speed.", "Lower constant speeds:", "smaller circles, same dates."]
    CAP_P1 = "Quiet expansionists set out and spread until their territories meet."
    CAP_P2 = f"By {TC:.1f} billion years, quiet territories cover virtually all space."
    CAP_W2 = "As space expands, fewer expansionists can still reach the one at the center."
    CAP_W1 = "All then start sending messages. We follow one; all the others face the same wait."
    CAP_R = f"On the right, waiting for replies takes {T2 - T1:.0f} billion years longer."
    CAP_E = "Under either rule, the quiet phase would still be ongoing today."

    def draw_scale_bar(arr, Lc, sc):
        x0, x1 = LEG_X * 8, int(round((LEG_X + Lc * sc) * 8))
        cv2.line(arr, (x0, SC_Y * 8), (x1, SC_Y * 8), INK2, 3, AA, 3)
        for x in (x0, x1):
            cv2.line(arr, (x, (SC_Y - 7) * 8), (x, (SC_Y + 7) * 8), INK2, 3, AA, 3)

    def two_tone(d, x, y, head, tail, fh, ft, c1, c2):
        d.text((x, y), head, font=fh, fill=c1, anchor="ls")
        d.text((x + d.textlength(head, font=fh), y), tail, font=ft, fill=c2, anchor="ls")

    LABEL_X = {}

    def chrome(kind):
        LSTEP = 60 if kind == "pro" else 54
        arr = np.full((FH, FW, 3), BG, np.uint8)
        for x0 in (PX_L, PX_R):
            cv2.rectangle(arr, (x0 - 2, PY - 2), (x0 + P + 1, PY + P + 1), FRAME, 2)
        cv2.line(arr, (TL0, TLY), (TL1, TLY), FRAME, 4, AA)
        if kind == "pro":
            items, y0 = (
                [("ql", ["Quiet launch"]), ("qt", ["Quiet territory"]), ("un", ["Unclaimed space"])],
                372,
            )
        else:
            items, y0 = (
                [
                    ("marker", ["The one we follow"]),
                    (QUIET, ["Not yet heard from"]),
                    (HEARD, ["Heard from"]),
                    (REPLY, ["Reply received"]),
                    (FADED, ["Out of reach"]),
                    (LOUD, ["Loud territory"]),
                ],
                336,
            )
        for i, (key, _) in enumerate(items):
            y = y0 + i * LSTEP
            c = ((LEG_X + 18) * 8, (y + 16) * 8)
            r0, r1 = (LEG_X, y + 2), (LEG_X + 36, y + 30)
            if key == "marker":
                cv2.circle(arr, c, 12 * 8, FRAME, -1, AA, 3)
                cv2.circle(arr, c, 10 * 8, WHITE, -1, AA, 3)
                cv2.circle(arr, c, int(6.5 * 8), INK, -1, AA, 3)
            elif key == "ql":
                cv2.circle(arr, c, int(7.6 * 8), QUIET, -1, AA, 3)
                cv2.circle(arr, c, int(6.4 * 8), WHITE, -1, AA, 3)
                cv2.circle(arr, c, int(4.6 * 8), QEDGE, -1, AA, 3)
            elif key == "qt":
                cv2.rectangle(arr, r0, r1, QUIET, -1)
                cv2.rectangle(arr, r0, r1, QEDGE, 2)
            elif key == "un":
                cv2.rectangle(arr, r0, r1, WHITE, -1)
                cv2.rectangle(arr, r0, r1, FRAME, 1)
            else:
                cv2.rectangle(arr, r0, r1, key, -1)
                if key == FADED:
                    cv2.rectangle(arr, r0, r1, FRAME, 1)
        if kind == "main":
            draw_scale_bar(arr, 10, S)
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        d.text((PX_L, 12), TITLE, font=F(44, "SemiBold"), fill=INK)
        if kind == "main":
            two_tone(
                d, PX_L, 120, "Wait to hear from everyone", "   one-way", F(34, "SemiBold"), F(26), INK, INK2
            )
            two_tone(
                d, PX_R, 120, "Wait for everyone’s reply", "   two-way", F(34, "SemiBold"), F(26), INK, INK2
            )
            d.text((LEG_X, SC_Y + 12), SCALE_TXT[10], font=F(23), fill=INK2)
            for k, s in enumerate(NOTE):
                d.text((LEG_X, SC_Y + 90 + 27 * k), s, font=F(21), fill=INK2)
        d.text((960, 158), "Cosmic time", font=F(26), fill=INK2, anchor="ma")
        d.text((960, 272), "billion years", font=F(26), fill=INK2, anchor="ma")
        for i, (key, lines) in enumerate(items):
            for k, s in enumerate(lines):
                d.text(
                    (LEG_X + 50, y0 + i * LSTEP + (1 if len(lines) == 1 else -13) + 28 * k),
                    s,
                    font=F(25),
                    fill=INK2,
                )
        for Te, s in EVENTS:
            num = f"{Te:.1f}"
            wn = d.textlength(num + "  ", font=F(25, "SemiBold"))
            w = wn + d.textlength(s, font=F(25))
            x = tlx(Te) - d.textlength(num, font=F(25, "SemiBold")) / 2  # the date itself sits under its tick
            LABEL_X[s] = (round(x), round(x + w))
            d.text((x, TLY + 20), num, font=F(25, "SemiBold"), fill=INK)
            d.text((x + wn, TLY + 20), s, font=F(25), fill=INK2)
        return np.asarray(im).copy()

    CH_PRO, CH_MAIN = chrome("pro"), chrome("main")

    def pill(im, cx, cy, text, font, ink=INK, alpha=1.0, left=None, lo=None, hi=None):
        if alpha <= 0.01:
            return
        d = ImageDraw.Draw(im)
        w = d.textlength(text, font=font)
        h = font.size
        if left is not None:
            cx = left + w / 2 + 14
        if lo is not None:
            cx = min(max(cx, lo + w / 2 + 18), hi - w / 2 - 18)
        box = (int(cx - w / 2 - 16), int(cy - h / 2 - 10), int(cx + w / 2 + 16) + 1, int(cy + h / 2 + 11) + 1)
        before = im.crop(box) if alpha < 0.99 else None
        d.rounded_rectangle(
            (cx - w / 2 - 14, cy - h / 2 - 8, cx + w / 2 + 14, cy + h / 2 + 9),
            radius=(h + 17) / 2,
            fill=WHITE,
            outline=FRAME,
            width=1,
        )
        d.text((cx, cy), text, font=font, fill=ink, anchor="mm")
        if before is not None:
            im.paste(Image.blend(before, im.crop(box), alpha), box[:2])

    def compose(
        ch,
        panL,
        panR,
        T,
        pillsL=(),
        pillsR=(),
        status=None,
        a_st=0.0,
        cap=None,
        a_cap=0.0,
        scale=None,
        today_a=0.0,
    ):
        arr = ch.copy()
        arr[PY : PY + P, PX_L : PX_L + P] = panL
        arr[PY : PY + P, PX_R : PX_R + P] = panR
        cv2.line(arr, (TL0, TLY), (int(round(tlx(T))), TLY), INK, 4, AA)
        for Te, _ in EVENTS:
            cv2.line(
                arr,
                (int(round(tlx(Te))), TLY - 11),
                (int(round(tlx(Te))), TLY + 11),
                INK if Te <= T + 1e-6 else INK2,
                3,
                AA,
            )
        cx = int(round(tlx(T) * 8))
        cv2.circle(arr, (cx, TLY * 8), 12 * 8, WHITE, -1, AA, 3)
        cv2.circle(arr, (cx, TLY * 8), 9 * 8, INK, -1, AA, 3)
        if scale is not None:
            draw_scale_bar(arr, *scale)
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        d.text((960, 192), f"{T:.1f}", font=F(66, "SemiBold"), fill=INK, anchor="ma")
        if scale is not None:
            d.text((LEG_X, SC_Y + 12), SCALE_TXT[scale[0]], font=F(23), fill=INK2)
        for x0, pills in ((PX_L, pillsL), (PX_R, pillsR)):
            for x, y, s, a in pills:
                pill(im, x0 + x, PY + min(y, P - 24), s, F(25), alpha=a, lo=x0, hi=x0 + P)
        if status:
            for x0, (txt, col) in zip((PX_L, PX_R), status):
                pill(im, 0, PY + 36, txt, F(25, "Medium"), ink=col, alpha=a_st, left=x0 + 16)
        if cap and a_cap > 0.01:
            d.text((960, 1044), cap, font=F(28), fill=mix(INK, a_cap), anchor="mm")
        if today_a > 0.01:  # highlight "today" on the timeline
            num = f"{t0:.1f}"
            wn = d.textlength(num + "  ", font=F(25, "SemiBold"))
            w = wn + d.textlength("today", font=F(25))
            x = tlx(t0) - d.textlength(num, font=F(25, "SemiBold")) / 2
            y = TLY + 20
            d.rounded_rectangle(
                (x - 13, y - 5, x + w + 13, y + 36),
                radius=20,
                fill=mix(QUIET, today_a),
                outline=mix(QEDGE, today_a),
                width=2,
            )
            d.text((x, y), num, font=F(25, "SemiBold"), fill=INK)
            d.text((x + wn, y), "today", font=F(25), fill=mix(INK, today_a, INK2))
        return np.asarray(im)

    # ---- schedule ----
    TG0 = round(float(Lt[(np.abs(Lx) < HWA) & (np.abs(Ly) < HWA)].min()) - 0.025, 2)
    NG, NZ, NZH, NB, NH, NE, NT = 150, 105, 42, 45, 36, 165, 45
    DT = 0.050
    N1A = int(np.ceil((t0 - TC) / DT))
    N1B = int(np.ceil((T1 - t0) / DT))
    N2 = int(np.ceil((T2 - T1) / DT))
    POP = 5 * float(erel(TW) - erel(TG0)) / NG
    SCENES = dict(
        a=[("grow", NG)],
        b=[("zoom", NZ), ("zhold", NZH)],
        c=[("beat", NB), ("run1a", N1A), ("today", NT), ("run1b", N1B), ("hold1", NH)],
        d=[("run2", N2), ("hold2", NH)],
        e=[("end", NE)],
    )
    _memo = {}

    def frame(scene, i):
        if scene == "grow":
            T = TG0 + (TW - TG0) * i / (NG - 1)
            pan = growth_panel(T, POP)
            return compose(CH_PRO, pan, pan, T, cap=CAP_P1, a_cap=clip01((NG - 1 - i) / 8), scale=(0.5, SA))
        if scene == "zoom":
            u = i / (NZ - 1)
            hw = HWA * (LG / HWA) ** (3 * u * u - 2 * u**3)
            T = TW + (TC - TW) * u
            pan = zoom_panel(hw, T, clip01(1 - u / 0.25))
            sc = P / (2 * hw)
            return compose(CH_PRO, pan, pan, T, cap=CAP_P2, a_cap=min(1.0, i / 8), scale=(scale_len(sc), sc))
        if scene == "zhold":
            if "zh" not in _memo:
                _memo["zh"] = zoom_panel(LG, TC, 0.0)
            return compose(
                CH_PRO,
                _memo["zh"],
                _memo["zh"],
                TC,
                cap=CAP_P2,
                a_cap=clip01((NZH - 1 - i) / 8),
                scale=(10, S),
            )
        kL = kR = -1
        cap = None
        a_cap = 0.0
        a_ch = a_dash = 1.0
        today_a = 0.0
        if scene == "beat":
            T = TC
            a_ch = min(1.0, i / 20)
            a_dash = clip01((i - 8) / 20)
            cap = CAP_W1
            a_cap = min(1.0, i / 8)
        elif scene == "run1a":
            T = TC + (t0 - TC) * (i + 1) / N1A
            if i < 131:
                cap = CAP_W1
                a_cap = clip01((128 - i) / 10)
            else:
                cap = CAP_W2
                a_cap = clip01((i - 134) / 8)
        elif scene == "today":
            T = t0
            cap = CAP_W2
            a_cap = 1.0
            today_a = min(clip01((i + 1) / 8), clip01((NT - i) / 8))
        elif scene == "run1b":
            T = t0 + (T1 - t0) * (i + 1) / N1B
            cap = CAP_W2
            a_cap = 1.0
        elif scene == "hold1":
            T = T1
            kL = i
            cap = CAP_W2
            a_cap = clip01((NH - 1 - i) / 8)
        elif scene == "run2":
            T = T1 + (T2 - T1) * (i + 1) / N2
            kL = NH + i
            cap = CAP_R
            a_cap = min(1.0, i / 8)
        elif scene == "hold2":
            T = T2
            kL = NH + N2 + i
            kR = i
            cap = CAP_R
            a_cap = clip01((NH - 1 - i) / 8)
        else:
            T = T2
            kL = 2 * NH + N2 + i
            kR = NH + i
            cap = CAP_E
            a_cap = clip01((i - 4) / 12)
        panL, pillsL = main_panel("one", T, kL, a_dash)
        panR, pillsR = main_panel("two", T, kR, a_dash)
        ch = CH_MAIN if a_ch >= 0.999 else cv2.addWeighted(CH_MAIN, a_ch, CH_PRO, 1 - a_ch, 0)
        status = [
            (f"Loud since {T1:.1f}", LOUD_TXT) if kL >= 0 else ("Still quiet", BLUE_TXT),
            (f"Loud since {T2:.1f}", LOUD_TXT) if kR >= 0 else ("Still quiet", BLUE_TXT),
        ]
        return compose(
            ch,
            panL,
            panR,
            T,
            pillsL,
            pillsR,
            status,
            a_ch,
            cap,
            a_cap,
            scale=(10, S) if scene == "beat" else None,
            today_a=today_a,
        )

    # ================= 4. render, encode and join =================
    print(
        f"claim date {TC}; left panel loud at {T1:.2f}, right at {T2:.2f}; opening runs {TG0} to {TW:.2f}; "
        f"{sum(n for segs in SCENES.values() for _, n in segs)} frames",
        flush=True,
    )
    if args.test:
        Image.fromarray(frame("today", 0)).save(WORK / "signal_waits_test.png")
        return

    ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    tic = time.time()
    parts = []
    for name, segs in SCENES.items():
        out = WORK / f"scene_{name}.mp4"
        tmp = WORK / f"scene_{name}.tmp.mp4"
        parts.append(out)
        enc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{FW}x{FH}",
                "-r",
                str(FPS),
                "-i",
                "-",
            ]
            + ENC
            + [str(tmp)],
            stdin=subprocess.PIPE,
        )
        for sc, n in segs:
            for i in range(n):
                enc.stdin.write(np.ascontiguousarray(frame(sc, i)).tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"FFmpeg failed to encode {out}")
        os.replace(tmp, out)
        print(f"scene {name} done ({time.time() - tic:.0f} s)", flush=True)
    lst = WORK / "scenes.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    tmp = OUT.with_name(OUT.stem + ".tmp.mp4")
    r_ = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        text=True,
    )
    r_.check_returncode()
    os.replace(tmp, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
