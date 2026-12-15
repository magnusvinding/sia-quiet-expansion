"""scan seeds for a representative run: python3 scan_seeds.py <first> <last> <seconds>"""

import argparse
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description="Scan a range of seeds for the two-panel illustration.")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("seconds", type=float)
    args = parser.parse_args(argv)
    a0, a1, budget = args.first, args.last, args.seconds
    import numpy as np
    from simcore import u0
    from same_universe import MODEL, W1, panel_simulation

    make_events, run_panel = panel_simulation()
    n = 200
    xs = -W1 / 2 + (np.arange(n) + 0.5) * W1 / n
    GX, GY = np.meshgrid(xs, xs)

    def light_share(pan):
        Tl = np.full((n, n), np.inf)
        for j in np.where(pan["Lg"])[0]:
            np.minimum(Tl, pan["Lu"][j] + np.hypot(GX - pan["Lx"][j], GY - pan["Ly"][j]), out=Tl)
        return float(np.mean(Tl > u0))

    def claim_share(pan, v):
        Tc = np.full((n, n), np.inf)
        for j in range(pan["nL"]):
            np.minimum(Tc, pan["Lu"][j] + np.hypot(GX - pan["Lx"][j], GY - pan["Ly"][j]) / v, out=Tc)
        return float(np.mean(Tc <= u0))

    t1 = time.time()
    nsim = 0
    ntot = 0
    shares = []
    nin = 0
    for seed in range(a0, a1):
        if time.time() - t1 > budget:
            break
        ntot += 1
        ev = make_events(seed)
        inw_ = ev["need"].astype(bool)
        g_ = ev["g"].astype(bool)
        tw = ev["t"][inw_]
        if not (5.90 <= tw[0] <= 6.15):
            continue
        nsim += 1
        R = run_panel(ev, "right")
        inR = (np.abs(R["Lx"]) < W1 / 2) & (np.abs(R["Ly"]) < W1 / 2)
        sh = 100 * light_share(R)
        gin = int((R["Lg"] & inR).sum())
        shares.append(sh)
        nin += gin > 0
        if not (76.2 <= sh <= 77.8) or gin:
            continue
        L = run_panel(ev, "left")
        inL = (np.abs(L["Lx"]) < W1 / 2) & (np.abs(L["Ly"]) < W1 / 2)
        stR, stL = R["status"], L["status"]
        print(
            f"seed {seed}: first {tw[0]:.2f} second {tw[1]:.2f} n {len(tw)} | gd {int((inw_ & g_).sum())} | R: empty {sh:.2f}% qlaunch_in {int((~R['Lg'] & inR).sum())} "
            f"prevented {int((inw_ & g_ & (stR == 0)).sum())} never {int((inw_ & g_ & (stR == 2)).sum())} | L: empty {100 * light_share(L):.3f}% launched {int((L['Lg'] & inL).sum())} never {int((inw_ & g_ & (stL == 2)).sum())} grabby_terr {100 * claim_share(L, MODEL['v']):.1f}%",
            flush=True,
        )
    if not shares:
        print(f"No qualifying seeds among {ntot} attempts.")
        return
    sh = np.array(shares)
    print(
        f"tried {ntot} seeds from {a0}, simulated {nsim} in {time.time() - t1:.0f}s; right-panel empty share: mean {sh.mean():.1f}%, median {np.median(sh):.1f}%, share of runs with 100%: {100 * np.mean(sh > 99.99):.0f}%, with a grabby launch in the frame: {100 * nin / max(nsim, 1):.0f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
