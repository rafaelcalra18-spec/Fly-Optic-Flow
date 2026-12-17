# Step 5, items 3 to 5: sweeps of the 1D Reichardt detector against the formula
# R = c^2 sin(phi) w tau / (1 + w^2 tau^2). Written and run by Claude on 17 Dec (VM run).
import numpy as np
import matplotlib.pyplot as plt
from step05_1D_Reichardt_test import reichardt_test

FPS = 10000      # high rate so the discrete filter's lag error stays below about 0.01 rad
TAU = 0.1
DX = 0.025
C = 1.0


def prediction(v, lamda):
    w = 2 * np.pi * v / lamda
    phi = 2 * np.pi * DX / lamda
    return C**2 * np.sin(phi) * (w * TAU) / (1 + (w * TAU) ** 2)


def simulate(v, lamda):
    """Mean output after 20 tau, averaged over a whole number of periods (at least 2, at least 1 s)."""
    w = 2 * np.pi * v / lamda
    period = 2 * np.pi / abs(w)
    n_periods = max(2, int(np.ceil(1.0 / period)))
    start = 20 * TAU
    times = np.arange(0, start + n_periods * period + 0.01, 1 / FPS)
    R = reichardt_test(v, lamda, DX, times, TAU, FPS, C)[0]
    i0 = int(round(start * FPS))
    n = int(round(n_periods * period * FPS))
    return R[i0:i0 + n].mean()


def sweep(speeds, lamda):
    sim = np.array([simulate(v, lamda) for v in speeds])
    pred = prediction(np.asarray(speeds), lamda)
    return sim, pred


if __name__ == "__main__":
    rows = []

    # Item 3: lambda = 4 dx (phi = 90 deg), sweep w tau from 0.05 to 20
    lam3 = 0.1
    wt = np.logspace(np.log10(0.05), np.log10(20), 25)
    v3 = wt / TAU * lam3 / (2 * np.pi)
    sim3, pred3 = sweep(v3, lam3)
    rows += [("item3", lam3, v, x, s, p) for v, x, s, p in zip(v3, wt, sim3, pred3)]

    # Item 4: three wavelengths, sweep speed
    lams4 = [0.1, 0.2, 0.4]
    v4 = np.linspace(0.01, 2.0, 200)
    res4 = {}
    for lam in lams4:
        s, p = sweep(v4, lam)
        res4[lam] = (s, p)
        rows += [("item4", lam, v, 2 * np.pi * v / lam * TAU, a, b) for v, a, b in zip(v4, s, p)]

    # Item 5: lambda below 2 dx, and exactly 2 dx
    lams5 = [0.05, 0.04, 0.03]
    v5 = np.linspace(0.01, 0.5, 20)
    res5 = {}
    for lam in lams5:
        s, p = sweep(v5, lam)
        res5[lam] = (s, p)
        rows += [("item5", lam, v, 2 * np.pi * v / lam * TAU, a, b) for v, a, b in zip(v5, s, p)]

    np.savetxt("data/step05_sweeps.csv",
               np.array([(int(r[0][-1]), float(r[1]), r[2], r[3], r[4], r[5]) for r in rows]),
               delimiter=",", header="item,lambda,v,w_tau,R_sim,R_pred", comments="")

    # Figures
    fig, ax = plt.subplots()
    ax.semilogx(wt, pred3, label="formula")
    ax.semilogx(wt, sim3, "o", label="simulation")
    ax.axvline(1, color="gray", ls="--")
    ax.set_xlabel("w tau")
    ax.set_ylabel("mean R")
    ax.set_title("Item 3: lambda = 4 dx, tau = 0.1 s")
    ax.legend()
    fig.savefig("data/step05_item3_wtau.png", dpi=120)

    fig, ax = plt.subplots()
    for lam in lams4:
        s, p = res4[lam]
        line, = ax.plot(v4, p, label=f"lambda = {lam / DX:.0f} dx")
        ax.plot(v4[::8], s[::8], "o", color=line.get_color(), ms=4)
        ax.axvline(lam / (2 * np.pi * TAU), color=line.get_color(), ls=":")
    ax.set_xlabel("speed v (units/s)")
    ax.set_ylabel("mean R")
    ax.set_title("Item 4: lines = formula, dots = simulation, dotted = w tau = 1")
    ax.legend()
    fig.savefig("data/step05_item4_speed.png", dpi=120)

    fig, ax = plt.subplots()
    for lam in lams5:
        s, p = res5[lam]
        vf = np.linspace(0.001, 0.5, 400)
        line, = ax.plot(vf, prediction(vf, lam), label=f"lambda = {lam / DX:.1f} dx")
        ax.plot(v5, s, "o", color=line.get_color(), ms=4)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("speed v (units/s), motion from A to B")
    ax.set_ylabel("mean R")
    ax.set_title("Item 5: lines = formula, dots = simulation")
    ax.legend()
    fig.savefig("data/step05_item5_signflip.png", dpi=120)

    # Summary
    def report(name, sim, pred):
        err = np.abs(sim - pred)
        rel = err / np.max(np.abs(pred))
        print(f"{name}: max |sim - pred| = {err.max():.2e}, max relative to peak = {rel.max():.3%}")

    report("item 3", sim3, pred3)
    print(f"item 3 peak: simulated at w tau = {wt[np.argmax(sim3)]:.3f} (grid), formula 1")
    for lam in lams4:
        s, p = res4[lam]
        report(f"item 4, lambda = {lam/DX:.0f} dx", s, p)
        print(f"   peak of sim at v = {v4[np.argmax(s)]:.3f}, predicted v = lambda/(2 pi tau) = {lam/(2*np.pi*TAU):.3f}, peak R = {s.max():.4f} vs {p.max():.4f}")
    for lam in lams5:
        s, p = res5[lam]
        if abs(np.sin(2*np.pi*DX/lam)) < 1e-9:
            print(f"item 5, lambda = {lam/DX:.1f} dx: formula gives 0, max |sim| = {np.abs(s).max():.2e}")
        else:
            report(f"item 5, lambda = {lam/DX:.1f} dx", s, p)
        print(f"   sin(phi) = {np.sin(2*np.pi*DX/lam):+.3f}, sim range [{s.min():+.4f}, {s.max():+.4f}]")
