"""Generate synthetic Test-USAF and Test-LED QLSI benchmark datasets."""

from __future__ import annotations
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from forward_sim import build_qlsi_grating
from qlsi_physics import asdi_integrate, calibrate_ref_9peaks, qlsi_ftp, remove_gt_tilt

N, NP, PAD = 120, 150, 15
LAM, P, D0, ZETA = 625e-9, 6.5e-6, 0.35e-3, 3.0
GAMMA = 2.0 * ZETA * P
ALPHA = GAMMA / (4.0 * np.pi * D0)
M = 4
BUDGETS = [0, 20000, 5000, 2000]
DATA_DIR = os.path.join(ROOT, "data")

YY, XX = np.mgrid[:N, :N].astype(np.float64)


def sstep(u, w):
    return 0.5 * (1.0 + np.tanh(u / w))


def lowpass_noise(rng, sigma):
    n = rng.standard_normal((N, N))
    f = np.fft.fftfreq(N)
    FX, FY = np.meshgrid(f, f, indexing="xy")
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (FX ** 2 + FY ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(n) * g))
    return out / (np.abs(out).max() + 1e-12)


class Physics:
    def __init__(self):
        G0 = build_qlsi_grating(Npx=NP, zeta=ZETA, cam_px_size=P)
        FG = np.fft.fftshift(np.fft.fft2(G0))
        c = NP // 2
        kx_g, ky_g = np.meshgrid(np.arange(NP) - c, np.arange(NP) - c, indexing="xy")
        f = NP / ZETA
        Q = np.array([[0.8 * f, -0.6 * f], [0.6 * f, 0.8 * f]])
        Gs = []
        for i1 in range(M):
            for i2 in range(M):
                dr = np.linalg.solve(Q, np.array([i1 / M, i2 / M]))
                Gs.append(np.fft.ifft2(np.fft.ifftshift(FG * np.exp(-1j * 2.0 * np.pi * (kx_g * dr[0] + ky_g * dr[1])))))
        self.Gs = np.stack(Gs, 0)
        fx = np.fft.fftfreq(NP, d=P) * 2.0 * np.pi
        KX, KY = np.meshgrid(fx, fx, indexing="xy")
        kz = np.sqrt(np.maximum(0.0, (2.0 * np.pi / LAM) ** 2 - KX ** 2 - KY ** 2))
        self.Pb = np.exp(-1j * kz * D0)
        self.Pf = np.exp(1j * kz * D0)
        i1 = np.repeat(np.arange(M), M)
        i2 = np.tile(np.arange(M), M)
        self.ph = {
            mm: np.exp(1j * 2.0 * np.pi * (mm[0] * i1 + mm[1] * i2) / M)[:, None, None]
            for mm in [(0, 0), (1, 0), (0, 1), (1, 1), (1, -1)]
        }
        I_ref = self.stack(np.zeros((N, N)), np.ones((N, N)))
        self.Ref0 = I_ref[0]
        self.calib = calibrate_ref_9peaks(self.Ref0)
        t = self.calib["carrier_trig"][0].astype(np.float64)
        u1, u2 = t[0] + 1j * t[1], t[2] + 1j * t[3]
        self.u = {(1, 0): u1, (0, 1): u2, (1, 1): u1 * u2, (1, -1): u1 * np.conj(u2)}
        self.Href = self.harm(I_ref)

    def stack(self, opd: np.ndarray, T: np.ndarray) -> np.ndarray:
        o = np.pad(opd, PAD, mode="edge")
        tt = np.pad(T, PAD, mode="edge")
        E = np.sqrt(np.maximum(tt, 0.0)) * np.exp(-1j * 2.0 * np.pi / LAM * o)
        Eb = np.fft.ifft2(np.fft.fft2(E) * self.Pb)
        I = np.abs(np.fft.ifft2(np.fft.fft2(self.Gs * Eb[None], axes=(-2, -1)) * self.Pf[None], axes=(-2, -1))) ** 2
        return I[:, PAD : PAD + N, PAD : PAD + N]

    def harm(self, I: np.ndarray) -> dict:
        return {mm: np.mean(I * self.ph[mm], axis=0) for mm in self.ph}

    def sample(self, opd: np.ndarray, T: np.ndarray, budget: int, rng: np.random.Generator) -> dict:
        I = self.stack(opd, T)
        H = self.harm(I)
        ph1 = np.angle(H[(1, 0)] * np.conj(self.Href[(1, 0)]))
        ph2 = np.angle(H[(0, 1)] * np.conj(self.Href[(0, 1)]))
        I0 = I[0]
        s_I = I0.mean()
        if budget > 0:
            sc = budget / self.Ref0.max()
            I_obs = rng.poisson(np.maximum(I0 * sc, 0.0)).astype(np.float64) / sc
        else:
            I_obs = I0.copy()
        v = [np.real(H[(0, 0)]) / s_I]
        for k in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            C = H[k] * np.conj(self.u[k]) / s_I
            v += [C.real, C.imag]
        cth, sth = self.calib["cth"], self.calib["sth"]
        gx, gy = cth * ph1 - sth * ph2, sth * ph1 + cth * ph2
        Wu = asdi_integrate(gx, gy, sub_mean=False)
        T_or = np.real(H[(0, 0)]) / np.real(self.Href[(0, 0)])
        return dict(
            I=I_obs,
            v=np.stack(v, 0),
            ph=np.stack([ph1, ph2], 0),
            Wn=Wu / 10.0,
            opd=opd,
            T=T,
            OPD_or=Wu * ALPHA * P,
            T_or=T_or,
            maxph=max(np.abs(ph1).max(), np.abs(ph2).max()),
        )


def gen_T(rng):
    T = np.ones((N, N))
    if rng.random() < 0.6:
        for _ in range(rng.integers(1, 4)):
            cx, cy = rng.uniform(15, 105, 2)
            r = rng.uniform(4, 22)
            depth = rng.uniform(0.3, 0.92)
            rr = np.hypot(XX - cx, YY - cy)
            if rng.random() < 0.5:
                T -= depth * sstep(r - rr, rng.uniform(1.5, 3.0))
            else:
                T -= depth * np.exp(-rr ** 2 / r ** 2)
    else:
        T -= 0.1 * rng.random() * (0.5 + 0.5 * lowpass_noise(rng, rng.uniform(6, 15)))
    return np.clip(T, 0.08, 1.0)


def gen_id(rng):
    o = np.zeros((N, N))
    for _ in range(rng.integers(3, 9)):
        cx, cy = rng.uniform(5, 115, 2)
        r = rng.uniform(2, 25)
        o += rng.choice([-1, 1]) * rng.uniform(0.3, 1.0) * np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / r ** 2)
    for _ in range(rng.integers(0, 4)):
        w = rng.uniform(1.5, 3.0)
        cx, cy = rng.uniform(15, 105, 2)
        a = rng.choice([-1, 1]) * rng.uniform(0.2, 0.8)
        if rng.random() < 0.5:
            o += a * sstep(rng.uniform(5, 20) - np.hypot(XX - cx, YY - cy), w)
        else:
            hx, hy = rng.uniform(5, 20, 2)
            o += a * sstep(hx - np.abs(XX - cx), w) * sstep(hy - np.abs(YY - cy), w)
    for _ in range(rng.integers(0, 3)):
        w = rng.uniform(1.5, 3.0)
        cx, cy = rng.uniform(25, 95, 2)
        hx, hy = rng.uniform(8, 22, 2)
        th = rng.uniform(0, np.pi)
        per = rng.uniform(4.5, 9.0)
        o += (
            rng.uniform(0.3, 0.8)
            * sstep(hx - np.abs(XX - cx), w)
            * sstep(hy - np.abs(YY - cy), w)
            * np.sin(2.0 * np.pi * (np.cos(th) * XX + np.sin(th) * YY) / per)
        )
    o += rng.uniform(0.1, 0.5) * lowpass_noise(rng, rng.uniform(6, 15))
    o = o / (np.abs(o).max() + 1e-12) * rng.uniform(40e-9, 200e-9)
    return o, gen_T(rng)


def gen_usaf_nonzero(rng):
    """Generate non-zero OPD 3-bar USAF resolution target (bar periods 4-12 px)."""
    while True:
        o = np.zeros((N, N))
        T = np.ones((N, N))
        n_groups = int(rng.integers(2, 5))
        for g_idx in range(n_groups):
            per = rng.uniform(4.0, 12.0)
            cx, cy = rng.uniform(20, 100, 2)
            L = rng.uniform(8.0, 20.0)
            vert = rng.random() < 0.5
            u = (XX - cx) if vert else (YY - cy)
            vv = (YY - cy) if vert else (XX - cx)
            bars = np.zeros((N, N))
            for b in range(3):
                c0 = (b - 1) * per
                bars += sstep(per / 4.0 - np.abs(u - c0), 1.2)
            bars *= sstep(L - np.abs(vv), 1.2)
            # Guarantee at least the first bar group contributes non-zero OPD
            if g_idx == 0 or rng.random() < 0.75:
                o += rng.choice([-1.0, 1.0]) * bars
            else:
                T -= rng.uniform(0.4, 0.9) * bars
        if np.linalg.norm(o[8:-8, 8:-8] - np.mean(o[8:-8, 8:-8])) > 1e-12:
            o = o / (np.abs(o).max() + 1e-12) * rng.uniform(60e-9, 180e-9)
            return o, np.clip(T, 0.08, 1.0)


def rel_zm(a: np.ndarray, b: np.ndarray, crop: int = 8) -> float:
    aa = a[crop:-crop, crop:-crop] if crop > 0 else a
    bb = b[crop:-crop, crop:-crop] if crop > 0 else b
    aa = aa - np.mean(aa)
    bb = bb - np.mean(bb)
    return float(np.linalg.norm(aa - bb) / (np.linalg.norm(bb) + 1e-30))


def main():
    t0 = time.perf_counter()
    old_ood = os.path.join(DATA_DIR, "test_ood.npz")
    if os.path.exists(old_ood):
        os.remove(old_ood)
        print("Removed legacy data/test_ood.npz.", flush=True)

    phys = Physics()

    # Generate Test-USAF (200 frames)
    usaf_path = os.path.join(DATA_DIR, "test_usaf.npz")
    rng_u = np.random.default_rng(14)
    keys_u = ["I", "v", "ph", "Wn", "opd", "T", "OPD_or", "T_or"]
    acc_u = {k: [] for k in keys_u}
    acc_u["budget"] = []
    for _ in range(200):
        opd, T = gen_usaf_nonzero(rng_u)
        b = BUDGETS[int(rng_u.integers(4))]
        for _ in range(6):
            s = phys.sample(opd, T, b, rng_u)
            if s["maxph"] <= 2.6:
                break
            opd = opd * 0.7
        assert np.linalg.norm(opd[8:-8, 8:-8] - np.mean(opd[8:-8, 8:-8])) > 1e-12
        for k in keys_u:
            acc_u[k].append(s[k])
        acc_u["budget"].append(b)
    np.savez(usaf_path, **{k: np.stack(acc_u[k], 0).astype(np.float32) for k in keys_u}, budget=np.array(acc_u["budget"]))
    print(f"Saved data/test_usaf.npz (200 valid non-zero USAF targets) in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Generate Test-LED (200 partially coherent Kohler LED frames)
    t1 = time.perf_counter()
    led_path = os.path.join(DATA_DIR, "test_led.npz")
    fx = np.fft.fftfreq(N)
    FX, FY = np.meshgrid(fx, fx, indexing="xy")
    G_coh = np.exp(-2.0 * (np.pi * 0.68) ** 2 * (FX ** 2 + FY ** 2))
    Ref_led = np.maximum(np.real(np.fft.ifft2(np.fft.fft2(phys.Ref0) * G_coh)), 1e-6)
    c_led = calibrate_ref_9peaks(Ref_led)
    print(f"Ref_led calibrated: |M_1|/M_0={c_led['m1_med']:.4f} (PhaseLAB Neurons ~ 0.176)", flush=True)

    rng_l = np.random.default_rng(99)
    acc_l = {"I": [], "opd": [], "T": [], "budget": []}
    for _ in range(200):
        opd, T = gen_id(rng_l)
        for _ in range(6):
            s = phys.sample(opd, T, 0, rng_l)
            if s["maxph"] <= 2.6:
                break
            opd = opd * 0.7
        I_coh = phys.stack(opd, T)[0]
        I_led = np.real(np.fft.ifft2(np.fft.fft2(I_coh) * G_coh))
        b = BUDGETS[int(rng_l.integers(4))]
        if b > 0:
            sc = b / Ref_led.max()
            I_obs = rng_l.poisson(np.maximum(I_led * sc, 0.0)).astype(np.float64) / sc
        else:
            I_obs = I_led
        acc_l["I"].append(I_obs)
        acc_l["opd"].append(opd)
        acc_l["T"].append(T)
        acc_l["budget"].append(b)
    np.savez(
        led_path,
        I=np.stack(acc_l["I"], 0).astype(np.float32),
        opd=np.stack(acc_l["opd"], 0).astype(np.float32),
        T=np.stack(acc_l["T"], 0).astype(np.float32),
        budget=np.array(acc_l["budget"]),
        Ref_led=Ref_led.astype(np.float64),
    )
    print(f"Saved data/test_led.npz (200 partial-coherence frames) in {time.perf_counter()-t1:.1f}s.", flush=True)

    # Summary statistics
    d_id = np.load(os.path.join(DATA_DIR, "test_id.npz"))
    d_us = np.load(usaf_path)
    d_ld = np.load(led_path)
    for name, ds, ref_im, cal in [
        ("Test-ID (200)", d_id, phys.Ref0, phys.calib),
        ("Test-USAF (200)", d_us, phys.Ref0, phys.calib),
        ("Test-LED (200)", d_ld, Ref_led, c_led),
    ]:
        e_nosub, e_sub_raw, e_sub_detilt, e_or = [], [], [], []
        for i in range(len(ds["I"])):
            gt = ds["opd"][i].astype(float)
            b = qlsi_ftp(ds["I"][i].astype(float), ref_im, gamma=GAMMA, distance=D0, cam_px_size=P, sub_mean=False, calib=cal)
            e_nosub.append(rel_zm(b["OPD"], gt))
            o_sub = asdi_integrate(b["dW_x"], b["dW_y"], sub_mean=True)
            e_sub_raw.append(rel_zm(o_sub, gt))
            e_sub_detilt.append(rel_zm(o_sub, remove_gt_tilt(gt)))
            if "OPD_or" in ds.files:
                e_or.append(rel_zm(ds["OPD_or"][i].astype(float), gt))
        or_s = f"Oracle-16PS={np.mean(e_or):.4f}" if e_or else "Oracle-16PS=N/A"
        print(
            f"  [{name:16s}] {or_s} | QLSI-FTP sub=F:{np.mean(e_nosub):.4f} | "
            f"sub=T(vs rawGT):{np.mean(e_sub_raw):.4f} | sub=T(vs detiltGT):{np.mean(e_sub_detilt):.4f}"
        )


if __name__ == "__main__":
    main()
