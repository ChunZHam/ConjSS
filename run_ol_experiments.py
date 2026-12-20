"""Train and evaluate ConjSS, baselines, ablations, and cross-backbone models."""

from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from qlsi_physics import (
    asdi_integrate,
    calibrate_ref_9peaks,
    canonicalize_pair,
    qlsi_ftp,
    remove_gt_tilt,
    uncanonicalize_map,
)
from qlsi_models import (
    ConjSSModel,
    DCTHelmholtzProjector,
    SupervisedModel,
    build_carrier_phases,
    build_ref_tensors,
    build_refdiff_stem,
    conj_ss_loss,
    count_params,
)


def rel_zm(pred: np.ndarray, target: np.ndarray, crop: int = 8) -> float:
    a = pred[crop:-crop, crop:-crop] if crop > 0 else pred
    b = target[crop:-crop, crop:-crop] if crop > 0 else target
    a = a - np.mean(a)
    b = b - np.mean(b)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def rel_l2(pred: np.ndarray, target: np.ndarray, crop: int = 8) -> float:
    a = pred[crop:-crop, crop:-crop] if crop > 0 else pred
    b = target[crop:-crop, crop:-crop] if crop > 0 else target
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def pearson_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    am = a[mask] - np.mean(a[mask])
    bm = b[mask] - np.mean(b[mask])
    r = float(np.dot(am, bm) / (np.linalg.norm(am) * np.linalg.norm(bm) + 1e-30))
    rel = float(np.linalg.norm(am - bm) / (np.linalg.norm(bm) + 1e-30))
    return r, rel


def carrier_ring_energy_ratio(opd: np.ndarray, zeta: float) -> float:
    H, W = opd.shape
    a = opd - np.mean(opd)
    P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fr = np.hypot(fx, fy)
    f0 = 1.0 / float(zeta)
    ring = (fr >= 0.92 * f0) & (fr <= 1.08 * f0)
    non_dc = fr > (2.0 / min(H, W))
    return float(np.sum(P * ring) / (np.sum(P * non_dc) + 1e-30))


def precompute_ftp_pseudolabels(I_arr: np.ndarray, calib: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute QLSI-FTP (phi_1, phi_2) and T pseudo-labels on unlabeled train['I'] (0 GT labels)."""
    c0, c1, c2 = calib["c0"], calib["c1"], calib["c2"]
    Rf0, Rf1, Rf2 = calib["Rf_0"], calib["Rf_1"], calib["Rf_2"]
    sx1, sy1, sx2, sy2 = calib["sx1"], calib["sy1"], calib["sx2"], calib["sy2"]
    phs, ts = [], []
    for i0 in range(0, len(I_arr), 128):
        batch = I_arr[i0 : i0 + 128].astype(np.float64)
        FItf = np.fft.fftshift(np.fft.fft2(batch, axes=(-2, -1)), axes=(-2, -1))
        Im0 = np.fft.ifft2(np.fft.ifftshift(FItf * c0[None], axes=(-2, -1)), axes=(-2, -1))
        Im1 = np.fft.ifft2(np.fft.ifftshift(np.roll(FItf * c1[None], shift=(-sy1, -sx1), axis=(-2, -1)), axes=(-2, -1)), axes=(-2, -1))
        Im2 = np.fft.ifft2(np.fft.ifftshift(np.roll(FItf * c2[None], shift=(-sy2, -sx2), axis=(-2, -1)), axes=(-2, -1)), axes=(-2, -1))
        ph1 = np.angle(Im1 * np.conj(Rf1)[None])
        ph2 = np.angle(Im2 * np.conj(Rf2)[None])
        T_p = np.clip(np.real(Im0 / Rf0[None]), 0.02, 1.5)
        phs.append(np.stack([ph1, ph2], axis=1).astype(np.float16))
        ts.append(T_p.astype(np.float16))
    return np.concatenate(phs, axis=0), np.concatenate(ts, axis=0)


def forward_ftp_distill(model: ConjSSModel, I_norm: torch.Tensor, proj: DCTHelmholtzProjector, ref_t: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass for ResUNet-FTP pseudo-label baseline using the RefDiff stem."""
    _, H, W = I_norm.shape
    ph = (8 - H % 8) % 8 if model.arch == "SwinIR" else (4 - H % 4) % 4
    pw = (8 - W % 8) % 8 if model.arch == "SwinIR" else (4 - W % 4) % 4

    def _eval(f):
        if ph or pw:
            return model.core.forward_features(F.pad(f, (0, pw, 0, ph), mode="reflect"))[:, :, :H, :W]
        return model.core.forward_features(f)

    raw = _eval(build_refdiff_stem(I_norm, proj, ref_t))
    raw_r = _eval(build_refdiff_stem(ref_t["I_ref_norm"], proj, ref_t))
    g1 = raw[:, 0] - raw_r[:, 0]
    g2 = raw[:, 1] - raw_r[:, 1]
    T_raw = F.softplus(raw[:, 2] + 0.55)
    return g1, g2, T_raw


@torch.no_grad()
def predict_gradients_batch(
    mode: str,
    model,
    I_raw_chunk: np.ndarray,
    Ref_np: np.ndarray,
    r9: dict,
    proj: DCTHelmholtzProjector,
    ref_t: dict,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sensor-frame (dW_x, dW_y) in rad/px and T_pred for a batch `(B, H, W)`."""
    model.eval()
    if mode == "sup":
        g_ref = model(torch.from_numpy(Ref_np.astype(np.float32))[None, None].to(device), carrier_trig=ref_t["trig"])["grads"].cpu().numpy()
        Ib = torch.from_numpy(I_raw_chunk.astype(np.float32))[:, None].to(device)
        out = model(Ib, carrier_trig=ref_t["trig"])
        g = out["grads"].cpu().numpy() - g_ref
        gx = r9["cth"] * g[:, 0] - r9["sth"] * g[:, 1]
        gy = r9["sth"] * g[:, 0] + r9["cth"] * g[:, 1]
        s_i = np.mean(I_raw_chunk, axis=(1, 2), keepdims=True)
        T_p = out["a_hat"][:, 0].cpu().numpy() * s_i / r9["M_0"][None]
        return gx, gy, T_p

    Ib = torch.from_numpy((I_raw_chunk / r9["M_0"][None]).astype(np.float32)).to(device)
    if mode == "ftp_net":
        g1, g2, T_raw = forward_ftp_distill(model, Ib, proj, ref_t)
        gx = (r9["cth"] * g1 - r9["sth"] * g2).cpu().numpy()
        gy = (r9["sth"] * g1 + r9["cth"] * g2).cpu().numpy()
        return gx, gy, T_raw.cpu().numpy()

    _, T_lp, _, dWx, dWy, _, _, _ = model.forward_ss(Ib, proj, ref_t)
    return dWx.cpu().numpy(), dWy.cpu().numpy(), T_lp.cpu().numpy()


@torch.no_grad()
def infer_single_canonical(
    mode: str,
    model,
    I_obj: np.ndarray,
    I_ref: np.ndarray,
    alpha_val: float,
    cam_px_val: float,
    device: torch.device,
    sub_mean: bool = True,
    bw_w: float = 0.80,
    bw_t: float = 0.55,
    cached_canon: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if cached_canon is None:
        I_c, Ref_c, fy, sw = canonicalize_pair(I_obj, I_ref)
        Hc, Wc = I_c.shape
        r9 = calibrate_ref_9peaks(Ref_c)
        proj = DCTHelmholtzProjector(Hc, Wc, r9["zeta"], bw_w=bw_w, bw_t=bw_t).to(device)
        ref_t = build_ref_tensors(r9, device)
    else:
        fy, sw = cached_canon["fy"], cached_canon["sw"]
        I_c = np.flip(I_obj, axis=0) if fy else I_obj
        if sw:
            I_c = I_c.T
        I_c = np.ascontiguousarray(I_c)
        Ref_c, r9, proj, ref_t = cached_canon["Ref_c"], cached_canon["r9"], cached_canon["proj"], cached_canon["ref_t"]

    gx, gy, T_p = predict_gradients_batch(mode, model, I_c[None], Ref_c, r9, proj, ref_t, device)
    opd_c = asdi_integrate(gx[0], gy[0], sub_mean=sub_mean) * alpha_val * cam_px_val
    return uncanonicalize_map(opd_c, fy, sw), uncanonicalize_map(T_p[0], fy, sw)


def measure_latency_ms(mode: str, model, sample_120: torch.Tensor, proj_id: DCTHelmholtzProjector, ref_t_id: dict, device: torch.device, mean_ref: float) -> float:
    model.eval()
    x_sup = sample_120[:, None] * mean_ref
    with torch.no_grad():
        for _ in range(5):
            if mode == "sup":
                model(x_sup, carrier_trig=ref_t_id["trig"])
            elif mode == "ftp_net":
                forward_ftp_distill(model, sample_120, proj_id, ref_t_id)
            else:
                model.forward_ss(sample_120, proj_id, ref_t_id)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        n_rep = 40
        for _ in range(n_rep):
            if mode == "sup":
                model(x_sup, carrier_trig=ref_t_id["trig"])
            elif mode == "ftp_net":
                forward_ftp_distill(model, sample_120, proj_id, ref_t_id)
            else:
                model.forward_ss(sample_120, proj_id, ref_t_id)
        if device.type == "mps":
            torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--swin_epochs", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res_dir = os.path.join(ROOT, "results_smoke" if args.smoke else "results")
    ckpt_dir = os.path.join(ROOT, "checkpoints", "self_supervised_smoke" if args.smoke else "self_supervised")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    meta = np.load(os.path.join(ROOT, "data", "meta.npz"))
    Ref0 = meta["Ref0"].astype(np.float64)
    r9_id = calibrate_ref_9peaks(Ref0)
    alpha, p_px = float(meta["alpha"]), float(meta["p"])
    gamma, d0 = float(meta["gamma"]), float(meta["d0"])
    th1, th2 = build_carrier_phases(120, 120, (32, -24), (24, 32))

    train_npz = np.load(os.path.join(ROOT, "data", "train.npz"))
    test_id = np.load(os.path.join(ROOT, "data", "test_id.npz"))
    test_usaf = np.load(os.path.join(ROOT, "data", "test_usaf.npz"))
    test_led = np.load(os.path.join(ROOT, "data", "test_led.npz"))

    Ref_led = test_led["Ref_led"].astype(np.float64)
    r9_led = calibrate_ref_9peaks(Ref_led)
    ref_t_id = build_ref_tensors(r9_id, device)
    ref_t_led = build_ref_tensors(r9_led, device)

    n_eval_syn = 16 if args.smoke else 200
    print(f"=== OL Experiment Suite ({'SMOKE' if args.smoke else 'FULL'}, device={device}, n_eval_syn={n_eval_syn}) ===", flush=True)

    # Precompute detilted GT once for matched sub_mean=True readout
    gt_detilt = {
        "id": np.stack([remove_gt_tilt(test_id["opd"][i]) for i in range(n_eval_syn)], axis=0),
        "usaf": np.stack([remove_gt_tilt(test_usaf["opd"][i]) for i in range(n_eval_syn)], axis=0),
        "led": np.stack([remove_gt_tilt(test_led["opd"][i]) for i in range(n_eval_syn)], axis=0),
    }

    # Precompute QLSI-FTP pseudo-labels (0 GT) for ResUNet-FTP baseline
    t_pl = time.perf_counter()
    ph_ftp_np, t_ftp_np = precompute_ftp_pseudolabels(train_npz["I"], r9_id)
    print(f"Precomputed QLSI-FTP pseudo-labels (3000 unlabeled frames) in {time.perf_counter()-t_pl:.1f}s", flush=True)

    val_npz = np.load(os.path.join(ROOT, "data", "val.npz"))
    I_tr = torch.from_numpy(np.ascontiguousarray(train_npz["I"].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)
    I_va = torch.from_numpy(np.ascontiguousarray(val_npz["I"].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)
    ph_ftp_t = torch.from_numpy(ph_ftp_np).to(device)
    t_ftp_t = torch.from_numpy(t_ftp_np).to(device)
    n_tr, batch = len(I_tr), 16
    batches_per_ep = 4 if args.smoke else (n_tr // batch)

    # Load Exp-SID4 (24 frames, 480x640)
    sid_dir = os.path.join(ROOT, "external_data", "230330_RSL50", "230330_RSL50")
    I_ref_s = np.array(Image.open(os.path.join(sid_dir, "00_00_00_10.tif")), dtype=np.float64) - 32768.0
    pha_ref = np.loadtxt(os.path.join(sid_dir, "PHA 00_00_00_10.txt"))
    I_50_s = np.array(Image.open(os.path.join(sid_dir, "50_50_50_50.tif")), dtype=np.float64) - 32768.0
    pha_50 = np.loadtxt(os.path.join(sid_dir, "PHA 50_50_50_50.txt"))
    cal_sid4 = calibrate_ref_9peaks(I_ref_s)
    ftp_50 = qlsi_ftp(I_50_s, I_ref_s, gamma=1.0, distance=1.0, cam_px_size=1.0, sub_mean=True, calib=cal_sid4)["OPD"]
    ftp_50_ds = ftp_50.reshape(120, 4, 160, 4).mean(axis=(1, 3))
    m50 = (pha_50 != 0) & (pha_ref != 0)
    d50 = pha_50 - pha_ref
    a50 = ftp_50_ds[m50] - ftp_50_ds[m50].mean()
    b50 = d50[m50] - d50[m50].mean()
    kappa_sid4 = float(np.dot(a50, b50) / np.dot(a50, a50))
    alpha_sid4_unit = 1.0 / (4.0 * np.pi)

    sid_tifs = sorted(p for p in glob.glob(os.path.join(sid_dir, "*.tif")) if os.path.basename(p) != "00_00_00_10.tif")
    if args.smoke:
        sid_tifs = [p for p in sid_tifs if os.path.basename(p) in ("10_10_10_10.tif", "30_30_30_30.tif", "50_50_50_50.tif")]
    sid_frames = []
    for tp in sid_tifs:
        code = os.path.splitext(os.path.basename(tp))[0]
        I_v = np.array(Image.open(tp), dtype=np.float64) - 32768.0
        pha_v = np.loadtxt(os.path.join(sid_dir, f"PHA {code}.txt"))
        sid_frames.append((code, I_v, pha_v - pha_ref, (pha_v != 0) & (pha_ref != 0)))

    # Cache canonical SID4 geometry per (bw_w, bw_t)
    def _make_canon_cache(I_sample, I_ref, bw_w, bw_t):
        _, Ref_c, fy, sw = canonicalize_pair(I_sample, I_ref)
        r9_c = calibrate_ref_9peaks(Ref_c)
        Hc, Wc = Ref_c.shape
        return {
            "fy": fy, "sw": sw, "Ref_c": Ref_c, "r9": r9_c,
            "proj": DCTHelmholtzProjector(Hc, Wc, r9_c["zeta"], bw_w=bw_w, bw_t=bw_t).to(device),
            "ref_t": build_ref_tensors(r9_c, device),
        }

    # Load Exp-Neurons (512x512)
    pl_dir = os.path.join(ROOT, "external_repos", "PhaseLAB", "examples", "all")
    Itf_neu = np.array(Image.open(os.path.join(pl_dir, "210924-neurons_0422.tif")), dtype=np.float64)[824:1336, 824:1336]
    Ref_neu = np.array(Image.open(os.path.join(pl_dir, "REF_20210924_11h_38min_405sec.tif")), dtype=np.float64)[824:1336, 824:1336]
    alpha_neu = 39e-6 / (4.0 * np.pi * 0.88e-3)

    metrics = {}
    vis_store = {}

    # Physical baselines and Oracle-16PS
    print("\n=== 1. Evaluating Oracle-16PS & Physical Anchor (QLSI-FTP) ===", flush=True)
    # Oracle-16PS
    or_id_ns = [rel_zm(test_id["OPD_or"][i], test_id["opd"][i]) for i in range(n_eval_syn)]
    or_id_t = [rel_l2(test_id["T_or"][i], test_id["T"][i]) for i in range(n_eval_syn)]
    or_us_ns = [rel_zm(test_usaf["OPD_or"][i], test_usaf["opd"][i]) for i in range(n_eval_syn)]
    or_us_t = [rel_l2(test_usaf["T_or"][i], test_usaf["T"][i]) for i in range(n_eval_syn)]
    # Detilt Oracle-16PS consistently for sub_mean=True column
    or_id_sd = [rel_zm(remove_gt_tilt(test_id["OPD_or"][i]), gt_detilt["id"][i]) for i in range(n_eval_syn)]
    or_us_sd = [rel_zm(remove_gt_tilt(test_usaf["OPD_or"][i]), gt_detilt["usaf"][i]) for i in range(n_eval_syn)]
    metrics["Oracle-16PS"] = {
        "group": "Oracle", "gt_labels": "16-step PS", "params": 0, "train_s": 0.0, "ms_frame": None,
        "id_opd_subT": float(np.mean(or_id_sd)), "id_opd_subF": float(np.mean(or_id_ns)), "id_t": float(np.mean(or_id_t)),
        "usaf_opd_subT": float(np.mean(or_us_sd)), "usaf_opd_subF": float(np.mean(or_us_ns)), "usaf_t": float(np.mean(or_us_t)),
    }

    # QLSI-FTP (Baffou 2021)
    def _eval_ftp_syn(ds, ref_im, cal, detilt_arr):
        e_ns, e_sd, e_t = [], [], []
        bud_sd = {0: [], 20000: [], 5000: [], 2000: []}
        bud_ns = {0: [], 20000: [], 5000: [], 2000: []}
        preds_sample = {}
        for i in range(n_eval_syn):
            b = qlsi_ftp(ds["I"][i].astype(float), ref_im, gamma=gamma, distance=d0, cam_px_size=p_px, sub_mean=False, calib=cal)
            o_sd = asdi_integrate(b["dW_x"], b["dW_y"], sub_mean=True)
            v_ns = rel_zm(b["OPD"], ds["opd"][i])
            v_sd = rel_zm(o_sd, detilt_arr[i])
            e_ns.append(v_ns); e_sd.append(v_sd); e_t.append(rel_l2(b["T"], ds["T"][i]))
            if "budget" in ds.files and int(ds["budget"][i]) in bud_sd:
                bud_sd[int(ds["budget"][i])].append(v_sd)
                bud_ns[int(ds["budget"][i])].append(v_ns)
            if i < 4:
                preds_sample[i] = o_sd
        return float(np.mean(e_sd)), float(np.mean(e_ns)), float(np.mean(e_t)), {k: float(np.mean(v)) for k, v in bud_sd.items() if v}, {k: float(np.mean(v)) for k, v in bud_ns.items() if v}, preds_sample

    fid_sd, fid_ns, fid_t, fbud_sd, fbud_ns, _ = _eval_ftp_syn(test_id, Ref0, r9_id, gt_detilt["id"])
    fus_sd, fus_ns, fus_t, _, _, ftp_us_vis = _eval_ftp_syn(test_usaf, Ref0, r9_id, gt_detilt["usaf"])
    fld_sd, fld_ns, fld_t, _, _, _ = _eval_ftp_syn(test_led, Ref_led, r9_led, gt_detilt["led"])
    vis_store["usaf_ftp"] = ftp_us_vis

    r_ftp_s, e_ftp_s = [], []
    for code, I_v, d_pha, mask in sid_frames:
        f_opd = qlsi_ftp(I_v, I_ref_s, gamma=1.0, distance=1.0, cam_px_size=1.0, sub_mean=True, calib=cal_sid4)["OPD"]
        f_ds = f_opd.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4
        r, e = pearson_masked(f_ds, d_pha, mask)
        r_ftp_s.append(r); e_ftp_s.append(e)
        if code == "50_50_50_50":
            vis_store["sid4_gt"] = np.where(mask, d_pha - d_pha[mask].mean(), np.nan)
            vis_store["sid4_ftp"] = np.where(mask, f_ds - f_ds[mask].mean(), np.nan)
            vis_store["sid4_mask"] = mask

    ftp_neu_res = qlsi_ftp(Itf_neu, Ref_neu, gamma=39e-6, distance=0.88e-3, cam_px_size=6.5e-6, sub_mean=True)
    z_neu = ftp_neu_res["calib"]["zeta"]
    vis_store["neu_ftp"] = ftp_neu_res["OPD"]
    vis_store["z_neu"] = z_neu
    ring_ftp = carrier_ring_energy_ratio(ftp_neu_res["OPD"], z_neu)

    # Time QLSI-FTP on 120x120 CPU (standard FFT baseline timing)
    t_ft0 = time.perf_counter()
    for _ in range(50):
        qlsi_ftp(test_id["I"][0].astype(float), Ref0, gamma=gamma, distance=d0, cam_px_size=p_px, sub_mean=True, calib=r9_id)
    ms_ftp = (time.perf_counter() - t_ft0) * 1000.0 / 50.0

    metrics["QLSI-FTP"] = {
        "group": "Physical", "gt_labels": "0", "params": 0, "train_s": 0.0, "ms_frame": ms_ftp,
        "id_opd_subT": fid_sd, "id_opd_subF": fid_ns, "id_t": fid_t,
        "usaf_opd_subT": fus_sd, "usaf_opd_subF": fus_ns, "usaf_t": fus_t,
        "led_opd_subT": fld_sd, "led_opd_subF": fld_ns, "led_t": fld_t,
        "sid4_r_mean": float(np.mean(r_ftp_s)), "sid4_r_med": float(np.median(r_ftp_s)),
        "sid4_rel_mean": float(np.mean(e_ftp_s)), "sid4_rel_med": float(np.median(e_ftp_s)),
        "neu_ring_ratio": ring_ftp, "id_bud_subT": fbud_sd, "id_bud_subF": fbud_ns,
    }
    print(f"  [QLSI-FTP] ID={fid_sd:.4f}({fid_ns:.4f}) | USAF={fus_sd:.4f}({fus_ns:.4f}) | LED={fld_sd:.4f}({fld_ns:.4f}) | SID4 r={np.mean(r_ftp_s):.5f} rel={np.mean(e_ftp_s):.4f}", flush=True)

    # Unified evaluation helper for neural models
    canon_sid4_cache = {}
    canon_neu_cache = {}

    def evaluate_model(name: str, group: str, gt_lbl: str, mode: str, model, bw_w: float, bw_t: float, train_s: float) -> dict:
        proj_id = DCTHelmholtzProjector(120, 120, r9_id["zeta"], bw_w=bw_w, bw_t=bw_t).to(device)
        proj_led = DCTHelmholtzProjector(120, 120, r9_led["zeta"], bw_w=bw_w, bw_t=bw_t).to(device)
        ms = measure_latency_ms(mode, model, I_tr[0:1], proj_id, ref_t_id, device, float(r9_id["M_0"].mean()))

        def _eval_syn(ds, ref_im, r9, proj, ref_t, detilt_arr, save_vis_key=None):
            e_ns, e_sd, e_t = [], [], []
            bud_sd = {0: [], 20000: [], 5000: [], 2000: []}
            bud_ns = {0: [], 20000: [], 5000: [], 2000: []}
            vis_p = {}
            for i0 in range(0, n_eval_syn, 32):
                i1 = min(n_eval_syn, i0 + 32)
                gx_b, gy_b, t_b = predict_gradients_batch(mode, model, ds["I"][i0:i1].astype(np.float64), ref_im, r9, proj, ref_t, device)
                for k in range(i1 - i0):
                    j = i0 + k
                    o_ns = asdi_integrate(gx_b[k], gy_b[k], sub_mean=False) * alpha * p_px
                    o_sd = asdi_integrate(gx_b[k], gy_b[k], sub_mean=True) * alpha * p_px
                    v_ns = rel_zm(o_ns, ds["opd"][j])
                    v_sd = rel_zm(o_sd, detilt_arr[j])
                    e_ns.append(v_ns); e_sd.append(v_sd); e_t.append(rel_l2(t_b[k], ds["T"][j]))
                    if "budget" in ds.files and int(ds["budget"][j]) in bud_sd:
                        bud_sd[int(ds["budget"][j])].append(v_sd)
                        bud_ns[int(ds["budget"][j])].append(v_ns)
                    if save_vis_key and j < 4:
                        vis_p[j] = o_sd
            if save_vis_key:
                vis_store[save_vis_key] = vis_p
            return float(np.mean(e_sd)), float(np.mean(e_ns)), float(np.mean(e_t)), {k: float(np.mean(v)) for k, v in bud_sd.items() if v}, {k: float(np.mean(v)) for k, v in bud_ns.items() if v}

        id_sd, id_ns, id_t, bud_sd, bud_ns = _eval_syn(test_id, Ref0, r9_id, proj_id, ref_t_id, gt_detilt["id"])
        us_key = f"usaf_{name}" if name in ("ResUNet-Sup", "ResUNet-FTP", "ConjSS-QLSI") else None
        us_sd, us_ns, us_t, _, _ = _eval_syn(test_usaf, Ref0, r9_id, proj_id, ref_t_id, gt_detilt["usaf"], save_vis_key=us_key)
        ld_sd, ld_ns, ld_t, _, _ = _eval_syn(test_led, Ref_led, r9_led, proj_led, ref_t_led, gt_detilt["led"])

        # Exp-SID4 (24 real hardware frames, native 480x640 0-shot)
        ck = (bw_w, bw_t)
        if ck not in canon_sid4_cache:
            canon_sid4_cache[ck] = _make_canon_cache(I_50_s, I_ref_s, bw_w, bw_t)
        if ck not in canon_neu_cache:
            canon_neu_cache[ck] = _make_canon_cache(Itf_neu, Ref_neu, bw_w, bw_t)

        r_s, e_s = [], []
        for code, I_v, d_pha, mask in sid_frames:
            opd_v, _ = infer_single_canonical(mode, model, I_v, I_ref_s, alpha_sid4_unit, 1.0, device, sub_mean=True, bw_w=bw_w, bw_t=bw_t, cached_canon=canon_sid4_cache[ck])
            ds_v = opd_v.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4
            r, e = pearson_masked(ds_v, d_pha, mask)
            r_s.append(r); e_s.append(e)
            if code == "50_50_50_50" and name == "ConjSS-QLSI":
                vis_store["sid4_conj"] = np.where(mask, ds_v - ds_v[mask].mean(), np.nan)
                vis_store["sid4_conj_r"] = r
                vis_store["sid4_conj_rel"] = e

        # Exp-Neurons (512x512)
        opd_neu, _ = infer_single_canonical(mode, model, Itf_neu, Ref_neu, alpha_neu, 6.5e-6, device, sub_mean=True, bw_w=bw_w, bw_t=bw_t, cached_canon=canon_neu_cache[ck])
        ring_neu = carrier_ring_energy_ratio(opd_neu, z_neu)
        if name in ("ConjSS-QLSI", "ResUNet-Sup", "w/o RefDiff-Base"):
            vis_store[f"neu_{name}"] = opd_neu

        entry = {
            "group": group, "gt_labels": gt_lbl, "params": count_params(model), "train_s": train_s, "ms_frame": ms,
            "id_opd_subT": id_sd, "id_opd_subF": id_ns, "id_t": id_t,
            "usaf_opd_subT": us_sd, "usaf_opd_subF": us_ns, "usaf_t": us_t,
            "led_opd_subT": ld_sd, "led_opd_subF": ld_ns, "led_t": ld_t,
            "sid4_r_mean": float(np.mean(r_s)), "sid4_r_med": float(np.median(r_s)),
            "sid4_rel_mean": float(np.mean(e_s)), "sid4_rel_med": float(np.median(e_s)),
            "neu_ring_ratio": ring_neu, "id_bud_subT": bud_sd, "id_bud_subF": bud_ns,
        }
        metrics[name] = entry
        with open(os.path.join(res_dir, "ol_metrics_partial.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print(
            f"  [{name:20s}] {ms:5.2f}ms | ID={id_sd:.4f}({id_ns:.4f}) | USAF={us_sd:.4f}({us_ns:.4f}) | "
            f"LED={ld_sd:.4f}({ld_ns:.4f}) | SID4 r={np.mean(r_s):.5f} rel={np.mean(e_s):.4f} | NeuRing={ring_neu/ring_ftp:.2f}x",
            flush=True,
        )
        return entry

    # Supervised baselines
    print("\n=== 2. Evaluating Pretrained Synthetic-GT Supervised References ===", flush=True)
    for arch in ["ResUNet", "NAFNet", "SwinIR"]:
        ck_p = os.path.join(ROOT, "checkpoints", "supervised", f"{arch}_Sup.pt")
        m_sup, t_sup = SupervisedModel.from_checkpoint(arch, ck_p, th1, th2, device)
        evaluate_model(f"{arch}-Sup", "Supervised", "3000 GT", "sup", m_sup, 0.80, 0.55, t_sup)

    # Train self-supervised models and ablations
    schedule = [
        ("ResUNet-FTP",      "Table1-Main", "ftp_net", "ResUNet", True,  0.80, 0.55, True,  args.epochs,      1.5e-3),
        ("ConjSS-QLSI",      "Table1-Main", "ss",      "ResUNet", True,  0.80, 0.55, True,  args.epochs,      1.5e-3),
        ("w/o Diag-Peaks",   "Table1-Abl",  "ss",      "ResUNet", False, 0.80, 0.55, True,  args.epochs,      1.5e-3),
        ("w/o Helmholtz-Proj","Table1-Abl", "ss",      "ResUNet", True,  10.0, 10.0, True,  args.epochs,      1.5e-3),
        ("w/o RefDiff-Base", "Table1-Abl",  "ss",      "ResUNet", True,  0.80, 0.55, False, args.epochs,      1.5e-3),
        ("ConjSS-NAFNet",    "Table2-Arch", "ss",      "NAFNet",  True,  0.80, 0.55, True,  args.epochs,      1.5e-3),
        ("ConjSS-SwinIR",    "Table2-Arch", "ss",      "SwinIR",  True,  0.80, 0.55, True,  args.swin_epochs, 8.0e-4),
    ]

    for name, grp, mode, arch, use_diag, bw_w, bw_t, use_refdiff, n_ep_cfg, lr_cfg in schedule:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        n_ep = 2 if args.smoke else n_ep_cfg
        model = ConjSSModel(arch, th1, th2, use_diag=use_diag, bw_w=bw_w, bw_t=bw_t, use_refdiff=use_refdiff).to(device)
        # Standard head init for direct pseudo-label regression
        if mode == "ftp_net" and hasattr(model.core, "head"):
            torch.nn.init.kaiming_uniform_(model.core.head.weight, a=np.sqrt(5))
            model.core.head.bias.data.zero_()
        proj_m = DCTHelmholtzProjector(120, 120, r9_id["zeta"], bw_w=bw_w, bw_t=bw_t).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_cfg, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep * batches_per_ep), eta_min=2e-5)

        print(f"\n=== Training [{name}] ({arch}, {count_params(model):,d} params, {n_ep} ep, mode={mode}) ===", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        best_val = float("inf")
        best_state = None
        for ep in range(1, n_ep + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            ep_ls = []
            for bi in range(batches_per_ep):
                idx = perm[bi * batch : (bi + 1) * batch]
                Ib = I_tr[idx]
                opt.zero_grad(set_to_none=True)
                if mode == "ftp_net":
                    g1, g2, T_raw = forward_ftp_distill(model, Ib, proj_m, ref_t_id)
                    ph_b = ph_ftp_t[idx].to(dtype=torch.float32)
                    t_b = t_ftp_t[idx].to(dtype=torch.float32)
                    loss = F.mse_loss(g1, ph_b[:, 0]) + F.mse_loss(g2, ph_b[:, 1]) + F.mse_loss(T_raw, t_b)
                else:
                    I_hat, _, _, dWx, dWy, _, _, _ = model.forward_ss(Ib, proj_m, ref_t_id)
                    loss = conj_ss_loss(I_hat, Ib, dWx, dWy)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_ls.append(float(loss.item()))

            val_loss_v = float(np.mean(ep_ls))
            if mode == "ss":
                model.eval()
                v_ls = []
                with torch.no_grad():
                    for vi in range(0, len(I_va), 32):
                        Iv = I_va[vi : vi + 32]
                        I_hat, _, _, dWx, dWy, _, _, _ = model.forward_ss(Iv, proj_m, ref_t_id)
                        v_ls.append(float(conj_ss_loss(I_hat, Iv, dWx, dWy).item()) * len(Iv))
                val_loss_v = sum(v_ls) / float(len(I_va))
                if val_loss_v < best_val:
                    best_val = val_loss_v
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if args.smoke or ep in (1, 5, 10, n_ep):
                print(f"  ep={ep:2d}/{n_ep} | train_loss={np.mean(ep_ls):.6f} | val_loss={val_loss_v:.6f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
        train_s = time.perf_counter() - t0
        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        safe_fn = name.replace("/", "_").replace(" ", "_")
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "train_s": train_s, "name": name}, os.path.join(ckpt_dir, f"{safe_fn}.pt"))
        evaluate_model(name, grp, "0 GT", mode, model, bw_w, bw_t, train_s)

    # Export metrics and tables
    with open(os.path.join(res_dir, "ol_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    def _fmt(v, fmt="{:.4f}"):
        return "-" if v is None else fmt.format(v)

    t1_rows = ["Oracle-16PS", "QLSI-FTP", "ResUNet-Sup", "ResUNet-FTP", "ConjSS-QLSI", "w/o Diag-Peaks", "w/o Helmholtz-Proj", "w/o RefDiff-Base"]
    t2_rows = [("ResUNet (248k)", "ConjSS-QLSI"), ("NAFNet (251k)", "ConjSS-NAFNet"), ("SwinIR (249k)", "ConjSS-SwinIR")]

    md = [
        f"# Optics Letters Experimental Summary (`{'SMOKE' if args.smoke else 'FULL'}`)\n",
        "- Shared readout across ALL methods: Bon–Baffou `ASDI` with `DWmeanSubtraction=True` (Baffou `PhaseLAB` default) vs. identically tilt-removed GT; raw `sub_mean=False` values reported in parentheses.\n",
        "## Table 1: Main Comparison & Single-Variable Physical Ablations (Locked `ResUNet-248k`)\n",
        "| Method | GT | Test-ID OPD (`subT` / `subF`) | Test-ID `T` | Test-USAF OPD (`subT` / `subF`) | Test-LED OPD (`subT` / `subF`) | Exp-SID4 `r` / `relL2` (24 real frms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rname in t1_rows:
        m = metrics[rname]
        id_s = f"{_fmt(m.get('id_opd_subT'))} / {_fmt(m.get('id_opd_subF'))}"
        us_s = f"{_fmt(m.get('usaf_opd_subT'))} / {_fmt(m.get('usaf_opd_subF'))}"
        ld_s = f"{_fmt(m.get('led_opd_subT'))} / {_fmt(m.get('led_opd_subF'))}" if "led_opd_subT" in m else "-"
        sd_s = f"{_fmt(m.get('sid4_r_mean'), '{:.4f}')} / {_fmt(m.get('sid4_rel_mean'))}" if "sid4_r_mean" in m else "-"
        md.append(f"| `{rname}` | {m['gt_labels']} | {id_s} | {_fmt(m.get('id_t'))} | {us_s} | {ld_s} | {sd_s} |")

    md += [
        "\n## Table 2 (Discussion): Cross-Backbone Accuracy & Speed (~248k Params, 0 GT)\n",
        "| Backbone (`ConjSS-QLSI`) | Params | Latency (ms/frm) | FPS | Test-ID OPD (`subT`) | Test-USAF OPD (`subT`) | Test-LED OPD (`subT`) | Exp-SID4 `relL2` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in t2_rows:
        m = metrics[key]
        fps = 1000.0 / m["ms_frame"] if m["ms_frame"] else 0.0
        md.append(
            f"| `{label}` | {m['params']:,d} | {m['ms_frame']:.2f} | {fps:.0f} | "
            f"{m['id_opd_subT']:.4f} | {m['usaf_opd_subT']:.4f} | {m['led_opd_subT']:.4f} | {m['sid4_rel_mean']:.4f} |"
        )

    md += ["\n## Test-ID OPD (`subT`) vs. Photon Budget\n", "| Method | Noiseless | 20,000 | 5,000 | 2,000 |", "|---|---:|---:|---:|---:|"]
    for rname in ["QLSI-FTP", "ResUNet-Sup", "ResUNet-FTP", "ConjSS-QLSI", "ConjSS-NAFNet", "ConjSS-SwinIR"]:
        b = metrics[rname]["id_bud_subT"]
        md.append(f"| `{rname}` | {_fmt(b.get(0))} | {_fmt(b.get(20000))} | {_fmt(b.get(5000))} | {_fmt(b.get(2000))} |")

    with open(os.path.join(res_dir, "ol_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # Generate diagnostic plots
    fig2, axes2 = plt.subplots(1, 5, figsize=(17, 3.4), dpi=200)
    idx_u = 0
    gt_u = gt_detilt["usaf"][idx_u] * 1e9
    v_u = np.percentile(np.abs(gt_u), 99.5)
    panels_u = [
        ("USAF GT (nm)", gt_u),
        ("QLSI-FTP", vis_store["usaf_ftp"][idx_u] * 1e9),
        ("ResUNet-FTP (0 GT)", vis_store["usaf_ResUNet-FTP"][idx_u] * 1e9),
        ("ConjSS-QLSI (0 GT)", vis_store["usaf_ConjSS-QLSI"][idx_u] * 1e9),
    ]
    for ax, (title, img) in zip(axes2[:4], panels_u):
        im = ax.imshow(img[8:-8, 8:-8], cmap="RdBu_r", vmin=-v_u, vmax=v_u)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=axes2[3], fraction=0.046)

    ax_c = axes2[4]
    x_pos = np.arange(4)
    x_lbl = ["Noiseless", "20k", "5k", "2k"]
    bud_keys = [0, 20000, 5000, 2000]
    for rname, sty, col in [
        ("QLSI-FTP", "o--", "#666666"),
        ("ResUNet-FTP", "s:", "#d95f02"),
        ("ResUNet-Sup", "^-.", "#7570b3"),
        ("ConjSS-QLSI", "D-", "#1b9e77"),
    ]:
        ys = [metrics[rname]["id_bud_subT"].get(k, np.nan) for k in bud_keys]
        ax_c.plot(x_pos, ys, sty, color=col, lw=1.8, markersize=5, label=rname)
    ax_c.set_xticks(x_pos); ax_c.set_xticklabels(x_lbl, fontsize=9)
    ax_c.set_ylabel("Test-ID Rel. L2 OPD", fontsize=9)
    ax_c.set_title("Shot-Noise Robustness", fontsize=10)
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(fontsize=7.5, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig2_synthetic_usaf_noise.png"), bbox_inches="tight")
    plt.close(fig2)

    # Real hardware diagnostic figure
    fig3, axes3 = plt.subplots(2, 4, figsize=(16, 7.6), dpi=200)
    gt50 = vis_store["sid4_gt"]
    ftp50 = vis_store["sid4_ftp"]
    conj50 = vis_store["sid4_conj"]
    err50 = conj50 - gt50
    vm_s = np.nanpercentile(np.abs(gt50), 99.5)
    im0 = axes3[0, 0].imshow(gt50, cmap="viridis")
    axes3[0, 0].set_title("Exp-SID4 50V Ref dPHA (um)")
    plt.colorbar(im0, ax=axes3[0, 0], fraction=0.046)
    im1 = axes3[0, 1].imshow(ftp50, cmap="viridis")
    axes3[0, 1].set_title("Exp-SID4 50V QLSI-FTP")
    plt.colorbar(im1, ax=axes3[0, 1], fraction=0.046)
    im2 = axes3[0, 2].imshow(conj50, cmap="viridis")
    axes3[0, 2].set_title(f"Exp-SID4 50V ConjSS 0-shot\n(r={vis_store['sid4_conj_r']:.4f}, rel={vis_store['sid4_conj_rel']:.4f})")
    plt.colorbar(im2, ax=axes3[0, 2], fraction=0.046)
    ve = np.nanpercentile(np.abs(err50), 99)
    im3 = axes3[0, 3].imshow(err50, cmap="RdBu_r", vmin=-ve, vmax=ve)
    axes3[0, 3].set_title("Exp-SID4 50V Error (um)")
    plt.colorbar(im3, ax=axes3[0, 3], fraction=0.046)

    neu_ftp = vis_store["neu_ftp"]
    neu_conj = vis_store["neu_ConjSS-QLSI"]
    v_n = np.percentile(np.abs(neu_ftp * 1e9), 99.2)
    axes3[1, 0].imshow(neu_ftp * 1e9, cmap="inferno", vmin=-0.3 * v_n, vmax=v_n)
    axes3[1, 0].set_title("Exp-Neurons QLSI-FTP (512x512)")
    axes3[1, 1].imshow(neu_conj * 1e9, cmap="inferno", vmin=-0.3 * v_n, vmax=v_n)
    axes3[1, 1].set_title("Exp-Neurons ConjSS 0-shot (512x512)")
    zsl = slice(192, 320)
    axes3[1, 2].imshow(np.concatenate([neu_ftp[zsl, zsl] * 1e9, neu_conj[zsl, zsl] * 1e9], axis=1), cmap="inferno", vmin=-0.3 * v_n, vmax=v_n)
    axes3[1, 2].axvline(127.5, color="cyan", ls="--", lw=1.2)
    axes3[1, 2].set_title("Zoom 128x128: FTP (L) | ConjSS (R)")
    spec = np.log10(np.abs(np.fft.fftshift(np.fft.fft2(neu_conj - neu_conj.mean()))) + 1e-12)
    axes3[1, 3].imshow(spec, cmap="magma")
    th = np.linspace(0, 2 * np.pi, 256)
    rad = 512.0 / z_neu
    axes3[1, 3].plot(256 + rad * np.cos(th), 256 + rad * np.sin(th), "c--", lw=1.0, label="f0=1/zeta")
    axes3[1, 3].legend(loc="upper right", fontsize=8)
    axes3[1, 3].set_title(f"Neurons ConjSS 2D FFT\n(ring={metrics['ConjSS-QLSI']['neu_ring_ratio']/ring_ftp:.2f}x FTP)")
    for ax in axes3.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig3_real_hardware.png"), bbox_inches="tight")
    plt.close(fig3)
    print(f"\nDONE! Saved tables & figures to {res_dir}", flush=True)


if __name__ == "__main__":
    main()
