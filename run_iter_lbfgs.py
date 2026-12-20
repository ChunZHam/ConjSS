"""Per-frame deterministic Iter-LBFGS optimization baseline for ConjSS."""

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
    DCTHelmholtzProjector,
    _dct_baseband_phase,
    build_ref_tensors,
    conj_ss_loss,
)
from run_ol_experiments import (
    pearson_masked,
    rel_l2,
    rel_zm,
)


def _forward_from_u(
    u: torch.Tensor,
    phi_base_1: torch.Tensor,
    phi_base_2: torch.Tensor,
    T_0: torch.Tensor,
    proj: DCTHelmholtzProjector,
    ref_t: dict,
    res_bound: float = float(np.pi / 3.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate 9-peak forward synthesis and Helmholtz-projected gradients from parameter tensor u."""
    d1 = res_bound * torch.tanh(u[:, 0] / res_bound)
    d2 = res_bound * torch.tanh(u[:, 1] / res_bound)
    g1 = phi_base_1 + d1
    g2 = phi_base_2 + d2
    T_raw = F.relu(T_0 + 0.5 * torch.tanh(u[:, 2])) + 0.02

    cth, sth = ref_t["cth"], ref_t["sth"]
    gx = cth * g1 - sth * g2
    gy = sth * g1 + cth * g2
    T_lp, _, dW_x, dW_y = proj(gx, gy, T_raw)

    p1 = cth * dW_x + sth * dW_y
    p2 = -sth * dW_x + cth * dW_y
    c1, s1 = torch.cos(p1), torch.sin(p1)
    c2, s2 = torch.cos(p2), torch.sin(p2)
    cp, sp = c1 * c2 - s1 * s2, c1 * s2 + s1 * c2
    cm, sm = c1 * c2 + s1 * s2, s1 * c2 - c1 * s2
    re_mod = (
        ((c1 - 1.0) * ref_t["M1r"] - s1 * ref_t["M1i"])
        + ((c2 - 1.0) * ref_t["M2r"] - s2 * ref_t["M2i"])
        + ((cp - 1.0) * ref_t["Mpr"] - sp * ref_t["Mpi"])
        + ((cm - 1.0) * ref_t["Mmr"] - sm * ref_t["Mmi"])
    )
    I_hat = T_lp * (ref_t["I_ref_norm"] + 2.0 * re_mod)
    return I_hat, T_lp, dW_x, dW_y


def solve_iter_lbfgs(
    I_norm_single: torch.Tensor,
    proj: DCTHelmholtzProjector,
    ref_t: dict,
    max_iter: int = 30,
    history_size: int = 10,
    lam_tv: float = 2e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Optimize single frame `(1, H, W)` via L-BFGS (Strong Wolfe).
    Returns `(dWx, dWy, T_lp, init_loss, final_loss)` as numpy arrays / floats.
    """
    _, H, W = I_norm_single.shape
    with torch.no_grad():
        phi_base_1, phi_base_2, T_0 = _dct_baseband_phase(I_norm_single, proj, ref_t)
        I_hat0, T_lp0, dWx0, dWy0 = _forward_from_u(
            torch.zeros((1, 3, H, W), device=I_norm_single.device, dtype=I_norm_single.dtype),
            phi_base_1, phi_base_2, T_0, proj, ref_t,
        )
        init_loss = float(conj_ss_loss(I_hat0, I_norm_single, dWx0, dWy0, lam_tv=lam_tv).item())

    u = torch.zeros((1, 3, H, W), device=I_norm_single.device, dtype=I_norm_single.dtype, requires_grad=True)
    opt = torch.optim.LBFGS(
        [u],
        lr=1.0,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )

    best = {"loss": init_loss, "u": u.detach().clone()}

    def closure():
        opt.zero_grad()
        I_hat, _, dWx, dWy = _forward_from_u(u, phi_base_1, phi_base_2, T_0, proj, ref_t)
        loss = conj_ss_loss(I_hat, I_norm_single, dWx, dWy, lam_tv=lam_tv)
        loss.backward()
        lv = float(loss.detach().item())
        if np.isfinite(lv) and lv < best["loss"]:
            best["loss"] = lv
            best["u"] = u.detach().clone()
        return loss

    opt.step(closure)

    with torch.no_grad():
        u_eval = u if (torch.isfinite(u).all() and best["loss"] <= init_loss) else best["u"]
        if not torch.isfinite(u_eval).all():
            u_eval = best["u"]
        I_hat_f, T_lp_f, dWx_f, dWy_f = _forward_from_u(u_eval, phi_base_1, phi_base_2, T_0, proj, ref_t)
        cand_loss = float(conj_ss_loss(I_hat_f, I_norm_single, dWx_f, dWy_f, lam_tv=lam_tv).item())
        if not np.isfinite(cand_loss) or cand_loss > best["loss"]:
            _, T_lp_f, dWx_f, dWy_f = _forward_from_u(best["u"], phi_base_1, phi_base_2, T_0, proj, ref_t)
            cand_loss = best["loss"]

    return (
        dWx_f[0].detach().cpu().numpy(),
        dWy_f[0].detach().cpu().numpy(),
        T_lp_f[0].detach().cpu().numpy(),
        init_loss,
        cand_loss,
    )


def run_val_convergence_check(val_I_norm: torch.Tensor, proj_id, ref_t_id, device: torch.device) -> int:
    print("\n=== Convergence Check on First 16 Unlabeled Validation Frames ===", flush=True)
    results = {}
    for mi in (15, 25, 40):
        init_losses, final_losses = [], []
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for i in range(16):
            _, _, _, l0, l1 = solve_iter_lbfgs(val_I_norm[i : i + 1], proj_id, ref_t_id, max_iter=mi)
            init_losses.append(l0)
            final_losses.append(l1)
        if device.type == "mps":
            torch.mps.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 16.0
        results[mi] = (float(np.mean(init_losses)), float(np.mean(final_losses)), dt_ms)
        print(f"  max_iter={mi:2d}: init_L={results[mi][0]:.6e} -> final_L={results[mi][1]:.6e} | {dt_ms:.1f} ms/frame", flush=True)

    # Select iteration budget from validation convergence
    l15, l25, l40 = results[15][1], results[25][1], results[40][1]
    rel_drop_25_40 = (l25 - l40) / max(abs(l25), 1e-12)
    chosen = 30 if rel_drop_25_40 < 0.02 else 40
    print(f"  Relative loss drop 25->40 = {rel_drop_25_40 * 100:.2f}%, selected max_iter={chosen}", flush=True)
    return chosen


def measure_lbfgs_latency(sample_10: torch.Tensor, proj_id, ref_t_id, device: torch.device, max_iter: int) -> float:
    for i in range(2):
        solve_iter_lbfgs(sample_10[i : i + 1], proj_id, ref_t_id, max_iter=max_iter)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for i in range(len(sample_10)):
        solve_iter_lbfgs(sample_10[i : i + 1], proj_id, ref_t_id, max_iter=max_iter)
    if device.type == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / len(sample_10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_iter", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res_dir = os.path.join(ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)

    meta = np.load(os.path.join(ROOT, "data", "meta.npz"))
    Ref0 = meta["Ref0"].astype(np.float64)
    r9_id = calibrate_ref_9peaks(Ref0)
    alpha, p_px = float(meta["alpha"]), float(meta["p"])

    val_npz = np.load(os.path.join(ROOT, "data", "val.npz"))
    test_id = np.load(os.path.join(ROOT, "data", "test_id.npz"))
    test_usaf = np.load(os.path.join(ROOT, "data", "test_usaf.npz"))
    test_led = np.load(os.path.join(ROOT, "data", "test_led.npz"))

    Ref_led = test_led["Ref_led"].astype(np.float64)
    r9_led = calibrate_ref_9peaks(Ref_led)
    ref_t_id = build_ref_tensors(r9_id, device)
    ref_t_led = build_ref_tensors(r9_led, device)
    proj_id = DCTHelmholtzProjector(120, 120, r9_id["zeta"], bw_w=0.80, bw_t=0.55).to(device)
    proj_led = DCTHelmholtzProjector(120, 120, r9_led["zeta"], bw_w=0.80, bw_t=0.55).to(device)

    I_va = torch.from_numpy(np.ascontiguousarray(val_npz["I"].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)

    max_iter = args.max_iter if args.max_iter is not None else run_val_convergence_check(I_va, proj_id, ref_t_id, device)

    n_eval_syn = 16 if args.smoke else 200
    print(f"\n=== Running Iter-LBFGS (max_iter={max_iter}, device={device}, n_eval_syn={n_eval_syn}) ===", flush=True)

    gt_detilt = {
        "id": np.stack([remove_gt_tilt(test_id["opd"][i]) for i in range(n_eval_syn)], axis=0),
        "usaf": np.stack([remove_gt_tilt(test_usaf["opd"][i]) for i in range(n_eval_syn)], axis=0),
        "led": np.stack([remove_gt_tilt(test_led["opd"][i]) for i in range(n_eval_syn)], axis=0),
    }

    # Latency benchmark on MPS & CPU (120x120)
    I_id_norm = torch.from_numpy(np.ascontiguousarray(test_id["I"][:n_eval_syn].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)
    ms_mps = measure_lbfgs_latency(I_id_norm[:10], proj_id, ref_t_id, device, max_iter=max_iter)

    cpu_dev = torch.device("cpu")
    proj_cpu = DCTHelmholtzProjector(120, 120, r9_id["zeta"], bw_w=0.80, bw_t=0.55).to(cpu_dev)
    ref_t_cpu = build_ref_tensors(r9_id, cpu_dev)
    I_cpu_10 = I_id_norm[:10].cpu()
    t_cpu0 = time.perf_counter()
    for i in range(3):
        solve_iter_lbfgs(I_cpu_10[i : i + 1], proj_cpu, ref_t_cpu, max_iter=max_iter)
    ms_cpu = (time.perf_counter() - t_cpu0) * 1000.0 / 3.0
    print(f"  Latency 120x120: MPS={ms_mps:.2f} ms/frame ({1000.0/ms_mps:.2f} fps) | CPU={ms_cpu:.2f} ms/frame ({1000.0/ms_cpu:.2f} fps)", flush=True)

    def _eval_syn(name_tag: str, ds, r9, proj, ref_t, detilt_arr):
        e_ns, e_sd, e_t = [], [], []
        bud_sd = {0: [], 20000: [], 5000: [], 2000: []}
        bud_ns = {0: [], 20000: [], 5000: [], 2000: []}
        I_norm_all = torch.from_numpy(np.ascontiguousarray(ds["I"][:n_eval_syn].astype(np.float64) / r9["M_0"][None], dtype=np.float32)).to(device)
        t_s = time.perf_counter()
        for j in range(n_eval_syn):
            dWx, dWy, t_lp, _, _ = solve_iter_lbfgs(I_norm_all[j : j + 1], proj, ref_t, max_iter=max_iter)
            o_ns = asdi_integrate(dWx, dWy, sub_mean=False) * alpha * p_px
            o_sd = asdi_integrate(dWx, dWy, sub_mean=True) * alpha * p_px
            v_ns = rel_zm(o_ns, ds["opd"][j])
            v_sd = rel_zm(o_sd, detilt_arr[j])
            e_ns.append(v_ns)
            e_sd.append(v_sd)
            e_t.append(rel_l2(t_lp, ds["T"][j]))
            if "budget" in ds.files and int(ds["budget"][j]) in bud_sd:
                bud_sd[int(ds["budget"][j])].append(v_sd)
                bud_ns[int(ds["budget"][j])].append(v_ns)
        print(f"  [{name_tag}] subT={np.mean(e_sd):.4f} subF={np.mean(e_ns):.4f} T={np.mean(e_t):.4f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        return (
            float(np.mean(e_sd)),
            float(np.mean(e_ns)),
            float(np.mean(e_t)),
            {str(k): float(np.mean(v)) for k, v in bud_sd.items() if v},
            {str(k): float(np.mean(v)) for k, v in bud_ns.items() if v},
        )

    id_sd, id_ns, id_t, bud_sd, bud_ns = _eval_syn("Test-ID", test_id, r9_id, proj_id, ref_t_id, gt_detilt["id"])
    us_sd, us_ns, us_t, _, _ = _eval_syn("Test-USAF", test_usaf, r9_id, proj_id, ref_t_id, gt_detilt["usaf"])
    ld_sd, ld_ns, ld_t, _, _ = _eval_syn("Test-LED", test_led, r9_led, proj_led, ref_t_led, gt_detilt["led"])

    # Exp-SID4 evaluation (24 frames, 480x640)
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

    _, Ref_c, fy, sw = canonicalize_pair(I_50_s, I_ref_s)
    r9_sid = calibrate_ref_9peaks(Ref_c)
    Hc, Wc = Ref_c.shape
    proj_sid = DCTHelmholtzProjector(Hc, Wc, r9_sid["zeta"], bw_w=0.80, bw_t=0.55).to(device)
    ref_t_sid = build_ref_tensors(r9_sid, device)

    sid_tifs = sorted(p for p in glob.glob(os.path.join(sid_dir, "*.tif")) if os.path.basename(p) != "00_00_00_10.tif")
    r_s, e_s = [], []
    t_sid0 = time.perf_counter()
    for tp in sid_tifs:
        code = os.path.splitext(os.path.basename(tp))[0]
        I_v = np.array(Image.open(tp), dtype=np.float64) - 32768.0
        pha_v = np.loadtxt(os.path.join(sid_dir, f"PHA {code}.txt"))
        d_pha = pha_v - pha_ref
        mask = (pha_v != 0) & (pha_ref != 0)

        I_c = np.flip(I_v, axis=0) if fy else I_v
        if sw:
            I_c = I_c.T
        I_c = np.ascontiguousarray(I_c)
        I_c_norm = torch.from_numpy((I_c / r9_sid["M_0"]).astype(np.float32))[None].to(device)
        dWx, dWy, _, _, _ = solve_iter_lbfgs(I_c_norm, proj_sid, ref_t_sid, max_iter=max_iter)
        opd_c = asdi_integrate(dWx, dWy, sub_mean=True) * alpha_sid4_unit * 1.0
        opd_v = uncanonicalize_map(opd_c, fy, sw)
        ds_v = opd_v.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4
        r, e = pearson_masked(ds_v, d_pha, mask)
        r_s.append(r)
        e_s.append(e)

    print(f"  [Exp-SID4] r_mean={np.mean(r_s):.5f} rel_mean={np.mean(e_s):.4f} ({time.perf_counter()-t_sid0:.1f}s)", flush=True)

    out = {
        "method": "Iter-LBFGS",
        "params": 0,
        "max_iter": max_iter,
        "history_size": 10,
        "line_search": "strong_wolfe",
        "device": str(device),
        "ms_frame_mps": ms_mps,
        "fps_mps": 1000.0 / ms_mps,
        "ms_frame_cpu": ms_cpu,
        "fps_cpu": 1000.0 / ms_cpu,
        "id_opd_subT": id_sd,
        "id_opd_subF": id_ns,
        "id_t": id_t,
        "id_bud_subT": bud_sd,
        "id_bud_subF": bud_ns,
        "usaf_opd_subT": us_sd,
        "usaf_opd_subF": us_ns,
        "usaf_t": us_t,
        "led_opd_subT": ld_sd,
        "led_opd_subF": ld_ns,
        "led_t": ld_t,
        "sid4_r_mean": float(np.mean(r_s)),
        "sid4_r_med": float(np.median(r_s)),
        "sid4_rel_mean": float(np.mean(e_s)),
        "sid4_rel_med": float(np.median(e_s)),
    }

    out_path = os.path.join(res_dir, "iter_lbfgs_metrics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved metrics to {out_path}", flush=True)

    # Update summary table
    tables_path = os.path.join(res_dir, "ol_tables.md")
    if os.path.exists(tables_path):
        with open(tables_path, "r") as f:
            txt = f.read()
        row = f"| `Iter-LBFGS` (0 neural) | 0 | {ms_mps:.2f} | {1000.0/ms_mps:.2f} | {id_sd:.4f} | {us_sd:.4f} | {ld_sd:.4f} | {np.mean(e_s):.4f} |"
        lines = [ln for ln in txt.splitlines() if not ln.startswith("| `Iter-LBFGS`")]
        new_lines = []
        inserted = False
        for ln in lines:
            new_lines.append(ln)
            if ln.startswith("| `SwinIR"):
                new_lines.append(row)
                inserted = True
        if not inserted:
            new_lines.append(row)
        with open(tables_path, "w") as f:
            f.write("\n".join(new_lines) + "\n")
        print(f"Updated {tables_path}", flush=True)


if __name__ == "__main__":
    main()
