"""Train and evaluate the main ConjSS (ResUNet) model."""

from __future__ import annotations
import glob
import json
import os
import sys
import time
import numpy as np
import torch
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
    build_carrier_phases,
    build_ref_tensors,
    conj_ss_loss,
    count_params,
)
from run_ol_experiments import (
    carrier_ring_energy_ratio,
    infer_single_canonical,
    measure_latency_ms,
    pearson_masked,
    predict_gradients_batch,
    rel_l2,
    rel_zm,
)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res_dir = os.path.join(ROOT, "results")
    ckpt_dir = os.path.join(ROOT, "checkpoints", "self_supervised")
    metrics_path = os.path.join(res_dir, "ol_metrics.json")
    with open(metrics_path) as f:
        metrics = json.load(f)

    meta = np.load(os.path.join(ROOT, "data", "meta.npz"))
    Ref0 = meta["Ref0"].astype(np.float64)
    r9_id = calibrate_ref_9peaks(Ref0)
    alpha, p_px = float(meta["alpha"]), float(meta["p"])
    gamma, d0 = float(meta["gamma"]), float(meta["d0"])
    th1, th2 = build_carrier_phases(120, 120, (32, -24), (24, 32))

    train_npz = np.load(os.path.join(ROOT, "data", "train.npz"))
    val_npz = np.load(os.path.join(ROOT, "data", "val.npz"))
    test_id = np.load(os.path.join(ROOT, "data", "test_id.npz"))
    test_usaf = np.load(os.path.join(ROOT, "data", "test_usaf.npz"))
    test_led = np.load(os.path.join(ROOT, "data", "test_led.npz"))

    Ref_led = test_led["Ref_led"].astype(np.float64)
    r9_led = calibrate_ref_9peaks(Ref_led)
    ref_t_id = build_ref_tensors(r9_id, device)
    ref_t_led = build_ref_tensors(r9_led, device)

    I_tr = torch.from_numpy(np.ascontiguousarray(train_npz["I"].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)
    I_va = torch.from_numpy(np.ascontiguousarray(val_npz["I"].astype(np.float64) / r9_id["M_0"][None], dtype=np.float32)).to(device)

    torch.manual_seed(0)
    np.random.seed(0)
    model = ConjSSModel("ResUNet", th1, th2, use_diag=True, bw_w=0.80, bw_t=0.55, use_refdiff=True, res_bound=float(np.pi / 3.0)).to(device)
    proj_id = DCTHelmholtzProjector(120, 120, r9_id["zeta"], bw_w=0.80, bw_t=0.55).to(device)
    proj_led = DCTHelmholtzProjector(120, 120, r9_led["zeta"], bw_w=0.80, bw_t=0.55).to(device)

    n_ep, batch = 15, 16
    batches_per_ep = len(I_tr) // batch
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep * batches_per_ep, eta_min=2e-5)

    print(f"=== Refreshing ConjSS-QLSI (ResUNet, {count_params(model):,d} params, res_bound=pi/3, 15 ep w/ val_ss_loss) ===", flush=True)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    best_val = float("inf")
    best_ep = 1
    best_state = None
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(len(I_tr), device=device)
        tr_ls = []
        for bi in range(batches_per_ep):
            Ib = I_tr[perm[bi * batch : (bi + 1) * batch]]
            opt.zero_grad(set_to_none=True)
            I_hat, _, _, dWx, dWy, _, _, _ = model.forward_ss(Ib, proj_id, ref_t_id)
            loss = conj_ss_loss(I_hat, Ib, dWx, dWy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_ls.append(float(loss.item()))

        model.eval()
        v_ls = []
        with torch.no_grad():
            for vi in range(0, len(I_va), 32):
                Iv = I_va[vi : vi + 32]
                I_hat, _, _, dWx, dWy, _, _, _ = model.forward_ss(Iv, proj_id, ref_t_id)
                v_ls.append(float(conj_ss_loss(I_hat, Iv, dWx, dWy).item()) * len(Iv))
        val_loss = sum(v_ls) / float(len(I_va))
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  ep={ep:2d}/15 | train={np.mean(tr_ls):.6f} | val_ss={val_loss:.6f}{' *' if ep == best_ep else ''} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if device.type == "mps":
        torch.mps.synchronize()
    train_s = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    print(f"  Restored best_val checkpoint from epoch {best_ep} (val_ss={best_val:.6f}).", flush=True)

    torch.save(
        {"state_dict": best_state, "train_s": train_s, "name": "ConjSS-QLSI", "best_ep": best_ep, "best_val_ss": best_val},
        os.path.join(ckpt_dir, "ConjSS-QLSI.pt"),
    )

    # Evaluate on synthetic and real benchmarks
    ms = measure_latency_ms("ss", model, I_tr[0:1], proj_id, ref_t_id, device, float(r9_id["M_0"].mean()))
    gt_detilt = {
        "id": np.stack([remove_gt_tilt(test_id["opd"][i]) for i in range(200)], axis=0),
        "usaf": np.stack([remove_gt_tilt(test_usaf["opd"][i]) for i in range(200)], axis=0),
        "led": np.stack([remove_gt_tilt(test_led["opd"][i]) for i in range(200)], axis=0),
    }

    def _eval_syn(ds, ref_im, r9, proj, ref_t, detilt_arr):
        e_ns, e_sd, e_t = [], [], []
        bud_sd = {0: [], 20000: [], 5000: [], 2000: []}
        bud_ns = {0: [], 20000: [], 5000: [], 2000: []}
        vis0 = None
        for i0 in range(0, 200, 32):
            i1 = min(200, i0 + 32)
            gx_b, gy_b, t_b = predict_gradients_batch("ss", model, ds["I"][i0:i1].astype(np.float64), ref_im, r9, proj, ref_t, device)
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
                if j == 0:
                    vis0 = o_sd
        return float(np.mean(e_sd)), float(np.mean(e_ns)), float(np.mean(e_t)), {str(k): float(np.mean(v)) for k, v in bud_sd.items() if v}, {str(k): float(np.mean(v)) for k, v in bud_ns.items() if v}, vis0

    id_sd, id_ns, id_t, bud_sd, bud_ns, _ = _eval_syn(test_id, Ref0, r9_id, proj_id, ref_t_id, gt_detilt["id"])
    us_sd, us_ns, us_t, _, _, usaf_conj_0 = _eval_syn(test_usaf, Ref0, r9_id, proj_id, ref_t_id, gt_detilt["usaf"])
    ld_sd, ld_ns, ld_t, _, _, _ = _eval_syn(test_led, Ref_led, r9_led, proj_led, ref_t_led, gt_detilt["led"])

    # Exp-SID4 (24 real hardware frames, native 480x640)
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

    _, Ref_sc, fy_s, sw_s = canonicalize_pair(I_50_s, I_ref_s)
    r9_sc = calibrate_ref_9peaks(Ref_sc)
    cache_s = {
        "fy": fy_s, "sw": sw_s, "Ref_c": Ref_sc, "r9": r9_sc,
        "proj": DCTHelmholtzProjector(r9_sc["H"], r9_sc["W"], r9_sc["zeta"], bw_w=0.80, bw_t=0.55).to(device),
        "ref_t": build_ref_tensors(r9_sc, device),
    }
    r_s, e_s = [], []
    sid4_gt = sid4_ftp = sid4_conj = None
    sid4_r50 = sid4_rel50 = 0.0
    sid_tifs = sorted(p for p in glob.glob(os.path.join(sid_dir, "*.tif")) if os.path.basename(p) != "00_00_00_10.tif")
    for tp in sid_tifs:
        code = os.path.splitext(os.path.basename(tp))[0]
        Iv = np.array(Image.open(tp), dtype=np.float64) - 32768.0
        pv = np.loadtxt(os.path.join(sid_dir, f"PHA {code}.txt"))
        dp = pv - pha_ref
        mk = (pv != 0) & (pha_ref != 0)
        opd_v, _ = infer_single_canonical("ss", model, Iv, I_ref_s, alpha_sid4_unit, 1.0, device, sub_mean=True, cached_canon=cache_s)
        ds_v = opd_v.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4
        r, e = pearson_masked(ds_v, dp, mk)
        r_s.append(r); e_s.append(e)
        if code == "50_50_50_50":
            sid4_gt = np.where(mk, dp - dp[mk].mean(), np.nan)
            ftp_um = ftp_50_ds * kappa_sid4
            sid4_ftp = np.where(mk, ftp_um - ftp_um[mk].mean(), np.nan)
            sid4_conj = np.where(mk, ds_v - ds_v[mk].mean(), np.nan)
            sid4_r50, sid4_rel50 = r, e

    # Exp-Neurons (512x512)
    pl_dir = os.path.join(ROOT, "external_repos", "PhaseLAB", "examples", "all")
    Itf_neu = np.array(Image.open(os.path.join(pl_dir, "210924-neurons_0422.tif")), dtype=np.float64)[824:1336, 824:1336]
    Ref_neu = np.array(Image.open(os.path.join(pl_dir, "REF_20210924_11h_38min_405sec.tif")), dtype=np.float64)[824:1336, 824:1336]
    alpha_neu = 39e-6 / (4.0 * np.pi * 0.88e-3)
    ftp_neu_res = qlsi_ftp(Itf_neu, Ref_neu, gamma=39e-6, distance=0.88e-3, cam_px_size=6.5e-6, sub_mean=True)
    neu_ftp, z_neu = ftp_neu_res["OPD"], ftp_neu_res["calib"]["zeta"]
    ring_ftp = carrier_ring_energy_ratio(neu_ftp, z_neu)
    neu_conj, _ = infer_single_canonical("ss", model, Itf_neu, Ref_neu, alpha_neu, 6.5e-6, device, sub_mean=True)
    ring_conj = carrier_ring_energy_ratio(neu_conj, z_neu)

    metrics["ConjSS-QLSI"] = {
        "group": "Table1-Main", "gt_labels": "0 GT", "params": count_params(model), "train_s": train_s, "ms_frame": ms,
        "best_ep": best_ep,
        "id_opd_subT": id_sd, "id_opd_subF": id_ns, "id_t": id_t,
        "usaf_opd_subT": us_sd, "usaf_opd_subF": us_ns, "usaf_t": us_t,
        "led_opd_subT": ld_sd, "led_opd_subF": ld_ns, "led_t": ld_t,
        "sid4_r_mean": float(np.mean(r_s)), "sid4_r_med": float(np.median(r_s)),
        "sid4_rel_mean": float(np.mean(e_s)), "sid4_rel_med": float(np.median(e_s)),
        "neu_ring_ratio": ring_conj, "id_bud_subT": bud_sd, "id_bud_subF": bud_ns,
    }
    print(
        f"\n[Refreshed ConjSS-QLSI] {ms:.2f}ms | ID={id_sd:.4f}({id_ns:.4f}) | USAF={us_sd:.4f}({us_ns:.4f}) | "
        f"LED={ld_sd:.4f}({ld_ns:.4f}) | SID4 r={np.mean(r_s):.5f} rel={np.mean(e_s):.4f} (50V={sid4_rel50:.4f}) | NeuRing={ring_conj/ring_ftp:.2f}x",
        flush=True,
    )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Export summary table
    def _fmt(v, fmt="{:.4f}"):
        return "-" if v is None else fmt.format(v)

    t1_rows = ["Oracle-16PS", "QLSI-FTP", "ResUNet-Sup", "ResUNet-FTP", "ConjSS-QLSI", "w/o Diag-Peaks", "w/o Helmholtz-Proj", "w/o RefDiff-Base"]
    t2_rows = [("ResUNet (248k)", "ConjSS-QLSI"), ("NAFNet (251k)", "ConjSS-NAFNet"), ("SwinIR (249k)", "ConjSS-SwinIR")]
    md = [
        "# Optics Letters Experimental Summary (`FULL`)\n",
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
        sd_s = f"{_fmt(m.get('sid4_r_mean'))} / {_fmt(m.get('sid4_rel_mean'))}" if "sid4_r_mean" in m else "-"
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
        md.append(f"| `{rname}` | {_fmt(b.get('0'))} | {_fmt(b.get('20000'))} | {_fmt(b.get('5000'))} | {_fmt(b.get('2000'))} |")

    with open(os.path.join(res_dir, "ol_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # Diagnostic USAF + noise curve figure
    ftp_us0 = qlsi_ftp(test_usaf["I"][0].astype(float), Ref0, gamma=gamma, distance=d0, cam_px_size=p_px, sub_mean=False, calib=r9_id)
    usaf_ftp_0 = asdi_integrate(ftp_us0["dW_x"], ftp_us0["dW_y"], sub_mean=True)

    m_ftp = ConjSSModel("ResUNet", th1, th2, use_diag=True, bw_w=0.80, bw_t=0.55, use_refdiff=True).to(device)
    m_ftp.load_state_dict(torch.load(os.path.join(ckpt_dir, "ResUNet-FTP.pt"), map_location="cpu", weights_only=True)["state_dict"])
    gx_f, gy_f, _ = predict_gradients_batch("ftp_net", m_ftp, test_usaf["I"][0:1].astype(np.float64), Ref0, r9_id, proj_id, ref_t_id, device)
    usaf_ftpn_0 = asdi_integrate(gx_f[0], gy_f[0], sub_mean=True) * alpha * p_px

    fig2, axes2 = plt.subplots(1, 5, figsize=(17, 3.4), dpi=200)
    gt_u = gt_detilt["usaf"][0] * 1e9
    v_u = np.percentile(np.abs(gt_u), 99.5)
    for ax, (title, img) in zip(
        axes2[:4],
        [("USAF GT (nm)", gt_u), ("QLSI-FTP", usaf_ftp_0 * 1e9), ("ResUNet-FTP (0 GT)", usaf_ftpn_0 * 1e9), ("ConjSS-QLSI (0 GT)", usaf_conj_0 * 1e9)],
    ):
        im = ax.imshow(img[8:-8, 8:-8], cmap="RdBu_r", vmin=-v_u, vmax=v_u)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=axes2[3], fraction=0.046)

    ax_c = axes2[4]
    x_pos = np.arange(4)
    bud_keys = ["0", "20000", "5000", "2000"]
    for rname, sty, col in [("QLSI-FTP", "o--", "#666666"), ("ResUNet-FTP", "s:", "#d95f02"), ("ResUNet-Sup", "^-.", "#7570b3"), ("ConjSS-QLSI", "D-", "#1b9e77")]:
        ys = [metrics[rname]["id_bud_subT"].get(k, np.nan) for k in bud_keys]
        ax_c.plot(x_pos, ys, sty, color=col, lw=1.8, markersize=5, label=rname)
    ax_c.set_xticks(x_pos); ax_c.set_xticklabels(["Noiseless", "20k", "5k", "2k"], fontsize=9)
    ax_c.set_ylabel("Test-ID Rel. L2 OPD", fontsize=9); ax_c.set_title("Shot-Noise Robustness", fontsize=10)
    ax_c.grid(True, alpha=0.3); ax_c.legend(fontsize=7.5, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig2_synthetic_usaf_noise.png"), bbox_inches="tight")
    plt.close(fig2)

    # Diagnostic real-hardware figure
    fig3, axes3 = plt.subplots(2, 4, figsize=(16, 7.6), dpi=200)
    im0 = axes3[0, 0].imshow(sid4_gt, cmap="viridis"); axes3[0, 0].set_title("Exp-SID4 50V Ref dPHA (um)")
    plt.colorbar(im0, ax=axes3[0, 0], fraction=0.046)
    im1 = axes3[0, 1].imshow(sid4_ftp, cmap="viridis"); axes3[0, 1].set_title("Exp-SID4 50V QLSI-FTP")
    plt.colorbar(im1, ax=axes3[0, 1], fraction=0.046)
    im2 = axes3[0, 2].imshow(sid4_conj, cmap="viridis"); axes3[0, 2].set_title(f"Exp-SID4 50V ConjSS 0-shot\n(r={sid4_r50:.4f}, rel={sid4_rel50:.4f})")
    plt.colorbar(im2, ax=axes3[0, 2], fraction=0.046)
    err50 = sid4_conj - sid4_gt
    ve = np.nanpercentile(np.abs(err50), 99)
    im3 = axes3[0, 3].imshow(err50, cmap="RdBu_r", vmin=-ve, vmax=ve); axes3[0, 3].set_title("Exp-SID4 50V Error (um)")
    plt.colorbar(im3, ax=axes3[0, 3], fraction=0.046)

    v_n = np.percentile(np.abs(neu_ftp * 1e9), 99.2)
    axes3[1, 0].imshow(neu_ftp * 1e9, cmap="inferno", vmin=-0.3 * v_n, vmax=v_n); axes3[1, 0].set_title("Exp-Neurons QLSI-FTP (512x512)")
    axes3[1, 1].imshow(neu_conj * 1e9, cmap="inferno", vmin=-0.3 * v_n, vmax=v_n); axes3[1, 1].set_title("Exp-Neurons ConjSS 0-shot (512x512)")
    zsl = slice(192, 320)
    axes3[1, 2].imshow(np.concatenate([neu_ftp[zsl, zsl] * 1e9, neu_conj[zsl, zsl] * 1e9], axis=1), cmap="inferno", vmin=-0.3 * v_n, vmax=v_n)
    axes3[1, 2].axvline(127.5, color="cyan", ls="--", lw=1.2); axes3[1, 2].set_title("Zoom 128x128: FTP (L) | ConjSS (R)")
    spec = np.log10(np.abs(np.fft.fftshift(np.fft.fft2(neu_conj - neu_conj.mean()))) + 1e-12)
    axes3[1, 3].imshow(spec, cmap="magma")
    th = np.linspace(0, 2 * np.pi, 256); rad = 512.0 / z_neu
    axes3[1, 3].plot(256 + rad * np.cos(th), 256 + rad * np.sin(th), "c--", lw=1.0, label="f0=1/zeta")
    axes3[1, 3].legend(loc="upper right", fontsize=8)
    axes3[1, 3].set_title(f"Neurons ConjSS 2D FFT\n(ring={ring_conj/ring_ftp:.2f}x FTP)")
    for ax in axes3.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig3_real_hardware.png"), bbox_inches="tight")
    plt.close(fig3)
    print("DONE refreshing ConjSS-QLSI, tables, and figures.", flush=True)


if __name__ == "__main__":
    main()
