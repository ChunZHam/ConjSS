"""Generate publication figures (Figs. 2-4) from saved checkpoints and datasets."""

from __future__ import annotations
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from qlsi_physics import (
    asdi_integrate,
    calibrate_ref_9peaks,
    canonicalize_pair,
    qlsi_ftp,
    remove_gt_tilt,
)
from qlsi_models import (
    ConjSSModel,
    DCTHelmholtzProjector,
    SupervisedModel,
    build_carrier_phases,
    build_ref_tensors,
)
from run_ol_experiments import (
    infer_single_canonical,
    predict_gradients_batch,
)


def gauss_lp(img: np.ndarray, sigma: float = 100.0) -> np.ndarray:
    """Exact reflect-padded Gaussian low-pass filter in pure NumPy."""
    p = min(img.shape[0] // 2, int(sigma))
    ip = np.pad(img, p, mode="reflect")
    H, W = ip.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    G = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    out = np.fft.ifft2(np.fft.fft2(ip) * G).real
    return out[p : H - p, p : W - p]


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 1.8,
    })


def style_cell(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_edgecolor("#1a1a1a")


def render_3x5_opd_err_table(
    rows_data: list[dict],
    col_headers: list[str],
    opd_cmap: str,
    opd_lim: tuple[float, float],
    opd_ticks: list[float],
    opd_label: str,
    err_lim: tuple[float, float],
    err_ticks: list[float],
    err_label: str,
    out_path: str,
    nan_color: str = "#dcdcdc",
):
    """Render a 3x5 comparison grid with OPD maps and absolute error panels."""
    setup_rc()
    fig = plt.figure(figsize=(3.50, 2.54), dpi=600)
    gs = GridSpec(
        4, 5, figure=fig,
        height_ratios=[1.0, 1.0, 1.0, 0.085],
        left=0.062, right=0.992, top=0.932, bottom=0.130,
        wspace=0.048, hspace=0.052,
    )

    cmap_opd = plt.get_cmap(opd_cmap).copy()
    cmap_opd.set_bad(color=nan_color)
    cmap_err = plt.get_cmap("magma").copy()
    cmap_err.set_bad(color=nan_color)

    im_opd = None
    im_err = None

    for r, row in enumerate(rows_data):
        maps = [row["gt"], row["ftp"], row["conj"], row["err_ftp"], row["err_conj"]]
        for c, arr in enumerate(maps):
            ax = fig.add_subplot(gs[r, c])
            if c < 3:
                im_opd = ax.imshow(
                    arr, cmap=cmap_opd, vmin=opd_lim[0], vmax=opd_lim[1],
                    interpolation="nearest",
                )
            else:
                im_err = ax.imshow(
                    arr, cmap=cmap_err, vmin=err_lim[0], vmax=err_lim[1],
                    interpolation="nearest",
                )
            style_cell(ax)
            if r == 0:
                ax.set_title(col_headers[c], fontsize=6.4, pad=3.0, fontweight="normal")
            if c == 0:
                ax.set_ylabel(row["label"], fontsize=6.5, labelpad=3.2, fontweight="normal")

    # Bottom shared horizontal colorbars
    pos_c0 = fig.add_subplot(gs[3, 0:3]).get_position()
    fig.delaxes(fig.axes[-1])
    pos_c1 = fig.add_subplot(gs[3, 3:5]).get_position()
    fig.delaxes(fig.axes[-1])

    y_cb = pos_c0.y0 - 0.018
    h_cb = 0.027
    cax_opd = fig.add_axes([pos_c0.x0 + 0.020, y_cb, pos_c0.width - 0.040, h_cb])
    cb1 = fig.colorbar(im_opd, cax=cax_opd, orientation="horizontal", ticks=opd_ticks)
    cb1.ax.tick_params(labelsize=5.8, length=1.8, width=0.5, pad=1.5)
    cb1.outline.set_linewidth(0.55)
    cb1.set_label(opd_label, fontsize=6.2, labelpad=1.8)

    cax_err = fig.add_axes([pos_c1.x0 + 0.018, y_cb, pos_c1.width - 0.030, h_cb])
    cb2 = fig.colorbar(im_err, cax=cax_err, orientation="horizontal", ticks=err_ticks)
    cb2.ax.tick_params(labelsize=5.8, length=1.8, width=0.5, pad=1.5)
    cb2.outline.set_linewidth(0.55)
    cb2.set_label(err_label, fontsize=6.2, labelpad=1.8)

    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def render_neurons_table(
    rows_data: list[dict],
    col_headers: list[str],
    opd_lim: tuple[float, float],
    opd_ticks: list[float],
    diff_lim: tuple[float, float],
    diff_ticks: list[float],
    out_path: str,
):
    """Render a 3x5 live-neuron comparison grid with split OPD and |dOPD| vs. FTP panels."""
    setup_rc()
    fig = plt.figure(figsize=(3.50, 2.54), dpi=600)
    gs = GridSpec(
        4, 5, figure=fig,
        height_ratios=[1.0, 1.0, 1.0, 0.085],
        left=0.062, right=0.992, top=0.932, bottom=0.130,
        wspace=0.048, hspace=0.052,
    )

    im_int = None
    im_opd = None
    im_diff = None

    for r, row in enumerate(rows_data):
        ftp_arr = row["ftp"]
        H, W = ftp_arr.shape
        mid = W // 2
        cols = [
            ("int", row["itf"], None),
            ("opd_full", ftp_arr, None),
            ("split", row["sup"], np.abs(row["sup"] - ftp_arr)),
            ("split", row["nodiag"], np.abs(row["nodiag"] - ftp_arr)),
            ("split", row["conj"], np.abs(row["conj"] - ftp_arr)),
        ]
        for c, (kind, arr, diff_arr) in enumerate(cols):
            ax = fig.add_subplot(gs[r, c])
            if kind == "int":
                im_int = ax.imshow(
                    arr, cmap="gray", vmin=0.0, vmax=1.0,
                    interpolation="nearest",
                )
            elif kind == "opd_full":
                im_opd = ax.imshow(
                    arr, cmap="inferno", vmin=opd_lim[0], vmax=opd_lim[1],
                    interpolation="nearest",
                )
            else:
                # Split panel: left OPD, right |dOPD| vs. FTP
                rmask = np.broadcast_to(np.arange(W)[None, :] >= mid, (H, W))
                left_arr = np.ma.masked_where(rmask, arr)
                right_arr = np.ma.masked_where(~rmask, diff_arr)
                im_opd = ax.imshow(
                    left_arr, cmap="inferno", vmin=opd_lim[0], vmax=opd_lim[1],
                    interpolation="nearest",
                )
                im_diff = ax.imshow(
                    right_arr, cmap="magma", vmin=diff_lim[0], vmax=diff_lim[1],
                    interpolation="nearest",
                )
                ax.axvline(mid - 0.5, color="#e6e6e6", lw=0.45, ls="--", alpha=0.85)
            style_cell(ax)
            if r == 0:
                ax.set_title(col_headers[c], fontsize=6.2, pad=3.0, fontweight="normal")
            if c == 0:
                ax.set_ylabel(row["label"], fontsize=6.5, labelpad=3.2, fontweight="normal")

    pos_c0 = fig.add_subplot(gs[3, 0:1]).get_position()
    fig.delaxes(fig.axes[-1])
    pos_c1 = fig.add_subplot(gs[3, 1:3]).get_position()
    fig.delaxes(fig.axes[-1])
    pos_c2 = fig.add_subplot(gs[3, 3:5]).get_position()
    fig.delaxes(fig.axes[-1])

    y_cb = pos_c0.y0 - 0.018
    h_cb = 0.027

    cax_int = fig.add_axes([pos_c0.x0 + 0.004, y_cb, pos_c0.width - 0.008, h_cb])
    cb1 = fig.colorbar(im_int, cax=cax_int, orientation="horizontal", ticks=[0.0, 1.0])
    cb1.ax.set_xticklabels(["0", "1"])
    cb1.ax.tick_params(labelsize=5.7, length=1.8, width=0.5, pad=1.5)
    cb1.outline.set_linewidth(0.55)
    cb1.set_label("Intensity", fontsize=6.1, labelpad=1.8)

    cax_opd = fig.add_axes([pos_c1.x0 + 0.026, y_cb, pos_c1.width - 0.040, h_cb])
    cb2 = fig.colorbar(im_opd, cax=cax_opd, orientation="horizontal", ticks=opd_ticks)
    cb2.ax.tick_params(labelsize=5.7, length=1.8, width=0.5, pad=1.5)
    cb2.outline.set_linewidth(0.55)
    cb2.set_label("OPD (nm)", fontsize=6.1, labelpad=1.8)

    cax_diff = fig.add_axes([pos_c2.x0 + 0.014, y_cb, pos_c2.width - 0.028, h_cb])
    cb3 = fig.colorbar(im_diff, cax=cax_diff, orientation="horizontal", ticks=diff_ticks)
    cb3.ax.tick_params(labelsize=5.7, length=1.8, width=0.5, pad=1.5)
    cb3.outline.set_linewidth(0.55)
    cb3.set_label("|ΔOPD| vs. FTP (nm)", fontsize=6.1, labelpad=1.8)

    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res_dir = os.path.join(ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)

    meta = np.load(os.path.join(ROOT, "data", "meta.npz"))
    Ref0 = meta["Ref0"].astype(np.float64)
    r9_id = calibrate_ref_9peaks(Ref0)
    alpha, p_px = float(meta["alpha"]), float(meta["p"])
    gamma, d0 = float(meta["gamma"]), float(meta["d0"])
    th1, th2 = build_carrier_phases(120, 120, (32, -24), (24, 32))

    # Load final trained checkpoints
    m_conj = ConjSSModel(
        "ResUNet", th1, th2, use_diag=True, bw_w=0.80, bw_t=0.55,
        use_refdiff=True, res_bound=float(np.pi / 3.0),
    ).to(device)
    m_conj.load_state_dict(
        torch.load(os.path.join(ROOT, "checkpoints", "self_supervised", "ConjSS-QLSI.pt"), map_location=device)["state_dict"]
    )
    m_conj.eval()

    m_sup, _ = SupervisedModel.from_checkpoint(
        "ResUNet", os.path.join(ROOT, "checkpoints", "supervised", "ResUNet_Sup.pt"), th1, th2, device
    )
    m_sup.eval()

    m_nodiag = ConjSSModel(
        "ResUNet", th1, th2, use_diag=False, bw_w=0.80, bw_t=0.55, use_refdiff=True
    ).to(device)
    m_nodiag.load_state_dict(
        torch.load(os.path.join(ROOT, "checkpoints", "self_supervised", "w_o_Diag-Peaks.pt"), map_location=device)["state_dict"]
    )
    m_nodiag.eval()

    # Fig. 2: Synthetic benchmarks
    syn_specs = [
        ("Test-ID",   "test_id",   10),
        ("Test-USAF", "test_usaf", 17),
        ("Test-LED",  "test_led",  153),
    ]
    syn_rows = []
    for label, ds_name, idx in syn_specs:
        ds = np.load(os.path.join(ROOT, "data", f"{ds_name}.npz"))
        ref_im = ds["Ref_led"].astype(np.float64) if ds_name == "test_led" else Ref0
        r9 = calibrate_ref_9peaks(ref_im)
        proj = DCTHelmholtzProjector(120, 120, r9["zeta"], bw_w=0.80, bw_t=0.55).to(device)
        ref_t = build_ref_tensors(r9, device)

        gt = remove_gt_tilt(ds["opd"][idx]) * 1e9
        gt = gt - gt.mean()

        ftp_opd = qlsi_ftp(
            ds["I"][idx].astype(float), ref_im, gamma=gamma, distance=d0,
            cam_px_size=p_px, sub_mean=True, calib=r9,
        )["OPD"] * 1e9
        ftp_opd = ftp_opd - ftp_opd.mean()

        gx, gy, _ = predict_gradients_batch(
            "ss", m_conj, ds["I"][idx : idx + 1].astype(np.float64), ref_im, r9, proj, ref_t, device
        )
        conj_opd = asdi_integrate(gx[0], gy[0], sub_mean=True) * alpha * p_px * 1e9
        conj_opd = conj_opd - conj_opd.mean()

        syn_rows.append({
            "label": label,
            "gt": gt,
            "ftp": ftp_opd,
            "conj": conj_opd,
            "err_ftp": np.abs(ftp_opd - gt),
            "err_conj": np.abs(conj_opd - gt),
        })

    render_3x5_opd_err_table(
        rows_data=syn_rows,
        col_headers=["Ground truth", "QLSI-FTP", "ConjSS", "FTP error", "ConjSS error"],
        opd_cmap="viridis",
        opd_lim=(-120.0, 120.0),
        opd_ticks=[-120, -60, 0, 60, 120],
        opd_label="OPD (nm)",
        err_lim=(0.0, 36.0),
        err_ticks=[0, 12, 24, 36],
        err_label="Abs. error (nm)",
        out_path=os.path.join(res_dir, "fig2_synthetic_comparison.png"),
    )

    # Fig. 3: Exp-SID4 SmartLens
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

    _, Ref_c, fy, sw = canonicalize_pair(I_50_s, I_ref_s)
    r9_c = calibrate_ref_9peaks(Ref_c)
    Hc, Wc = Ref_c.shape
    cache_sid4 = {
        "fy": fy, "sw": sw, "Ref_c": Ref_c, "r9": r9_c,
        "proj": DCTHelmholtzProjector(Hc, Wc, r9_c["zeta"], bw_w=0.80, bw_t=0.55).to(device),
        "ref_t": build_ref_tensors(r9_c, device),
    }

    sid_specs = [
        ("Sym. 40 V",  "40_40_40_40"),
        ("Sym. 30 V",  "30_30_30_30"),
        ("Asym. 30 V", "30_00_00_00"),
    ]
    sid_rows = []
    for label, code in sid_specs:
        I_v = np.array(Image.open(os.path.join(sid_dir, f"{code}.tif")), dtype=np.float64) - 32768.0
        pha_v = np.loadtxt(os.path.join(sid_dir, f"PHA {code}.txt"))
        d_pha = pha_v - pha_ref
        mask = (pha_v != 0) & (pha_ref != 0)

        f_opd = qlsi_ftp(I_v, I_ref_s, gamma=1.0, distance=1.0, cam_px_size=1.0, sub_mean=True, calib=cal_sid4)["OPD"]
        f_ds = f_opd.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4

        c_opd, _ = infer_single_canonical(
            "ss", m_conj, I_v, I_ref_s, 1.0 / (4.0 * np.pi), 1.0, device,
            sub_mean=True, bw_w=0.80, bw_t=0.55, cached_canon=cache_sid4,
        )
        c_ds = c_opd.reshape(120, 4, 160, 4).mean(axis=(1, 3)) * kappa_sid4

        gt_m = np.where(mask, d_pha - d_pha[mask].mean(), np.nan)
        ftp_m = np.where(mask, f_ds - f_ds[mask].mean(), np.nan)
        conj_m = np.where(mask, c_ds - c_ds[mask].mean(), np.nan)

        # Center 120x120 square aperture crop [:, 20:140]
        sl = (slice(None), slice(20, 140))
        sid_rows.append({
            "label": label,
            "gt": gt_m[sl],
            "ftp": ftp_m[sl],
            "conj": conj_m[sl],
            "err_ftp": np.abs(ftp_m - gt_m)[sl],
            "err_conj": np.abs(conj_m - gt_m)[sl],
        })

    render_3x5_opd_err_table(
        rows_data=sid_rows,
        col_headers=["SID4 ref.", "QLSI-FTP", "ConjSS", "FTP error", "ConjSS error"],
        opd_cmap="viridis",
        opd_lim=(-1.0, 4.0),
        opd_ticks=[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
        opd_label="ΔOPD (µm)",
        err_lim=(0.0, 0.20),
        err_ticks=[0.0, 0.1, 0.2],
        err_label="Abs. error (µm)",
        out_path=os.path.join(res_dir, "fig3_sid4_comparison.png"),
    )

    # Fig. 4: Exp-Neurons
    pl_dir = os.path.join(ROOT, "external_repos", "PhaseLAB", "examples", "all")
    Itf_full = np.array(Image.open(os.path.join(pl_dir, "210924-neurons_0422.tif")), dtype=np.float64)
    Ref_full = np.array(Image.open(os.path.join(pl_dir, "REF_20210924_11h_38min_405sec.tif")), dtype=np.float64)
    dist_neu = 8.66682e-4
    alpha_neu = 39e-6 / (4.0 * np.pi * dist_neu)

    neu_specs = [
        ("Soma",     992,  448, 384, 96, 96, 192),
        ("Synapse", 1344, 1104, 384, 96, 96, 192),
        ("Neurites", 704, 1712, 384, 96, 96, 192),
    ]
    neu_rows = []
    for label, y0, x0, sz, cy, cx, csz in neu_specs:
        Itf = Itf_full[y0 : y0 + sz, x0 : x0 + sz]
        Ref = Ref_full[y0 : y0 + sz, x0 : x0 + sz]

        f_res = qlsi_ftp(Itf, Ref, gamma=39e-6, distance=dist_neu, cam_px_size=6.5e-6, sub_mean=True)
        o_ftp_raw = -f_res["OPD"] * 1e9
        # Shared dish-meniscus background subtraction and piston alignment
        bg_dish = gauss_lp(o_ftp_raw, sigma=96.0)
        o_ftp_0 = o_ftp_raw - bg_dish
        bg_mask = (o_ftp_0 > np.percentile(o_ftp_0, 10)) & (o_ftp_0 < np.percentile(o_ftp_0, 45))
        z0 = float(np.median(o_ftp_0[bg_mask]))
        o_ftp = o_ftp_0 - z0

        def _eval_neu(mode_str, mdl, bww, bwt):
            opd_m, _ = infer_single_canonical(
                mode_str, mdl, Itf, Ref, alpha_neu, 6.5e-6, device,
                sub_mean=True, bw_w=bww, bw_t=bwt,
            )
            om = -opd_m * 1e9 - bg_dish
            return om - float(np.median(om[bg_mask]))

        o_sup = _eval_neu("sup", m_sup, 0.80, 0.55)
        o_nodiag = _eval_neu("ss", m_nodiag, 0.80, 0.55)
        o_conj = _eval_neu("ss", m_conj, 0.80, 0.55)

        sl = (slice(cy, cy + csz), slice(cx, cx + csz))
        itf_crop = Itf[sl]
        p1, p99 = np.percentile(itf_crop, [1.0, 99.0])
        itf_norm = np.clip((itf_crop - p1) / max(1e-6, p99 - p1), 0.0, 1.0)

        neu_rows.append({
            "label": label,
            "itf": itf_norm,
            "ftp": o_ftp[sl],
            "sup": o_sup[sl],
            "nodiag": o_nodiag[sl],
            "conj": o_conj[sl],
        })

    render_neurons_table(
        rows_data=neu_rows,
        col_headers=["Interferogram", "QLSI-FTP", "ResUNet-Sup", "Axial-only", "ConjSS"],
        opd_lim=(-10.0, 110.0),
        opd_ticks=[-10, 30, 70, 110],
        diff_lim=(0.0, 12.0),
        diff_ticks=[0, 4, 8, 12],
        out_path=os.path.join(res_dir, "fig4_neurons_comparison.png"),
    )


if __name__ == "__main__":
    main()
