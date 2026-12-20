"""QLSI physical operators, 9-peak calibration, ASDI integration, and classical FTP/DZC baselines."""

from __future__ import annotations
import numpy as np
from forward_sim import simulate_cgm_interferogram


def asdi_integrate(dW_x: np.ndarray, dW_y: np.ndarray, sub_mean: bool = False) -> np.ndarray:
    """Antisymmetric derivative integration (ASDI; Bon et al., Appl. Opt. 2012)."""
    gx = np.asarray(dW_x, dtype=np.float64)
    gy = np.asarray(dW_y, dtype=np.float64)
    if sub_mean:
        gx = gx - np.mean(gx)
        gy = gy - np.mean(gy)

    H, W = gx.shape
    gx_top = np.concatenate([gx, -gx[:, ::-1]], axis=1)
    gx_2 = np.concatenate([gx_top, gx_top[::-1, :]], axis=0)
    gy_top = np.concatenate([gy, gy[:, ::-1]], axis=1)
    gy_2 = np.concatenate([gy_top, -gy_top[::-1, :]], axis=0)

    KX, KY = np.meshgrid(2.0 * np.pi * np.fft.fftfreq(2 * W), 2.0 * np.pi * np.fft.fftfreq(2 * H), indexing="xy")
    den = KX ** 2 + KY ** 2
    den[0, 0] = 1.0
    Wf = (-1j * KX * np.fft.fft2(gx_2) - 1j * KY * np.fft.fft2(gy_2)) / den
    Wf[0, 0] = 0.0
    out = np.real(np.fft.ifft2(Wf))[:H, :W]
    return out - np.mean(out)


def remove_gt_tilt(opd_gt: np.ndarray) -> np.ndarray:
    """Remove global linear tilt from ground-truth OPD via sub_mean=True ASDI."""
    gy, gx = np.gradient(np.asarray(opd_gt, dtype=np.float64))
    return asdi_integrate(gx, gy, sub_mean=True)


def calibrate_ref_9peaks(
    I_ref: np.ndarray,
    crop_radius_factor: float = 1.0,
    min_zeta: float = 2.2,
    max_zeta: float = 12.0,
) -> dict:
    """Detect 1st-order carrier vectors and extract the 9 Fourier peaks plus FTP masks."""
    I_ref = np.asarray(I_ref, dtype=np.float64)
    H, W = I_ref.shape
    cy, cx = H // 2, W // 2
    FRef = np.fft.fftshift(np.fft.fft2(I_ref))
    yy, xx = np.ogrid[:H, :W]
    fx = (xx - cx) / float(W)
    fy = (yy - cy) / float(H)
    f_r = np.hypot(fx, fy)

    mag = np.abs(FRef)
    mask = (f_r >= 1.0 / max_zeta) & (f_r <= 1.0 / min_zeta) & ((xx - cx) > 2) & (np.abs(yy - cy) >= 1)
    idx = int(np.argmax(mag * mask))
    py1, px1 = np.unravel_index(idx, mag.shape)
    sx1, sy1 = int(px1 - cx), int(py1 - cy)

    # Rotate 90 deg in physical spatial frequency (fx, fy)
    nratio = H / float(W)
    sx2 = int(round(-sy1 / nratio))
    sy2 = int(round(sx1 * nratio))
    sub_y0, sub_y1 = max(0, cy + sy2 - 3), min(H, cy + sy2 + 4)
    sub_x0, sub_x1 = max(0, cx + sx2 - 3), min(W, cx + sx2 + 4)
    ly, lx = np.unravel_index(np.argmax(mag[sub_y0:sub_y1, sub_x0:sub_x1]), (sub_y1 - sub_y0, sub_x1 - sub_x0))
    sx2 = (sub_x0 + int(lx)) - cx
    sy2 = (sub_y0 + int(ly)) - cy

    nf_r = float(np.hypot(sx1 / float(W), sy1 / float(H)))
    zeta_meas = 1.0 / max(nf_r, 1e-12)
    cth = (sx1 / float(W)) / max(nf_r, 1e-12)
    sth = (sy1 / float(H)) / max(nf_r, 1e-12)

    Rx = (W / (2.0 * zeta_meas)) * crop_radius_factor
    Ry = (H / (2.0 * zeta_meas)) * crop_radius_factor

    c0 = (((xx - cx) / Rx) ** 2 + ((yy - cy) / Ry) ** 2) < 1.0
    c1 = (((xx - (cx + sx1)) / Rx) ** 2 + ((yy - (cy + sy1)) / Ry) ** 2) < 1.0
    c2 = (((xx - (cx + sx2)) / Rx) ** 2 + ((yy - (cy + sy2)) / Ry) ** 2) < 1.0

    Rf_0 = np.fft.ifft2(np.fft.ifftshift(FRef * c0))
    Rf_1 = np.fft.ifft2(np.fft.ifftshift(np.roll(FRef * c1, shift=(-sy1, -sx1), axis=(0, 1))))
    Rf_2 = np.fft.ifft2(np.fft.ifftshift(np.roll(FRef * c2, shift=(-sy2, -sx2), axis=(0, 1))))

    x_grid = np.arange(W, dtype=np.float64) / float(W)
    y_grid = np.arange(H, dtype=np.float64) / float(H)
    Xg, Yg = np.meshgrid(x_grid, y_grid, indexing="xy")
    th1_lin = 2.0 * np.pi * (sx1 * Xg + sy1 * Yg)
    th2_lin = 2.0 * np.pi * (sx2 * Xg + sy2 * Yg)

    u1 = np.exp(1j * (th1_lin + np.angle(Rf_1)))
    u2 = np.exp(1j * (th2_lin + np.angle(Rf_2)))
    up = u1 * u2
    um = u1 * np.conj(u2)
    carrier_trig = np.stack(
        [np.real(u1), np.imag(u1), np.real(u2), np.imag(u2), np.real(up), np.imag(up), np.real(um), np.imag(um)],
        axis=0,
    ).astype(np.float32)[None, ...]

    # Tighter 0.90*R sub-aperture masks for modulated 9-peak complex envelopes
    Rx9, Ry9 = Rx * 0.90, Ry * 0.90

    def _mask_ifft(sx: int, sy: int) -> np.ndarray:
        m = (((xx - (cx + sx)) / Rx9) ** 2 + ((yy - (cy + sy)) / Ry9) ** 2) < 1.0
        return np.fft.ifft2(np.fft.ifftshift(FRef * m))

    M_0 = np.maximum(np.real(_mask_ifft(0, 0)), 1e-6)
    M_1 = _mask_ifft(sx1, sy1) / M_0
    M_2 = _mask_ifft(sx2, sy2) / M_0
    M_p = _mask_ifft(sx1 + sx2, sy1 + sy2) / M_0
    M_m = _mask_ifft(sx1 - sx2, sy1 - sy2) / M_0
    m1_med = float(np.median(np.abs(M_1)))

    return {
        "H": H,
        "W": W,
        "sx1": sx1,
        "sy1": sy1,
        "sx2": sx2,
        "sy2": sy2,
        "Rx": Rx,
        "Ry": Ry,
        "zeta": zeta_meas,
        "cth": cth,
        "sth": sth,
        "c0": c0,
        "c1": c1,
        "c2": c2,
        "Rf_0": Rf_0,
        "Rf_1": Rf_1,
        "Rf_2": Rf_2,
        "carrier_trig": carrier_trig,
        "M_0": M_0,
        "I_ref_norm": I_ref / M_0,
        "M_1": M_1,
        "M_2": M_2,
        "M_p": M_p,
        "M_m": M_m,
        "m1_med": m1_med,
    }


def canonicalize_pair(I_obj: np.ndarray, I_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Fold arbitrary grating orientation into canonical octant via D4 symmetry."""
    c0 = calibrate_ref_9peaks(I_ref)
    flip_y = c0["sy1"] > 0
    if flip_y:
        I_obj = np.flip(I_obj, axis=0)
        I_ref = np.flip(I_ref, axis=0)
    c1 = calibrate_ref_9peaks(I_ref)
    swapped = abs(c1["sth"]) > abs(c1["cth"])
    if swapped:
        I_obj = I_obj.T
        I_ref = I_ref.T
    return np.ascontiguousarray(I_obj), np.ascontiguousarray(I_ref), flip_y, swapped


def uncanonicalize_map(arr: np.ndarray, flip_y: bool, swapped: bool) -> np.ndarray:
    """Invert `canonicalize_pair` D4 transform on 2D reconstructed OPD / T map."""
    if swapped:
        arr = arr.T
    if flip_y:
        arr = np.flip(arr, axis=0)
    return np.ascontiguousarray(arr)


def extract_ftp_gradients(
    I_obj: np.ndarray,
    calib: dict,
    *,
    gamma: float = 39e-6,
    distance: float = 1.0e-3,
    cam_px_size: float = 6.5e-6,
    zoom: float = 1.0,
    grad_sign: float = 1.0,
) -> dict[str, np.ndarray]:
    """Extract sensor-frame gradients (dW_x, dW_y) and transmittance T via Baffou circular 2D-FTP."""
    FItf = np.fft.fftshift(np.fft.fft2(np.asarray(I_obj, dtype=np.float64)))
    Im_0 = np.fft.ifft2(np.fft.ifftshift(FItf * calib["c0"]))
    Im_1 = np.fft.ifft2(np.fft.ifftshift(np.roll(FItf * calib["c1"], shift=(-calib["sy1"], -calib["sx1"]), axis=(0, 1))))
    Im_2 = np.fft.ifft2(np.fft.ifftshift(np.roll(FItf * calib["c2"], shift=(-calib["sy2"], -calib["sx2"]), axis=(0, 1))))

    T = np.real(Im_0 / calib["Rf_0"])
    alpha = gamma / (4.0 * np.pi * distance)
    phi_1 = np.angle(Im_1 * np.conj(calib["Rf_1"]))
    phi_2 = np.angle(Im_2 * np.conj(calib["Rf_2"]))

    dW_1 = grad_sign * alpha * phi_1
    dW_2 = grad_sign * alpha * phi_2
    dW_x = calib["cth"] * dW_1 - calib["sth"] * dW_2
    dW_y = calib["sth"] * dW_1 + calib["cth"] * dW_2

    scale = cam_px_size / zoom
    return {
        "dW_1": dW_1 * scale,
        "dW_2": dW_2 * scale,
        "dW_x": dW_x * scale,
        "dW_y": dW_y * scale,
        "phi_1": phi_1,
        "phi_2": phi_2,
        "T": T,
    }


def qlsi_ftp(
    I_obj: np.ndarray,
    I_ref: np.ndarray,
    *,
    gamma: float = 39e-6,
    distance: float = 1.0e-3,
    cam_px_size: float = 6.5e-6,
    zoom: float = 1.0,
    sub_mean: bool = False,
    grad_sign: float = 1.0,
    calib: dict | None = None,
) -> dict[str, np.ndarray]:
    """Classical QLSI-FTP (Baffou, J. Phys. D 2021) with ASDI integration."""
    if calib is None:
        calib = calibrate_ref_9peaks(I_ref)
    ext = extract_ftp_gradients(
        I_obj, calib, gamma=gamma, distance=distance, cam_px_size=cam_px_size, zoom=zoom, grad_sign=grad_sign
    )
    OPD = asdi_integrate(ext["dW_x"], ext["dW_y"], sub_mean=sub_mean)
    return {
        "OPD": OPD,
        "T": ext["T"],
        "dW_x": ext["dW_x"],
        "dW_y": ext["dW_y"],
        "phi_1": ext["phi_1"],
        "phi_2": ext["phi_2"],
        "calib": calib,
    }


def qlsi_dzc(
    I_obj: np.ndarray,
    I_ref: np.ndarray,
    *,
    wavelength: float = 625e-9,
    gamma: float = 39e-6,
    distance: float = 1.0e-3,
    cam_px_size: float = 6.5e-6,
    zoom: float = 1.0,
    sub_mean: bool = False,
    grad_sign: float = 1.0,
    calib: dict | None = None,
    pad: int = 12,
) -> dict[str, np.ndarray]:
    """Dark-zone amplitude-phase crosstalk correction baseline (Xu et al., Opt. Commun. 2017)."""
    if calib is None:
        calib = calibrate_ref_9peaks(I_ref)
    base = qlsi_ftp(
        I_obj, I_ref, gamma=gamma, distance=distance, cam_px_size=cam_px_size,
        zoom=zoom, sub_mean=sub_mean, grad_sign=grad_sign, calib=calib,
    )
    T_est = np.clip(base["T"], 1e-3, 1.5)
    I_obj_norm = np.asarray(I_obj, dtype=np.float64) / T_est
    I_obj_norm *= np.mean(I_ref) / (np.mean(I_obj_norm) + 1e-12)
    ext_err = extract_ftp_gradients(
        I_obj_norm, calib, gamma=gamma, distance=distance, cam_px_size=cam_px_size, zoom=zoom, grad_sign=grad_sign
    )

    H, W = calib["H"], calib["W"]
    beta_meas = float(np.arctan2(-calib["sy1"] / float(H), calib["sx1"] / float(W)))
    I_ph0, Ref_ph0, _ = simulate_cgm_interferogram(
        np.zeros((H, W), dtype=np.float64),
        transmittance=T_est,
        wavelength=wavelength,
        cam_px_size=cam_px_size,
        d0=distance,
        zeta=calib["zeta"],
        zoom0=zoom,
        beta=beta_meas,
        pad=pad,
        photon_budget=None,
    )
    calib_ph0 = calibrate_ref_9peaks(Ref_ph0)
    ext_ph0 = extract_ftp_gradients(
        I_ph0 / T_est, calib_ph0, gamma=gamma, distance=distance, cam_px_size=cam_px_size, zoom=zoom, grad_sign=grad_sign
    )

    dW_x = ext_err["dW_x"] - ext_ph0["dW_x"]
    dW_y = ext_err["dW_y"] - ext_ph0["dW_y"]
    OPD = asdi_integrate(dW_x, dW_y, sub_mean=sub_mean)
    return {"OPD": OPD, "T": base["T"], "dW_x": dW_x, "dW_y": dW_y, "calib": calib}
