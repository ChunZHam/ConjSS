"""Angular-spectrum QLSI forward simulator ported from Guillaume Baffou's CGMinSilico (Opt. Commun. 2022)."""

from __future__ import annotations
import numpy as np
from PIL import Image


def build_qlsi_grating(
    Npx: int = 512,
    zeta: float = 3.0,
    cam_px_size: float = 6.5e-6,
    zoom0: float = 1.0,
    beta: float = float(np.arccos(3.0 / 5.0)),
    phase: float = np.pi,
    n_cell: int = 20,
) -> np.ndarray:
    """Build the pixelated periodic complex transmittance of the 0-pi QLSI grating."""
    m = 6 * n_cell
    U = np.zeros((m, m), dtype=np.complex128)
    U[n_cell : 3 * n_cell, n_cell : 3 * n_cell] = 1.0
    U[4 * n_cell : 6 * n_cell, 4 * n_cell : 6 * n_cell] = 1.0
    U[4 * n_cell : 6 * n_cell, n_cell : 3 * n_cell] = np.exp(1j * phase)
    U[n_cell : 3 * n_cell, 4 * n_cell : 6 * n_cell] = np.exp(1j * phase)

    fac = 5
    Nf = m * fac
    ii = np.arange(1, Nf + 1, dtype=np.float64)[None, :]
    jj = np.arange(1, Nf + 1, dtype=np.float64)[:, None]
    c, s = np.cos(beta), np.sin(beta)
    it = np.mod(ii * c + jj * s - 1.0, m)
    jt = np.mod(-ii * s + jj * c - 1.0, m)

    ix0 = np.floor(it).astype(np.int64) % m
    iy0 = np.floor(jt).astype(np.int64) % m
    ix1 = (ix0 + 1) % m
    iy1 = (iy0 + 1) % m
    wx = it - np.floor(it)
    wy = jt - np.floor(jt)

    rot_super = (
        (1.0 - wy) * (1.0 - wx) * U[iy0, ix0]
        + (1.0 - wy) * wx * U[iy0, ix1]
        + wy * (1.0 - wx) * U[iy1, ix0]
        + wy * wx * U[iy1, ix1]
    )

    px_ratio = (zeta * zoom0) / (3.0 * n_cell)
    target_tile = max(2, int(round(Nf * px_ratio)))
    re_im = np.array(
        Image.fromarray(np.real(rot_super).astype(np.float32)).resize(
            (target_tile, target_tile), resample=Image.Resampling.BICUBIC
        ),
        dtype=np.float64,
    )
    im_im = np.array(
        Image.fromarray(np.imag(rot_super).astype(np.float32)).resize(
            (target_tile, target_tile), resample=Image.Resampling.BICUBIC
        ),
        dtype=np.float64,
    )
    super_px = re_im + 1j * im_im

    reps = int(np.ceil(Npx / target_tile))
    tiled = np.tile(super_px, (reps, reps))[:Npx, :Npx]
    return tiled


def angular_spectrum_prop(field: np.ndarray, cam_px_size: float, wavelength: float, z: float) -> np.ndarray:
    """Periodic angular-spectrum Fresnel propagation over signed distance z [m]."""
    Ny, Nx = field.shape
    FU = np.fft.fftshift(np.fft.fft2(field))
    nx = np.arange(-Nx // 2, Nx - Nx // 2, dtype=np.float64)
    ny = np.arange(-Ny // 2, Ny - Ny // 2, dtype=np.float64)
    NX, NY = np.meshgrid(nx, ny, indexing="xy")
    kx = NX * 2.0 * np.pi / (Nx * cam_px_size)
    ky = NY * 2.0 * np.pi / (Ny * cam_px_size)
    k0 = 2.0 * np.pi / wavelength
    arg = np.maximum(0.0, k0 ** 2 - kx ** 2 - ky ** 2).astype(np.complex128)
    kz = np.sqrt(arg)
    Fz = FU * np.exp(1j * kz * z)
    return np.fft.ifft2(np.fft.ifftshift(Fz))


def simulate_cgm_interferogram(
    opd: np.ndarray,
    transmittance: np.ndarray | None = None,
    *,
    wavelength: float = 625e-9,
    cam_px_size: float = 6.5e-6,
    d0: float = 1.0e-3,
    zeta: float = 3.0,
    zoom0: float = 1.0,
    beta: float = float(np.arccos(3.0 / 5.0)),
    grating_phase: float = np.pi,
    pad: int = 0,
    grating: np.ndarray | None = None,
    photon_budget: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Simulate noisy or noiseless QLSI (I_obj, I_ref) pair for specimen (opd, transmittance)."""
    H, W = opd.shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    if transmittance is None:
        T_pad = np.ones((Hp, Wp), dtype=np.float64)
    else:
        T_pad = np.pad(np.clip(transmittance.astype(np.float64), 0.0, 2.0), pad, mode="edge")
    opd_pad = np.pad(opd.astype(np.float64), pad, mode="edge")

    if grating is None or grating.shape != (Hp, Wp):
        grating = build_qlsi_grating(
            Npx=max(Hp, Wp),
            zeta=zeta,
            cam_px_size=cam_px_size,
            zoom0=zoom0,
            beta=beta,
            phase=grating_phase,
        )[:Hp, :Wp]

    pha = (2.0 * np.pi / wavelength) * opd_pad
    E_obj = np.sqrt(np.maximum(T_pad, 0.0)) * np.exp(-1j * pha)
    E_ref = np.ones((Hp, Wp), dtype=np.complex128)

    E_cam = angular_spectrum_prop(
        grating * angular_spectrum_prop(E_obj, cam_px_size, wavelength, -d0),
        cam_px_size,
        wavelength,
        d0,
    )
    E_ref_cam = angular_spectrum_prop(
        grating * angular_spectrum_prop(E_ref, cam_px_size, wavelength, -d0),
        cam_px_size,
        wavelength,
        d0,
    )

    I_obj = np.abs(E_cam) ** 2
    I_ref = np.abs(E_ref_cam) ** 2
    if pad > 0:
        I_obj = I_obj[pad : pad + H, pad : pad + W]
        I_ref = I_ref[pad : pad + H, pad : pad + W]

    if photon_budget is not None and photon_budget > 0:
        if rng is None:
            rng = np.random.default_rng()
        scale = float(photon_budget) / (float(np.max(I_ref)) + 1e-12)
        I_obj = rng.poisson(np.maximum(I_obj * scale, 0.0)).astype(np.float64)
        I_ref = rng.poisson(np.maximum(I_ref * scale, 0.0)).astype(np.float64)

    gamma = 2.0 * zoom0 * zeta * cam_px_size
    meta = {
        "Gamma": gamma,
        "d0": d0,
        "cam_px_size": cam_px_size,
        "zeta": zeta,
        "wavelength": wavelength,
        "alpha": cam_px_size * gamma / (4.0 * np.pi * d0),
    }
    return I_obj, I_ref, meta
