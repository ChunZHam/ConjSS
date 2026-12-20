"""Neural architectures, DCT-Helmholtz projector, and self-supervised loss for ConjSS."""

from __future__ import annotations
import importlib.util
import math
import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
EXT_REPOS = os.path.join(ROOT, "external_repos")


def build_carrier_phases(height: int, width: int, q1: tuple[float, float], q2: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(width, dtype=np.float64) / width
    y = np.arange(height, dtype=np.float64) / height
    X, Y = np.meshgrid(x, y, indexing="xy")
    th1 = 2.0 * np.pi * (float(q1[0]) * X + float(q1[1]) * Y)
    th2 = 2.0 * np.pi * (float(q2[0]) * X + float(q2[1]) * Y)
    return th1, th2


def build_carrier_trig_tensor(th1: np.ndarray, th2: np.ndarray) -> torch.Tensor:
    arr = np.stack(
        [
            np.cos(th1), np.sin(th1), np.cos(th2), np.sin(th2),
            np.cos(th1 + th2), np.sin(th1 + th2), np.cos(th1 - th2), np.sin(th1 - th2),
        ],
        axis=0,
    ).astype(np.float32)
    return torch.from_numpy(arr)[None, ...]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _build_dct_dst(N: int) -> tuple[np.ndarray, np.ndarray]:
    n = np.arange(N, dtype=np.float64)[None, :]
    k = np.arange(N, dtype=np.float64)[:, None]
    C = np.cos(np.pi * k * (n + 0.5) / N) * np.sqrt(2.0 / N)
    C[0, :] /= np.sqrt(2.0)
    S = np.sin(np.pi * k * (n + 0.5) / N) * np.sqrt(2.0 / N)
    S[0, :] = 0.0
    return C.astype(np.float32), S.astype(np.float32)


class DCTHelmholtzProjector(nn.Module):
    """Curl-free DCT-II/DST-II Helmholtz projector with dynamic stopband cutoffs in units of f0 = 1/zeta."""

    def __init__(self, H: int, W: int, zeta: float, bw_w: float = 0.80, bw_t: float = 0.55):
        super().__init__()
        Ch, Sh = _build_dct_dst(H)
        Cw, Sw = _build_dct_dst(W)
        self.register_buffer("Ch", torch.from_numpy(Ch))
        self.register_buffer("Sh", torch.from_numpy(Sh))
        self.register_buffer("Cw", torch.from_numpy(Cw))
        self.register_buffer("Sw", torch.from_numpy(Sw))

        kx = (np.arange(W, dtype=np.float64) * (np.pi / W))[None, :]
        ky = (np.arange(H, dtype=np.float64) * (np.pi / H))[:, None]
        denom = kx ** 2 + ky ** 2
        denom[0, 0] = 1.0

        FR = np.hypot(
            np.arange(W, dtype=np.float64)[None, :] / (2.0 * W),
            np.arange(H, dtype=np.float64)[:, None] / (2.0 * H),
        )
        f0 = 1.0 / float(zeta)

        def _lp(bw: float) -> np.ndarray:
            if bw > 5.0:
                return np.ones((H, W), dtype=np.float32)
            z = np.clip((bw * f0 - FR) / (0.035 * f0), -40.0, 40.0)
            return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

        self.register_buffer("kx", torch.from_numpy(kx.astype(np.float32)))
        self.register_buffer("ky", torch.from_numpy(ky.astype(np.float32)))
        self.register_buffer("inv_denom", torch.from_numpy((1.0 / denom).astype(np.float32)))
        self.register_buffer("lp_w", torch.from_numpy(_lp(bw_w)))
        self.register_buffer("lp_t", torch.from_numpy(_lp(bw_t)))
        self.register_buffer("lp_stem", torch.from_numpy(_lp(0.45)))
        dc_kill = np.ones((H, W), dtype=np.float32)
        dc_kill[0, 0] = 0.0
        self.register_buffer("dc_kill", torch.from_numpy(dc_kill))

    def dct_lp_stem(self, x: torch.Tensor) -> torch.Tensor:
        """Dynamic 0.45*f0 DCT low-pass filter on `(B, C, H, W)`."""
        U = torch.matmul(self.Ch, torch.matmul(x, self.Cw.t())) * self.lp_stem
        return torch.matmul(self.Ch.t(), torch.matmul(U, self.Cw))

    def forward(self, gx: torch.Tensor, gy: torch.Tensor, T_raw: torch.Tensor) -> tuple[torch.Tensor, ...]:
        T_dct = torch.matmul(self.Ch, torch.matmul(T_raw, self.Cw.t())) * self.lp_t
        T_lp = torch.clamp(torch.matmul(self.Ch.t(), torch.matmul(T_dct, self.Cw)), min=0.02)

        Gx_m = torch.matmul(self.Ch, torch.matmul(gx, self.Sw.t()))
        Gy_m = torch.matmul(self.Sh, torch.matmul(gy, self.Cw.t()))
        U_dct = (-self.kx * Gx_m - self.ky * Gy_m) * self.inv_denom * self.lp_w * self.dc_kill

        Wn = torch.matmul(self.Ch.t(), torch.matmul(U_dct, self.Cw))
        dW_x = torch.matmul(self.Ch.t(), torch.matmul(-U_dct * self.kx, self.Sw))
        dW_y = torch.matmul(self.Sh.t(), torch.matmul(-U_dct * self.ky, self.Cw))
        return T_lp, Wn, dW_x, dW_y


def build_ref_tensors(calib: dict, device: torch.device) -> dict:
    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None].to(device)

    m1_med = float(calib["m1_med"])
    # Coherence contrast scaling factor
    gamma_coh = float(np.clip(0.50 / max(m1_med, 1e-6), 0.5, 6.0))
    return {
        "M_0": _t(calib["M_0"]),
        "I_ref_norm": _t(calib["I_ref_norm"]),
        "M1r": _t(calib["M_1"].real),
        "M1i": _t(calib["M_1"].imag),
        "M2r": _t(calib["M_2"].real),
        "M2i": _t(calib["M_2"].imag),
        "Mpr": _t(calib["M_p"].real),
        "Mpi": _t(calib["M_p"].imag),
        "Mmr": _t(calib["M_m"].real),
        "Mmi": _t(calib["M_m"].imag),
        "trig": torch.from_numpy(np.ascontiguousarray(calib["carrier_trig"], dtype=np.float32)).to(device),
        "cth": float(calib["cth"]),
        "sth": float(calib["sth"]),
        "zeta": float(calib["zeta"]),
        "m1_med": m1_med,
        "gamma_coh": gamma_coh,
    }


def _dct_baseband_phase(I_norm: torch.Tensor, proj: DCTHelmholtzProjector, ref_t: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute parameter-free DCT baseband phase anchor (phi_base_1, phi_base_2) and T_0."""
    x = I_norm[:, None]
    x_r = ref_t["I_ref_norm"][:, None]
    ref_lp = proj.dct_lp_stem(x_r)
    T_0 = torch.clamp(proj.dct_lp_stem(x) / torch.clamp(ref_lp, min=0.1), min=0.02)[:, 0]

    phis = []
    for k in ("1", "2"):
        mr, mi = ref_t[f"M{k}r"][:, None], ref_t[f"M{k}i"][:, None]
        re_k = proj.dct_lp_stem(x * mr)[:, 0]
        im_k = proj.dct_lp_stem(-x * mi)[:, 0]
        re_r = proj.dct_lp_stem(x_r * mr)[:, 0]
        im_r = proj.dct_lp_stem(-x_r * mi)[:, 0]
        cr = re_k * re_r + im_k * im_r
        ci = im_k * re_r - re_k * im_r
        phis.append(torch.atan2(ci, cr + 1e-10))
    return phis[0], phis[1], T_0


def build_refdiff_stem(I_norm: torch.Tensor, proj: DCTHelmholtzProjector, ref_t: dict) -> torch.Tensor:
    """Build the 13-channel reference-differential, contrast-rescaled baseband input tensor."""
    x = I_norm[:, None]
    ref_lp = proj.dct_lp_stem(ref_t["I_ref_norm"][:, None])
    T_0 = torch.clamp(proj.dct_lp_stem(x) / torch.clamp(ref_lp, min=0.1), min=0.02)
    dI = ref_t["gamma_coh"] * (x - T_0 * ref_t["I_ref_norm"][:, None])

    _, _, H, W = x.shape
    trig = ref_t["trig"][:, :, :H, :W]
    c1, s1, c2, s2, cp, sp, cm, sm = [u[:, None] for u in torch.unbind(trig, dim=1)]
    ax4 = torch.cat([dI * c1, -dI * s1, dI * c2, -dI * s2], dim=1)
    dg4 = torch.cat([dI * cp, -dI * sp, dI * cm, -dI * sm], dim=1)
    ax4_lp = proj.dct_lp_stem(ax4)
    return torch.cat([T_0, ax4, dg4, ax4_lp], dim=1)


def build_raw_stem(I_norm: torch.Tensor, ref_t: dict) -> torch.Tensor:
    """Raw input ablation stem using normalized interferogram and fixed carrier channels."""
    x = I_norm[:, None]
    _, _, H, W = x.shape
    trig = ref_t["trig"][:, :, :H, :W]
    c1, s1, c2, s2, cp, sp, cm, sm = [u[:, None] for u in torch.unbind(trig, dim=1)]
    return torch.cat(
        [
            x,
            x * c1, -x * s1, x * c2, -x * s2,
            x * cp, -x * sp, x * cm, -x * sm,
            c1.expand_as(x), s1.expand_as(x), c2.expand_as(x), s2.expand_as(x),
        ],
        dim=1,
    )


class ResBlock2D(nn.Module):
    def __init__(self, channels: int, res_scale: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res_scale * self.net(x)


class ResUNetBackbone(nn.Module):
    """3-level residual U-Net backbone (247,619 trainable parameters)."""

    def __init__(self, th1: np.ndarray, th2: np.ndarray, out_ch: int = 3, c1: int = 18, c2: int = 36, c3: int = 52):
        super().__init__()
        self.register_buffer("carrier_trig", build_carrier_trig_tensor(th1, th2))
        self.enc1 = nn.Sequential(nn.Conv2d(13, c1, 3, padding=1), nn.GELU(), ResBlock2D(c1), ResBlock2D(c1))
        self.enc2 = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c1, c2, 3, padding=1), nn.GELU(), ResBlock2D(c2), ResBlock2D(c2))
        self.bot = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c2, c3, 3, padding=1), nn.GELU(), ResBlock2D(c3), ResBlock2D(c3))
        self.dec2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, padding=1), nn.GELU(), ResBlock2D(c2))
        self.dec1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, padding=1), nn.GELU(), ResBlock2D(c1))
        self.head = nn.Conv2d(c1, out_ch, kernel_size=1)

    def forward_features(self, feat13: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(feat13)
        e2 = self.enc2(e1)
        b = self.bot(e2)
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


def _load_module_from_path(mod_name: str, file_path: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_nafnet_shims():
    if "basicsr.models.archs.arch_util" not in sys.modules:
        for pkg in ["basicsr", "basicsr.models", "basicsr.models.archs"]:
            if pkg not in sys.modules:
                sys.modules[pkg] = types.ModuleType(pkg)

        class LayerNorm2d(nn.Module):
            def __init__(self, channels: int, eps: float = 1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(channels))
                self.bias = nn.Parameter(torch.zeros(channels))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                mu = x.mean(dim=1, keepdim=True)
                var = (x - mu).pow(2).mean(dim=1, keepdim=True)
                return (x - mu) * torch.rsqrt(var + self.eps) * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)

        arch_util = types.ModuleType("basicsr.models.archs.arch_util")
        arch_util.LayerNorm2d = LayerNorm2d
        sys.modules["basicsr.models.archs.arch_util"] = arch_util

    if "basicsr.models.archs.local_arch" not in sys.modules:
        local_arch = types.ModuleType("basicsr.models.archs.local_arch")
        local_arch.Local_Base = type("Local_Base", (), {})
        sys.modules["basicsr.models.archs.local_arch"] = local_arch


def _ensure_timm_shims():
    if "timm.models.layers" in sys.modules:
        return
    for pkg in ["timm", "timm.models"]:
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    layers = types.ModuleType("timm.models.layers")

    def to_2tuple(x):
        return (x, x) if isinstance(x, (int, float)) else tuple(x)

    def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0):
        with torch.no_grad():
            def _cdf(v):
                return (1.0 + math.erf(v / math.sqrt(2.0))) / 2.0
            lv, uv = _cdf((a - mean) / std), _cdf((b - mean) / std)
            tensor.uniform_(2 * lv - 1, 2 * uv - 1).erfinv_().mul_(std * math.sqrt(2.0)).add_(mean).clamp_(min=a, max=b)
            return tensor

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            kp = 1.0 - self.drop_prob
            rt = kp + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device)
            return x.div(kp) * rt.floor_()

    layers.to_2tuple = to_2tuple
    layers.trunc_normal_ = trunc_normal_
    layers.DropPath = DropPath
    sys.modules["timm.models.layers"] = layers


class NAFNetBackbone(nn.Module):
    """NAFNet backbone (Chen et al., ECCV 2022; 251,380 parameters)."""

    def __init__(self, th1: np.ndarray, th2: np.ndarray, out_ch: int = 3, width: int = 25, middle_blk_num: int = 2):
        super().__init__()
        self.register_buffer("carrier_trig", build_carrier_trig_tensor(th1, th2))
        _ensure_nafnet_shims()
        naf_mod = _load_module_from_path("nafnet_arch_official", os.path.join(EXT_REPOS, "NAFNet_official", "NAFNet_arch.py"))
        self.net = naf_mod.NAFNet(img_channel=13, width=width, middle_blk_num=middle_blk_num, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1])
        self.head = nn.Conv2d(13, out_ch, kernel_size=1)

    def forward_features(self, feat13: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(feat13))


class SwinIRBackbone(nn.Module):
    """SwinIR backbone (Liang et al., ICCVW 2021; 248,659 parameters)."""

    def __init__(self, th1: np.ndarray, th2: np.ndarray, out_ch: int = 3, embed_dim: int = 52):
        super().__init__()
        self.register_buffer("carrier_trig", build_carrier_trig_tensor(th1, th2))
        _ensure_timm_shims()
        swin_mod = _load_module_from_path("swinir_arch_official", os.path.join(EXT_REPOS, "SwinIR_official", "network_swinir.py"))
        self.net = swin_mod.SwinIR(
            upscale=1, in_chans=13, img_size=64, window_size=8, img_range=1.0,
            depths=[2, 2, 2], embed_dim=embed_dim, num_heads=[4, 4, 4], mlp_ratio=2.0,
            upsampler="", resi_connection="1conv",
        )
        self.head = nn.Conv2d(13, out_ch, kernel_size=1)

    def forward_features(self, feat13: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(feat13))


class ConjSSModel(nn.Module):
    """Self-supervised nine-peak conjugate demodulator (ConjSS) with single-variable ablation flags."""

    def __init__(
        self,
        arch: str,
        th1: np.ndarray,
        th2: np.ndarray,
        use_diag: bool = True,
        bw_w: float = 0.80,
        bw_t: float = 0.55,
        use_refdiff: bool = True,
        res_bound: float = float(np.pi / 3.0),
    ):
        super().__init__()
        self.arch = arch
        self.use_diag = use_diag
        self.bw_w = bw_w
        self.bw_t = bw_t
        self.use_refdiff = use_refdiff
        self.res_bound = float(res_bound)
        if arch == "ResUNet":
            self.core = ResUNetBackbone(th1, th2, out_ch=3)
        elif arch == "NAFNet":
            self.core = NAFNetBackbone(th1, th2, out_ch=3)
        elif arch == "SwinIR":
            self.core = SwinIRBackbone(th1, th2, out_ch=3)
        else:
            raise ValueError(f"Unsupported architecture: {arch}")
        if self.use_refdiff and hasattr(self.core, "head"):
            with torch.no_grad():
                self.core.head.weight.mul_(0.01)
                self.core.head.bias.zero_()

    def forward_ss(
        self,
        I_norm: torch.Tensor,
        proj: DCTHelmholtzProjector,
        ref_t: dict,
    ) -> tuple[torch.Tensor, ...]:
        _, H, W = I_norm.shape
        ph = (8 - H % 8) % 8 if self.arch == "SwinIR" else (4 - H % 4) % 4
        pw = (8 - W % 8) % 8 if self.arch == "SwinIR" else (4 - W % 4) % 4

        def _eval_trunk(feat: torch.Tensor) -> torch.Tensor:
            if ph > 0 or pw > 0:
                fp = F.pad(feat, (0, pw, 0, ph), mode="reflect")
                return self.core.forward_features(fp)[:, :, :H, :W]
            return self.core.forward_features(feat)

        if self.use_refdiff:
            phi_base_1, phi_base_2, T_0 = _dct_baseband_phase(I_norm, proj, ref_t)
            feat = build_refdiff_stem(I_norm, proj, ref_t)
            raw = _eval_trunk(feat)
            feat_ref = build_refdiff_stem(ref_t["I_ref_norm"], proj, ref_t)
            raw_ref = _eval_trunk(feat_ref)
            B = self.res_bound
            if B > 0.0:
                d1 = B * torch.tanh((raw[:, 0] - raw_ref[:, 0]) / B)
                d2 = B * torch.tanh((raw[:, 1] - raw_ref[:, 1]) / B)
            else:
                d1 = raw[:, 0] - raw_ref[:, 0]
                d2 = raw[:, 1] - raw_ref[:, 1]
            dT = raw[:, 2] - raw_ref[:, 2]
            g1 = phi_base_1 + d1
            g2 = phi_base_2 + d2
            T_raw = F.relu(T_0 + 0.5 * torch.tanh(dT)) + 0.02
        else:
            feat = build_raw_stem(I_norm, ref_t)
            raw = _eval_trunk(feat)
            g1, g2 = raw[:, 0], raw[:, 1]
            T_raw = F.softplus(raw[:, 2] + 0.55)
        cth, sth = ref_t["cth"], ref_t["sth"]
        gx = cth * g1 - sth * g2
        gy = sth * g1 + cth * g2

        T_lp, Wn, dW_x, dW_y = proj(gx, gy, T_raw)

        p1 = cth * dW_x + sth * dW_y
        p2 = -sth * dW_x + cth * dW_y
        c1, s1 = torch.cos(p1), torch.sin(p1)
        c2, s2 = torch.cos(p2), torch.sin(p2)

        if self.use_diag:
            cp, sp = c1 * c2 - s1 * s2, c1 * s2 + s1 * c2
            cm, sm = c1 * c2 + s1 * s2, s1 * c2 - c1 * s2
            re_mod = (
                ((c1 - 1.0) * ref_t["M1r"] - s1 * ref_t["M1i"])
                + ((c2 - 1.0) * ref_t["M2r"] - s2 * ref_t["M2i"])
                + ((cp - 1.0) * ref_t["Mpr"] - sp * ref_t["Mpi"])
                + ((cm - 1.0) * ref_t["Mmr"] - sm * ref_t["Mmi"])
            )
            I_hat = T_lp * (ref_t["I_ref_norm"] + 2.0 * re_mod)
        else:
            re_mod = (c1 * ref_t["M1r"] - s1 * ref_t["M1i"]) + (c2 * ref_t["M2r"] - s2 * ref_t["M2i"])
            I_hat = T_lp * (1.0 + 2.0 * re_mod)

        return I_hat, T_lp, Wn, dW_x, dW_y, g1, g2, T_raw


class SupervisedModel(nn.Module):
    """Wrapper for pretrained supervised ResUNet, NAFNet, and SwinIR checkpoints."""

    def __init__(self, arch: str, th1: np.ndarray, th2: np.ndarray):
        super().__init__()
        self.arch = arch
        if arch == "ResUNet":
            self.backbone = ResUNetBackbone(th1, th2, out_ch=3)
        elif arch == "NAFNet":
            self.net = NAFNetBackbone(th1, th2, out_ch=3).net
            self.head = nn.Conv2d(13, 3, kernel_size=1)
            self.register_buffer("carrier_trig", build_carrier_trig_tensor(th1, th2))
        elif arch == "SwinIR":
            self.net = SwinIRBackbone(th1, th2, out_ch=3).net
            self.head = nn.Conv2d(13, 3, kernel_size=1)
            self.register_buffer("carrier_trig", build_carrier_trig_tensor(th1, th2))
        else:
            raise ValueError(f"Unsupported supervised arch: {arch}")

    @classmethod
    def from_checkpoint(cls, arch: str, ckpt_path: str, th1: np.ndarray, th2: np.ndarray, device: torch.device):
        m = cls(arch, th1, th2)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device), float(ck.get("train_time_s", 0.0))

    def forward(self, I_raw: torch.Tensor, carrier_trig: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        trig = (self.backbone.carrier_trig if self.arch == "ResUNet" else self.carrier_trig) if carrier_trig is None else carrier_trig
        _, _, H, W = I_raw.shape
        ph = (8 - H % 8) % 8 if self.arch == "SwinIR" else (4 - H % 4) % 4
        pw = (8 - W % 8) % 8 if self.arch == "SwinIR" else (4 - W % 4) % 4
        if ph > 0 or pw > 0:
            I_raw_p = F.pad(I_raw, (0, pw, 0, ph), mode="reflect")
            trig_p = F.pad(trig[:, :, :H, :W], (0, pw, 0, ph), mode="reflect")
        else:
            I_raw_p, trig_p = I_raw, trig[:, :, :H, :W]

        s_I = torch.mean(I_raw_p, dim=(2, 3), keepdim=True) + 1e-8
        I_norm = I_raw_p / s_I
        c1, s1, c2, s2, cp, sp, cm, sm = [u[:, None] for u in torch.unbind(trig_p, dim=1)]
        feat = torch.cat(
            [
                I_norm,
                I_norm * c1, -I_norm * s1, I_norm * c2, -I_norm * s2,
                I_norm * cp, -I_norm * sp, I_norm * cm, -I_norm * sm,
                c1.expand_as(I_norm), s1.expand_as(I_norm), c2.expand_as(I_norm), s2.expand_as(I_norm),
            ],
            dim=1,
        )
        raw = self.backbone.forward_features(feat) if self.arch == "ResUNet" else self.head(self.net(feat))
        raw = raw[:, :, :H, :W]
        return {"grads": raw[:, 0:2], "a_hat": F.softplus(raw[:, 2:3] + 0.5), "I_norm": I_norm[:, :, :H, :W]}


def conj_ss_loss(I_hat: torch.Tensor, I_norm: torch.Tensor, dW_x: torch.Tensor, dW_y: torch.Tensor, lam_tv: float = 2e-4) -> torch.Tensor:
    """Self-supervised nine-peak synthesis loss plus smooth total variation (TV) regularization."""
    tv = torch.mean(torch.sqrt((dW_x[:, :, 1:] - dW_x[:, :, :-1]) ** 2 + 1e-6)) + torch.mean(
        torch.sqrt((dW_y[:, 1:, :] - dW_y[:, :-1, :]) ** 2 + 1e-6)
    )
    return F.mse_loss(I_hat, I_norm) + lam_tv * tv
