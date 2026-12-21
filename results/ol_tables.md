# Optics Letters Experimental Summary (`FULL`)

- Shared readout across ALL methods: Bon–Baffou `ASDI` with `DWmeanSubtraction=True` (Baffou `PhaseLAB` default) vs. identically tilt-removed GT; raw `sub_mean=False` values reported in parentheses.

## Table 1: Main Comparison & Single-Variable Physical Ablations (Locked `ResUNet-248k`)

| Method | GT | Test-ID OPD (`subT` / `subF`) | Test-ID `T` | Test-USAF OPD (`subT` / `subF`) | Test-LED OPD (`subT` / `subF`) | Exp-SID4 `r` / `relL2` (24 real frms) |
|---|---|---:|---:|---:|---:|---:|
| `Oracle-16PS` | 16-step PS | 0.0471 / 0.0521 | 0.0055 | 0.0805 / 0.0968 | - | - |
| `QLSI-FTP` | 0 | 0.1554 / 0.1769 | 0.0215 | 0.1720 / 0.2185 | 0.5102 / 0.5091 | 0.9967 / 0.0995 |
| `ResUNet-Sup` | 3000 GT | 0.0981 / 0.1217 | 0.0130 | 0.1201 / 0.1708 | 0.3289 / 0.4863 | 0.9896 / 0.8009 |
| `ResUNet-FTP` | 0 GT | 0.1577 / 0.1806 | 0.0203 | 0.1749 / 0.2232 | 0.4966 / 0.5000 | 0.9938 / 0.5743 |
| `ConjSS-QLSI` | 0 GT | 0.0902 / 0.1119 | 0.0129 | 0.1107 / 0.1537 | 0.4660 / 0.4646 | 0.9968 / 0.0927 |
| `w/o Diag-Peaks` | 0 GT | 0.4723 / 0.7458 | 0.0445 | 0.5032 / 0.8709 | 0.7158 / 1.1791 | 0.9873 / 0.1766 |
| `w/o Helmholtz-Proj` | 0 GT | 0.2322 / 0.2490 | 0.0232 | 0.2331 / 0.2719 | 0.5063 / 0.5126 | 0.9968 / 0.1019 |
| `w/o RefDiff-Base` | 0 GT | 0.1094 / 0.1362 | 0.0114 | 0.1196 / 0.1656 | 0.5621 / 4.5111 | 0.9713 / 0.8817 |

## Table 2 (Discussion): Cross-Backbone Accuracy & Speed (~248k Params, 0 GT)

| Backbone (`ConjSS-QLSI`) | Params | Latency (ms/frm) | FPS | Test-ID OPD (`subT`) | Test-USAF OPD (`subT`) | Test-LED OPD (`subT`) | Exp-SID4 `relL2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResUNet (248k)` | 247,619 | 3.30 | 303 | 0.0902 | 0.1107 | 0.4660 | 0.0927 |
| `NAFNet (251k)` | 251,380 | 8.67 | 115 | 0.0873 | 0.1099 | 0.4746 | 0.0929 |
| `SwinIR (249k)` | 248,659 | 48.38 | 21 | 0.0914 | 0.1116 | 0.4653 | 0.0953 |
| `Iter-LBFGS` (0 neural) | 0 | 288.46 | 3.47 | 0.1055 | 0.1229 | 0.5252 | 0.0995 |

## Test-ID OPD (`subT`) vs. Photon Budget

| Method | Noiseless | 20,000 | 5,000 | 2,000 |
|---|---:|---:|---:|---:|
| `QLSI-FTP` | 0.1422 | 0.1230 | 0.1587 | 0.1993 |
| `ResUNet-Sup` | 0.0746 | 0.0821 | 0.1081 | 0.1301 |
| `ResUNet-FTP` | 0.1444 | 0.1296 | 0.1592 | 0.1996 |
| `ConjSS-QLSI` | 0.0555 | 0.0719 | 0.1027 | 0.1350 |
| `ConjSS-NAFNet` | 0.0511 | 0.0663 | 0.1008 | 0.1352 |
| `ConjSS-SwinIR` | 0.0587 | 0.0707 | 0.1039 | 0.1363 |
