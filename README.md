# ConjSS: Self-Supervised Conjugate Neural Demodulation for QLSI

Official code, datasets, checkpoints, and manuscript files for:
> **Chun Zhou**, *"Self-Supervised Conjugate Neural Demodulation for Quadriwave Lateral Shearing Interferometry"* (submitted to *Optics Letters*).

See [DATASETS_AND_ATTRIBUTIONS.md](DATASETS_AND_ATTRIBUTIONS.md) for full provenance, citations, and licenses of all external experimental datasets and third-party modules.

---

## Directory Layout

- `forward_sim.py`: Python port of Baffou's `CGMinSilico` (*Opt. Commun.* 2022) angular-spectrum QLSI simulator.
- `qlsi_physics.py`: 9-peak reference calibration, $D_4$ octant canonicalization, `ASDI` gradient integrator (Bon *et al.*, *Appl. Opt.* 2012), and `QLSI-FTP` baseline.
- `qlsi_models.py`:
  - `DCTHelmholtzProjector`: parameter-free DCT-II Helmholtz projection with dynamic stopband $f_0 = 1/\zeta$ (`bw_w = 0.80`, `bw_t = 0.55`).
  - `_dct_baseband_phase`: analytical $0.45\,f_0$ conjugate baseband anchor $(\phi_{\text{base},1}, \phi_{\text{base},2}, T_0)$.
  - `build_refdiff_stem`: 13-channel reference-differential, contrast-rescaled ($\gamma_{\text{coh}}$) baseband feature stem.
  - `ConjSSModel` (`ResUNet`, `NAFNet`, `SwinIR`) and `SupervisedModel`.
- `fix_datasets.py`: Generates clean `data/test_usaf.npz` and `data/test_led.npz`.
- `run_ol_experiments.py`: Trains and evaluates `ResUNet-FTP`, `ConjSS` (`ResUNet`, `NAFNet`, `SwinIR`), and ablations (`Anchor only`, `Axial-only model`, `No stopband`, `Raw input`), saving `results/ol_metrics.json`.
- `refresh_resunet_main.py`: Re-evaluates / refreshes the main `ConjSS` (`ResUNet`) checkpoint and metrics.
- `run_iter_lbfgs.py`: Per-frame deterministic `Iter-LBFGS` solver baseline (`results/iter_lbfgs_metrics.json`).
- `make_ol_figures.py`: Generates publication figures (`fig2_synthetic_comparison.png`, `fig3_sid4_comparison.png`, `fig4_neurons_comparison.png`).
- `data/`: Synthetic datasets (`meta.npz`, `train.npz`, `val.npz`, `test_id.npz`, `test_usaf.npz`, `test_led.npz`).
- `external_data/230330_RSL50/`: Phasics SID4 SmartLens dataset (`Exp-SID4`, Panadés *et al.*, *ACS Photonics* 2024 / Zenodo `21622221`, CC0 1.0).
- `external_repos/`:
  - `PhaseLAB/`: Live-neuron dataset (`Exp-Neurons`, G. Baffou, *J. Phys. D* 2021, CC BY-NC).
  - `NAFNet_official/`, `SwinIR_official/`: Upstream backbone implementations.
- `checkpoints/`: Pretrained supervised (`ResUNet_Sup.pt`, `NAFNet_Sup.pt`, `SwinIR_Sup.pt`) and self-supervised (`ConjSS-QLSI.pt`, `ResUNet-FTP.pt`, `w_o_Diag-Peaks.pt`, `w_o_Helmholtz-Proj.pt`, `w_o_RefDiff-Base.pt`, `ConjSS-NAFNet.pt`, `ConjSS-SwinIR.pt`) weights.
- `results/`: Evaluated JSON metrics (`ol_metrics.json`, `iter_lbfgs_metrics.json`) and summary tables (`ol_tables.md`).

---

## Methods & Nomenclature (Manuscript Mapping)

| Paper Name | Checkpoint / Function | GT Labels |
|---|---|---:|
| `Oracle-16PS` | Precomputed 16-step phase shifting | 16-PS |
| `QLSI-FTP` | `qlsi_ftp()` ($0.5\,f_0$ window + ASDI) | 0 |
| `ResUNet-Sup` | `checkpoints/supervised/ResUNet_Sup.pt` | 3000 |
| `ResUNet-FTP` | `checkpoints/self_supervised/ResUNet-FTP.pt` | 0 (FTP) |
| **`ConjSS` (`ResUNet`, 247.6k)** | `checkpoints/self_supervised/ConjSS-QLSI.pt` | **0** |
| `Anchor only (d_k = 0)` | `_dct_baseband_phase` + `DCTHelmholtzProjector` | 0 |
| `Axial-only model` | `checkpoints/self_supervised/w_o_Diag-Peaks.pt` | 0 |
| `No stopband` | `checkpoints/self_supervised/w_o_Helmholtz-Proj.pt` | 0 |
| `Raw input` | `checkpoints/self_supervised/w_o_RefDiff-Base.pt` | 0 |
| `Iter-LBFGS` | `run_iter_lbfgs.py` (60 iterations/frame) | 0 |
| `ConjSS` (`NAFNet` / `SwinIR`) | `ConjSS-NAFNet.pt` / `ConjSS-SwinIR.pt` | 0 |

---

## Reproduction Commands

```bash
# 1. Regenerate figures from saved checkpoints and datasets
python3 make_ol_figures.py

# 2. Run per-frame Iter-LBFGS baseline (Table 3)
python3 run_iter_lbfgs.py --max_iter 60

# 3. Full training & evaluation suite (requires ~1 hour on Apple Silicon MPS)
python3 run_ol_experiments.py
```
