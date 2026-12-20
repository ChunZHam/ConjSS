# Datasets and External Attributions

This document lists all synthetic and experimental datasets, physical simulation algorithms, and third-party neural architectures used in **ConjSS: Self-Supervised Conjugate Neural Demodulation for Quadriwave Lateral Shearing Interferometry**, together with full author attributions and licenses.

---

## 1. Dataset Overview (Table 1 of the Manuscript)

| Dataset | Local Path | Frames & Shape | Period (px) | $\|M_1\|/M_0$ | Origin / Source | License |
|---|---|---:|---:|---:|---|---|
| **Train / Val** | `data/train.npz`, `data/val.npz` | 3000 / 150 (`120×120`) | 3.00 | 0.500 | Generated with `forward_sim.py` (`CGMinSilico` port) | Code/Derived |
| **Test-ID** | `data/test_id.npz` | 200 (`120×120`) | 3.00 | 0.500 | Generated with `forward_sim.py` (50 frames × 4 shot-noise levels) | Code/Derived |
| **Test-USAF** | `data/test_usaf.npz` | 200 (`120×120`) | 3.00 | 0.500 | Generated with `forward_sim.py` & `fix_datasets.py` (USAF 3-bar, 4–12 px) | Code/Derived |
| **Test-LED** | `data/test_led.npz` | 200 (`120×120`) | 3.00 | 0.181 | Generated with `fix_datasets.py` (Köhler partially coherent LED) | Code/Derived |
| **Exp-SID4** | `external_data/230330_RSL50/230330_RSL50/` | 24 active + 1 ref (`480×640`) | 4.02 | 0.035 | Panadés *et al.* (Zenodo `21622221` / *ACS Photonics* 2024) | CC0 1.0 |
| **Exp-Neurons** | `external_repos/PhaseLAB/examples/all/` | 1 obj + 1 ref (`2160×2160`) | 3.00 | 0.176 | G. Baffou (`PhaseLAB` / *J. Phys. D* 2021) | CC BY-NC |

---

## 2. External Experimental Datasets

### 2.1 `Exp-SID4`: Reconfigurable Thermo-Optic SmartLens Dataset (`external_data/230330_RSL50/`)

- **Dataset Title**: *Wavefront (OPD) and intensity characterization of a reconfigurable thermo-optic SmartLens (sample RSL50-a)*
- **Creators**: Josep M. Panadés, Nadja Rutz, Hadrien M. L. Robert, Raphael T. Steffen, Jose García-Guirado, Gilles Tessier, Romain Quidant, and Pascal Berto (Sorbonne Université / CNRS UMR7210 / INSERM UMRS968 / Institut de la Vision; Nanophotonic Systems Laboratory, ETH Zürich)
- **Zenodo Record & DOI**: `10.5281/zenodo.21622221` (<https://doi.org/10.5281/zenodo.21622221>)
- **Associated Publication**:
  J. M. Panadés, N. Rutz, H. M. L. Robert, R. T. Steffen, J. García-Guirado, G. Tessier, R. Quidant, and P. Berto, "Reconfigurable integrated thermo-optics for aberration correction," *ACS Photonics* **11**(11), 4623–4631 (2024), DOI: `10.1021/acsphotonics.4c01290`.
- **License**: **CC0 1.0 Universal (Public Domain Dedication)**.
- **Files Used**:
  - Reference frame (`10 V` baseline): `00_00_00_10.tif`, `PHA 00_00_00_10.txt`
  - 24 actuated voltage frames (`10–50 V` single-actuator and symmetric sweeps): `V1_V2_V3_V4.tif` and SID4 reference `PHA V1_V2_V3_V4.txt`
  - Original deposit documentation preserved in `external_data/230330_RSL50/230330_RSL50/README.md` and `metadata_depot.md`.
- **Usage Note**: Evaluated strictly **zero-shot** without retraining or fine-tuning. All models predict on the `480×640` interferograms (carrier period $4.02\text{ px}$, modulation contrast $|M_1|/M_0 = 0.035$), downsampled $4\times$ to match the SID4 `120×160` output grid, with mask-aware mean subtraction and zero-reference subtraction against `00_00_00_10`.

### 2.2 `Exp-Neurons`: Live Neurons sCMOS QLSI Dataset (`external_repos/PhaseLAB/examples/all/`)

- **Repository**: `PhaseLAB` — <https://github.com/baffou/PhaseLAB>
- **Creator & Lead Developer**: Guillaume Baffou (Institut Fresnel, CNRS, Aix-Marseille Université), with contributions from Baptiste Marthy, Julien Flamant, and Ermes Peci.
- **Associated Publications**:
  - G. Baffou, "Quantitative phase microscopy using quadriwave lateral shearing interferometry (QLSI): principle, terminology, algorithm and grating shadow description," *J. Phys. D: Appl. Phys.* **54**(29), 294002 (2021), DOI: `10.1088/1361-6463/abfbf9`.
  - G. Baffou, "Wavefront microscopy using quadriwave lateral shearing interferometry: from bioimaging to nanophotonics," *ACS Photonics* **10**(2), 322–339 (2023), DOI: `10.1021/acsphotonics.2c01238`.
- **License**: **Creative Commons Attribution-NonCommercial (CC BY-NC)**. Use, sharing, and adaptation are permitted with attribution for non-commercial purposes only (see `external_repos/PhaseLAB/README.md`).
- **Files Used**:
  - `external_repos/PhaseLAB/examples/all/210924-neurons_0422.tif` ($2160\times2160$ live-neuron interferogram)
  - `external_repos/PhaseLAB/examples/all/REF_20210924_11h_38min_405sec.tif` (matched blank reference frame)
- **Usage Note**: Evaluated **zero-shot** without retraining. No ground truth exists; reconstructions in Fig. 4 compare OPD maps and $|\Delta\mathrm{OPD}|$ relative to `QLSI-FTP` alongside carrier-ring spectral energy ratio.

---

## 3. Forward Simulator & Physical Reconstruction Algorithms

- **`CGMinSilico` Angular-Spectrum QLSI Simulator** (`forward_sim.py`):
  Python port of Guillaume Baffou's `CGMinSilico` MATLAB simulator:
  G. Baffou, "Cross-grating phase microscopy (CGM): In-silico experiment (insilex) algorithm, noise and accuracy," *Opt. Commun.* **521**, 128577 (2022), DOI: `10.1016/j.optcom.2022.128577` (<https://github.com/baffou/CGMinSilico>).
- **ASDI Noniterative Wavefront Integration** (`qlsi_physics.py`):
  Antisymmetric derivative integration (ASDI) following:
  P. Bon, S. Monneret, and B. Wattellier, "Noniterative boundary-artifact-free wavefront reconstruction from its derivatives," *Appl. Opt.* **51**(23), 5698–5704 (2012), DOI: `10.1364/AO.51.005698`.

---

## 4. Third-Party Neural Architectures

- **NAFNet** (`external_repos/NAFNet_official/NAFNet_arch.py`, `arch_util.py`):
  L. Chen, X. Chu, X. Zhang, and J. Sun, "Simple baselines for image restoration," *Proc. ECCV* (2022), pp. 17–33, DOI: `10.1007/978-3-031-20071-7_2` (<https://github.com/megvii-research/NAFNet>, MIT License).
- **SwinIR** (`external_repos/SwinIR_official/network_swinir.py`):
  J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte, "SwinIR: Image restoration using Swin Transformer," *Proc. IEEE/CVF ICCVW* (2021), pp. 1833–1844, DOI: `10.1109/ICCVW54120.2021.00210` (<https://github.com/JingyunLiang/SwinIR>, Apache-2.0 License).
- **U-Net / ResUNet** (`qlsi_models.py`):
  Based on O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," *Proc. MICCAI* (2015), pp. 234–241, DOI: `10.1007/978-3-319-24574-4_28`.
