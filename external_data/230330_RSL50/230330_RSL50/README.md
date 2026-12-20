# Reconfigurable thermo-optic SmartLens — wavefront (OPD) and intensity characterization dataset (sample RSL50-a)

## Overview

This dataset contains the quantitative wavefront characterization of a **reconfigurable integrated thermo-optic microlens** ("SmartLens", sample **RSL50-a**), acquired in transmission with a commercial quadriwave lateral shearing interferometry (QLSI) wavefront sensor (**SID4, Phasics**) at λ = 605 nm.

The device is a planar micro-optic whose wavefront is shaped by Joule heating of **four independent concentric microresistors**. By applying four independent driving voltages **V1, V2, V3, V4** to these resistors, the local temperature — and hence the refractive index of the thermoresponsive polymer (PDMS) on top of the structure — is reshaped, producing a reconfigurable optical path difference (OPD) in transmission.

For each of **25 voltage configurations**, the dataset provides: the raw interferogram, the reconstructed OPD (phase) map, the intensity map, the analysis mask, the per-measurement metadata (including a modal / Legendre–Zernike decomposition), and a summary table.

These data underlie the wavefront-shaping characterization reported in the related publication (see below).

## Related publication

> Panadés, J. M.; Rutz, N.; Robert, H. M. L.; Steffen, R. T.; García-Guirado, J.; Tessier, G.; Quidant, R.; Berto, P. **Reconfigurable Integrated Thermo-Optics for Aberration Correction.** *ACS Photonics*, 2024. DOI: [10.1021/acsphotonics.4c01290](https://doi.org/10.1021/acsphotonics.4c01290)

## Creators

| Author | Affiliation | ORCID |
|---|---|---|
| Josep M. Panadés | Sorbonne Université, CNRS UMR7210, INSERM UMRS968, Institut de la Vision, Paris, France | — |
| Nadja Rutz | Nanophotonic Systems Laboratory, Dept. of Mechanical and Process Engineering, ETH Zürich, Switzerland | — |
| Hadrien M. L. Robert | Sorbonne Université, CNRS UMR7210, INSERM UMRS968, Institut de la Vision, Paris, France | — |
| Raphael T. Steffen | Nanophotonic Systems Laboratory, ETH Zürich, Switzerland | 0009-0003-5155-4935 |
| Jose García-Guirado | Nanophotonic Systems Laboratory, ETH Zürich, Switzerland | 0000-0003-4574-4356 |
| Gilles Tessier | Sorbonne Université, CNRS UMR7210, INSERM UMRS968, Institut de la Vision, Paris, France | — |
| Romain Quidant (corresponding) | Nanophotonic Systems Laboratory, ETH Zürich, Switzerland | 0000-0001-8995-8976 |
| Pascal Berto (corresponding) | Sorbonne Université, CNRS UMR7210, INSERM UMRS968, Institut de la Vision, Paris, France; Université Paris Cité; Institut Universitaire de France | 0000-0003-1664-257X |

## License

**CC0 1.0 Universal (public domain dedication).** See `LICENSE.txt`. The data may be used, adapted and redistributed without restriction. Citation of the related article is appreciated but not required.

## How the data were produced

OPD responses were measured with a **custom-made transmission microscope**. The SmartLens was illuminated with a halogen lamp, spectrally filtered to **λ = 605 nm (Δλ = 55 nm)** to avoid coherence artefacts. A Köhler illumination provided a high-spatial-coherence, quasi-plane-wave illumination (NA_ill < 0.1). The device was imaged with a **×4 microscope objective (NA = 0.1)** onto a commercial high-resolution wavefront sensor (**SID4, Phasics**; SID4 software v3.5.8, user profile "femtotrain", reference wavelength 605 nm). Sample temperature during acquisition: 25 °C.

The device comprises four concentric microresistors (R1–R4, each ≈ 10 kΩ) driven by an electronic module powered by a 60 V / 10 A supply. The micro-pupil analysed is set by the ~400 µm diameter of the resistive assembly.

Temperature maps reported in the article are *derived* from these OPD maps by a deconvolution procedure and are **not** included here; this dataset provides the primary OPD and intensity measurements.

## Experimental variable and file-naming convention

Each measurement is identified by a four-field code **`V1_V2_V3_V4`** = the four **applied voltages (in volts)** on microresistors R1, R2, R3, R4. Values are two-digit zero-padded; `00` = 0 V (resistor off). Voltage levels used: **0, 10, 20, 30, 40, 50 V**.

The 25 configurations are:

- **Single-actuator sweeps** (one resistor energised, the other three at 0 V), 10 → 50 V:
  - R1: `10_00_00_00`, `20_00_00_00`, `30_00_00_00`, `40_00_00_00`, `50_00_00_00`
  - R2: `00_10_00_00` … `00_50_00_00`
  - R3: `00_00_10_00` … `00_00_50_00`
  - R4: `00_00_00_10` … `00_00_00_50`
- **All four resistors simultaneously at equal voltage**: `10_10_10_10`, `20_20_20_20`, `30_30_30_30`, `40_40_40_40`, `50_50_50_50`

## Files

For **every** configuration `V1_V2_V3_V4` there are six files, plus one global configuration file (151 files total, ≈ 23 MB).

| File | Content | Format |
|---|---|---|
| `V1_V2_V3_V4.tif` | Raw interferogram recorded by the SID4 sensor | TIFF, 16-bit grayscale, 640 × 480 px, uncompressed |
| `PHA V1_V2_V3_V4.txt` | Reconstructed **optical path difference (OPD / phase)** map | ASCII, tab-separated, 160 columns × 120 rows |
| `INT V1_V2_V3_V4.txt` | **Intensity** map (co-registered with the OPD map) | ASCII, tab-separated, 160 columns × 120 rows |
| `MSK V1_V2_V3_V4.msk` | Analysis **mask** applied during reconstruction | Binary (Phasics proprietary), small |
| `ACC V1_V2_V3_V4.xml` | Per-measurement **metadata** produced by SID4 | XML (Phasics `PhasicsData` schema) |
| `RAW V1_V2_V3_V4.txt` | **Summary table** of scalar results and modal coefficients | ASCII, tab-separated, 3 header rows + 1 data row |
| `opticalconfig.txt` | Global acquisition configuration (wavelength, magnification, camera, temperature) | Plain text |

### OPD / intensity maps (`PHA …`, `INT …`)

Plain-text numeric matrices, tab-separated, **160 columns × 120 rows** (the SID4 reconstruction grid; ≈ 4× coarser than the 640 × 480 interferogram). Row order is top-to-bottom of the imaged field. Border pixels outside the mask are set to `0.0000`.

### `RAW …` summary table — data dictionary

One data row per measurement. Columns:

| # | Column | Meaning | Unit |
|---|---|---|---|
| 1 | PtV Phase | Peak-to-valley of the OPD over the pupil | µm (see *Units* note) |
| 2 | RMS Phase | Root-mean-square of the OPD over the pupil | µm |
| 3 | Max Intensity | Maximum intensity value | camera counts |
| 4 | Rectangle | Mask type flag | — |
| 5 | Width (pix) | Mask width | pixels |
| 6 | Height (pix) | Mask height | pixels |
| 7 | Center X (pix) | Mask centre, X | pixels |
| 8 | Center Y (pix) | Mask centre, Y | pixels |
| 9 | Tilt X (mrad) | Residual wavefront tilt, X | mrad |
| 10 | Tilt Y (mrad) | Residual wavefront tilt, Y | mrad |
| 11 | Strehl ratio | Far-field Strehl ratio | dimensionless (0–1) |
| 12 | Legendre | Projection flag | — |
| 13 | Mode (0=RMS,1=PtV) | Normalisation mode of the modal projection | — |
| 14 | PupilSize (mm) Width | Pupil width used for the projection | mm |
| 15 | PupilSize (mm) Height | Pupil height used for the projection | mm |
| 16–30 | P00, P10, P01, P20, P11, P02, P30, P21, P12, P03, P40, P31, P22, P13, P04 | Modal coefficients of the OPD (Legendre polynomial projection, up to 4th order; `Pij` = polynomial order *i* in X and *j* in Y) | µm |

The same scalar results (PtV, RMS, Max Intensity, mask geometry) and additional provenance (software version, reference file, timestamps, wavelength) are also stored in the corresponding `ACC …xml` file.

## Units and conventions

- **Wavelength:** λ = 605 nm (Δλ = 55 nm).
- **OPD / phase (PHA maps, PtV, RMS, `Pij`):** expressed as an optical path difference in **micrometres (µm)** — the SID4/Phasics default export unit. ⚠️ *To be confirmed by the depositor:* the related article presents the OPD normalised in **units of wavelength (λ)**; if the exported files are in µm, divide by 0.605 to obtain values in units of λ at 605 nm.
- **Intensity:** raw camera counts (arbitrary units).
- **Lengths in `RAW`:** pixels for the interferogram grid; millimetres for the pupil size.

## Reading the data

A minimal Python example is provided in `read_data_example.py` (loads an OPD and an intensity map into NumPy arrays and reads the `RAW` summary). The `.txt` maps can also be opened directly in any spreadsheet or plotting software (tab as delimiter, dot as decimal separator).

## Funding

- Agence Nationale de la Recherche — **ANR-21-CE42-0023-01 (PROFIT)** and **ANR-21-CE42-0008 (ELISE)**
- Swiss National Science Foundation — **SNSF 205936 (PROFIT)**
- European Union's Horizon Research and Innovation Programme — **grant agreement No. 101063802**
- Institut Universitaire de France (IUF) — P. Berto

## How to cite this dataset

> Panadés, J. M.; Rutz, N.; Robert, H. M. L.; Steffen, R. T.; García-Guirado, J.; Tessier, G.; Quidant, R.; Berto, P. *Wavefront (OPD) and intensity characterization of a reconfigurable thermo-optic SmartLens (sample RSL50-a).* [Data set]. YEAR, repository, DOI: **[to be assigned on deposit]**.

## Contact

Pascal Berto — CNRS UMR7210, Institut de la Vision, Sorbonne Université — pascal.berto@parisdescartes.fr

---
*Acquisition date: 2023-03-30. Instrument files retain original SID4 timestamps (software creation date 2010).*
