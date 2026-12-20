"""
Minimal example: load one measurement from the SmartLens (RSL50-a) dataset.

File-naming convention: V1_V2_V3_V4 = applied voltages (volts) on resistors R1-R4.
Requires: numpy  (pip install numpy)
"""
import numpy as np

# Choose a configuration (e.g. all four resistors at 10 V)
config = "10_10_10_10"

# Optical path difference (OPD / phase) map -> 2D array, shape (120, 160)
opd = np.loadtxt(f"PHA {config}.txt")          # unit: micrometres (see README, "Units" note)

# Intensity map, co-registered with the OPD map
intensity = np.loadtxt(f"INT {config}.txt")    # unit: camera counts

print("OPD map shape      :", opd.shape)
print("OPD PtV (max-min)  : %.3f" % (opd.max() - opd.min()))
print("OPD RMS            : %.3f" % opd[opd != 0].std())
print("Intensity map shape:", intensity.shape)

# Summary table (RAW ...): read the header and the single data row
with open(f"RAW {config}.txt", encoding="latin-1") as f:
    lines = f.read().splitlines()
labels = lines[2].split("\t")     # 3rd line holds the column labels
values = lines[3].split("\t")     # 4th line holds the values
summary = dict(zip(labels, values))
print("PtV Phase (RAW)    :", summary.get("PtV Phase"))
print("RMS Phase (RAW)    :", summary.get("RMS Phase"))
print("Strehl ratio       :", summary.get("Strehl ratio"))

# Optional quick-look (uncomment if matplotlib is installed)
# import matplotlib.pyplot as plt
# plt.imshow(np.ma.masked_equal(opd, 0.0)); plt.colorbar(label="OPD (um)"); plt.show()
