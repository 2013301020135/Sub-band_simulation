#!/usr/bin/env python
"""Mask ToAs based on solar angles using the tempo2 general2 plugin.

For every pulsar directory under --resultdir, the script:
  1. Requires <psrn>.par and <psrn>_all.tim in that directory.
  2. Runs tempo2 with the general2 plugin to compute {sat} {solarangle}.
  3. Removes every ToA whose solar angle is <= --mask-angle.
  4. Writes the results to <outdir>/<psrn>/:
        <psrn>.par
        <psrn>_all.tim            (masked)
        <psrn>_out.txt            (raw tempo2 output)
        <psrn>_solarangles.txt    (cleaned MJD solarangle)

    Written by Yang Liu (liuyang@shao.ac.cn)."""

import argparse
import glob
import os
import shutil
import subprocess
import numpy as np


def check_directory(path, make=True):
    """Check if directory exists and create it if not."""
    if make and not os.path.exists(path):
        os.makedirs(path)
    return path


def get_solar_angles(par, tim, angle_file):
    """Run tempo2 general2 to obtain {sat} {solarangle} for every ToA."""
    command = ["tempo2", "-output", "general2", "-f", par, tim, "-s", "{sat} {solarangle}\n", "-nopar"]
    with open(angle_file, "w") as f_out:
        subprocess.run(command, stdout=f_out, check=True)


def parse_solar_angles(angle_file):
    """Parse the tempo2 general2 output and return (mjd_list, solar_angles)."""
    with open(angle_file, "r") as f:
        lines = f.readlines()

    start_idx, end_idx = None, None
    for i, line in enumerate(lines):
        if "Starting general2 plugin" in line:
            start_idx = i + 1
        if "Finished general2 plugin" in line:
            end_idx = i
            break

    mjd_list, solar_angles = [], []
    if start_idx is not None and end_idx is not None:
        for line in lines[start_idx:end_idx]:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    mjd_list.append(float(parts[0]))
                    solar_angles.append(float(parts[1]))
                except ValueError:
                    continue
    return mjd_list, solar_angles


def mask_solar_angle(par, tim, psrn, out_psr_dir, mask_angle=15.0):
    """Mask ToAs in `tim` whose solar angle is <= mask_angle.

    Returns the list of lines to be written to the masked tim file.
    """
    angle_file = os.path.join(out_psr_dir, f"{psrn}_out.txt")
    clean_file = os.path.join(out_psr_dir, f"{psrn}_solarangles.txt")

    get_solar_angles(par, tim, angle_file)
    mjd_list, solar_angles = parse_solar_angles(angle_file)

    with open(clean_file, "w") as f:
        for mjd, angle in zip(mjd_list, solar_angles):
            f.write(f"{mjd} {angle}\n")

    if not solar_angles:
        raise RuntimeError(f"No solar angle data found for {tim}.")

    solar_angles = np.asarray(solar_angles)
    keep_mask = solar_angles > mask_angle

    with open(tim, "r") as f:
        original_lines = f.readlines()

    toa_line_indices = []
    for i, line in enumerate(original_lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped[0] in ("C", "c", "#"):
            continue
        if stripped.startswith(("FORMAT", "MODE", "@", "INCLUDE")):
            continue
        toa_line_indices.append(i)

    if len(toa_line_indices) != len(solar_angles):
        raise ValueError(
            f"TOA number mismatch for {tim}: "
            f"{len(toa_line_indices)} TOA lines in tim, "
            f"{len(solar_angles)} solar angles from tempo2."
        )

    toa_idx_map = {line_idx: toa_idx
                   for toa_idx, line_idx in enumerate(toa_line_indices)}

    kept_lines = []
    for i, line in enumerate(original_lines):
        if i in toa_idx_map:
            if keep_mask[toa_idx_map[i]]:
                kept_lines.append(line)
        else:
            kept_lines.append(line)

    n_total = len(solar_angles)
    n_masked = int(np.sum(~keep_mask))
    print(f"  Solar angle mask (<= {mask_angle:g} deg): "
          f"{n_masked}/{n_total} ToAs removed.")
    return kept_lines


def process_pulsar(psr_dir, outdir, mask_angle):
    """Process one pulsar directory."""
    psrn = os.path.basename(os.path.normpath(psr_dir))

    par = os.path.join(psr_dir, f"{psrn}.par")
    tim = os.path.join(psr_dir, f"{psrn}_all.tim")

    if not os.path.isfile(par):
        raise FileNotFoundError(f"Missing par file: {par}")
    if not os.path.isfile(tim):
        raise FileNotFoundError(f"Missing tim file: {tim}")

    print(f"[processing] {psrn}: par={os.path.basename(par)}, "
          f"tim={os.path.basename(tim)}")

    out_psr_dir = check_directory(os.path.join(outdir, psrn), make=True)

    kept_lines = mask_solar_angle(par, tim, psrn, out_psr_dir, mask_angle)

    out_par = os.path.join(out_psr_dir, os.path.basename(par))
    out_tim = os.path.join(out_psr_dir, os.path.basename(tim))

    shutil.copy2(par, out_par)
    with open(out_tim, "w") as f:
        f.writelines(kept_lines)

    print(f"  Saved: {out_par}")
    print(f"  Saved: {out_tim}")


def main():
    parser = argparse.ArgumentParser(
        description="Mask ToAs based on solar angles using the tempo2 "
                    "general2 plugin."
    )
    parser.add_argument("-r", "--resultdir", type=str, default="results/",
                        help="Directory containing the input pulsar results.")
    parser.add_argument("-o", "--outdir", type=str, default="masked/",
                        help="Directory for the masked results.")
    parser.add_argument("-m", "--mask-angle", type=float, default=15.0,
                        help="Minimum allowed solar angle (deg); ToAs with smaller angles are masked.")
    args = parser.parse_args()

    psr_dirs = sorted(
        d for d in glob.glob(os.path.join(args.resultdir, "*"))
        if os.path.isdir(d)
    )
    if not psr_dirs:
        raise RuntimeError(f"No pulsar directories found in {args.resultdir}")

    print(f"Found {len(psr_dirs)} pulsar(s) under {args.resultdir}.")
    for psr_dir in psr_dirs:
        process_pulsar(psr_dir, args.outdir, args.mask_angle)


if __name__ == "__main__":
    main()
    