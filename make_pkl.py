#!/usr/bin/env python
"""Convert par/tim files into pickled (bz2-compressed) Pulsar objects.
Usage:
    python make_psr_pkls.py --parentdir <parentdir> [--datadir results/] [--outdir data/jar/]

    Written by Yang Liu (liuyang@shao.ac.cn)."""

import os
import glob
import bz2
import pickle
import argparse

from enterprise.pulsar import Pulsar


parser = argparse.ArgumentParser(description="Create pickled Pulsar objects from par/tim files")
parser.add_argument('--parentdir', type=str, dest='parentdir', required=True,
                    help='Parent directory containing datadir subdir')
parser.add_argument('--datadir', type=str, dest='datadir', default='results/',
                    help='Directory containing par/tim files (default: results/)')
parser.add_argument('--outdir', type=str, dest='outdir', default='chains/',
                    help='Output directory for .bz2.pkl files (default: chains/)')
args = parser.parse_args()

datadir = os.path.join(args.parentdir, args.datadir)
outdir = os.path.join(args.parentdir, args.outdir, "jar/")
os.makedirs(outdir, exist_ok=True)

parfiles = sorted(glob.glob(datadir + '/J*/*.par'))
timfiles = sorted(glob.glob(datadir + '/J*/*_all.tim'))

for p, t in zip(parfiles, timfiles):
    psr = Pulsar(p, t, ephem='DE440')
    print(f"Name={psr.name}  ntoa={len(psr.toas)}")
    outfile = os.path.join(outdir, f"{psr.name}.bz2.pkl")
    with bz2.BZ2File(outfile, 'wb') as f:
        pickle.dump(psr, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [SAVE] {outfile}")
