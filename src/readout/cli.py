"""Command line: python -m readout.cli logs.csv --out reports"""
import argparse
from pathlib import Path

import pandas as pd

from .report import build


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clean A/B logs and write a readout.")
    ap.add_argument("csv")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--practical-lift", type=float, default=0.005,
                    help="smallest absolute lift worth shipping (default 0.005 = 0.5 pp)")
    a = ap.parse_args(argv)
    s = build(pd.read_csv(a.csv, dtype={"timestamp": str}), Path(a.out), a.practical_lift)
    print(s["decision"])


if __name__ == "__main__":
    main()
