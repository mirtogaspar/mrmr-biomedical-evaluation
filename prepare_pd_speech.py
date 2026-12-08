"""
prepare_pd_speech.py -- converts the UCI "Parkinson's Disease Classification" CSV
(pd_speech_features.csv, Sakar et al. 2019, UCI id 470) into data/dataset_PD.arff,
the file that jdsa_mrmr.load_dataset("PD_Speech") reads.

Usage:
    python prepare_pd_speech.py path/to/pd_speech_features.csv

The UCI CSV has an extra first line with feature-group names; it is skipped
automatically. Columns 'id', 'gender' and 'class' are written as INTEGER,
all others as REAL. The 'id' column is used only as a subject group label.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "dataset_PD.arff")
INTEGER_COLS = {"id", "gender", "class"}


def read_uci_csv(path):
    with open(path) as f:
        first = f.readline().split(",")[0].strip().strip('"')
    return pd.read_csv(path, skiprows=0 if first == "id" else 1)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    df = read_uci_csv(sys.argv[1])
    for c in ("id", "class"):
        if c not in df.columns:
            raise ValueError(f"column '{c}' not found; is this pd_speech_features.csv?")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("@RELATION parkinson-speech-uci\n\n")
        for c in df.columns:
            f.write(f"@ATTRIBUTE {c} {'INTEGER' if c in INTEGER_COLS else 'REAL'}\n")
        f.write("\n@DATA\n")
        df.to_csv(f, header=False, index=False, lineterminator="\n")
    print(f"wrote {OUT}: {df.shape[0]} recordings, {df['id'].nunique()} subjects, "
          f"{df.shape[1] - 2} features")


if __name__ == "__main__":
    main()
