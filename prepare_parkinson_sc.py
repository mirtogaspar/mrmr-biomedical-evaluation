"""
prepare_parkinson_sc.py -- builds data/Dataset_sc_Parkinson.pkl and data/labels.pkl
from the raw E-MTAB-7303 files (Expression Atlas / ArrayExpress).

Expected input (see README, "Data"):
    data/parkinson_sc_raw/E-MTAB-7303.expression_tpm.mtx
    data/parkinson_sc_raw/E-MTAB-7303.expression_tpm.mtx_cols
    data/parkinson_sc_raw/E-MTAB-7303.expression_tpm.mtx_rows
    data/parkinson_sc_raw/ExpDesign-E-MTAB-7303.tsv

Output:
    data/Dataset_sc_Parkinson.pkl   genes x cells TPM matrix (columns = cell run ids)
    data/labels.pkl                 one row per cell: 0 = normal, 1 = Parkinson's disease
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "parkinson_sc_raw")


def main():
    mtx = os.path.join(RAW, "E-MTAB-7303.expression_tpm.mtx")
    if not os.path.exists(mtx):
        sys.exit(f"Missing {mtx}. Download the raw files first (see README).")
    expr = mmread(mtx).toarray()
    with open(mtx + "_cols") as f:
        cells = [line.strip() for line in f if line.strip()]
    if expr.shape[1] != len(cells):
        raise ValueError(f"matrix has {expr.shape[1]} columns but {len(cells)} cell ids")
    df = pd.DataFrame(expr, columns=cells)

    design = pd.read_csv(os.path.join(RAW, "ExpDesign-E-MTAB-7303.tsv"), sep="\t")
    keep = design["Factor Value[disease]"].isin(["normal", "Parkinson's disease"])
    design = design[keep & design["Assay"].isin(cells)]
    design = design.set_index("Assay").loc[cells].reset_index()   # same order as the matrix
    labels = design[["Sample Characteristic[disease]"]].copy()
    labels["Sample Characteristic[disease]"] = labels["Sample Characteristic[disease]"].map(
        {"normal": 0, "Parkinson's disease": 1})
    if labels.isna().any().any() or len(labels) != df.shape[1]:
        raise ValueError("every cell in the matrix needs a normal/PD label in ExpDesign")

    df.to_pickle(os.path.join(DATA, "Dataset_sc_Parkinson.pkl"))
    labels.to_pickle(os.path.join(DATA, "labels.pkl"))
    print(f"{df.shape[0]} genes x {df.shape[1]} cells; "
          f"{int(labels.iloc[:, 0].sum())} PD cells, {int((labels.iloc[:, 0] == 0).sum())} normal")


if __name__ == "__main__":
    main()
