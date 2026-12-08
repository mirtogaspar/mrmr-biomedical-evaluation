# Data

The datasets are public but are **not** redistributed in this repository.
Download them from the original sources and place them here with the file names below.
`CHECKSUMS.md5` lists the MD5 sums of the exact files used in the paper
(`md5sum -c CHECKSUMS.md5` from this folder) for the downloaded files.

```
data/
├── musk.arff                       # Musk (version 2)
├── phpAmSP4g.arff                  # Breast Cancer Wisconsin (Diagnostic)
├── dataset_PD.arff                 # Parkinson's Disease Classification (speech)
├── parkinson_sc_raw/               # E-MTAB-7303 raw files
│   ├── E-MTAB-7303.expression_tpm.mtx
│   ├── E-MTAB-7303.expression_tpm.mtx_cols
│   ├── E-MTAB-7303.expression_tpm.mtx_rows
│   └── ExpDesign-E-MTAB-7303.tsv
├── Dataset_sc_Parkinson.pkl        # created by prepare_parkinson_sc.py
└── labels.pkl                      # created by prepare_parkinson_sc.py
```

| Dataset (name in code) | Source | What to download | Save as |
|---|---|---|---|
| Parkinson_SC | EMBL-EBI Single Cell Expression Atlas, [E-MTAB-7303](https://www.ebi.ac.uk/gxa/sc/experiments/E-MTAB-7303/downloads) | "Normalised counts files (MatrixMarket format)" (TPM) and the "Experiment design file" | the four files in `parkinson_sc_raw/`, then run `python prepare_parkinson_sc.py` |
| Musk | OpenML [dataset 1116](https://www.openml.org/d/1116) (UCI [Musk v2](https://archive.ics.uci.edu/dataset/75/musk+version+2)) | ARFF file (includes `ID`, `molecule_name`, `conformation_name`) | `musk.arff` |
| Breast_Cancer | OpenML [dataset 1510 "wdbc"](https://www.openml.org/d/1510) (UCI [WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)) | ARFF file | `phpAmSP4g.arff` |
| PD_Speech | UCI [Parkinson's Disease Classification, id 470](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) (Sakar et al., 2019) | `pd_speech_features.csv` | run `python prepare_pd_speech.py path/to/pd_speech_features.csv` to write `dataset_PD.arff` |

Notes

- `prepare_parkinson_sc.py` keeps the 119 cells labelled *normal* or *Parkinson's disease*
  (5 donors) and writes the genes × cells TPM matrix and the 0/1 labels. Its output has
  the same values, cell order and labels as the files used for the paper (the pickles
  themselves are not byte-identical across pandas versions, so they are not in `CHECKSUMS.md5`).
- `dataset_PD.arff` is written by `prepare_pd_speech.py`, so it has no checksum; the
  converter was checked to give the same values and columns as the ARFF used for the paper.
- In PD_Speech the `id` column is the subject identifier. It is used only to group the
  three recordings of each subject in cross-validation, never as a feature.
- Please cite the original data providers when you use these datasets.
