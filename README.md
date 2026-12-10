# Atlas Tissue Representation — code and reproduction

**"Atlas-scale representation learning reveals tissue identity as an organizing principle of bulk RNA-seq"**

**Authors:** Amit Pande¹, Bora Uyar¹, Ahmed Tijani Akinfalabi², Marcel Giller¹, Altuna Akalin¹*

¹ Bioinformatics and Omics Data Science Platform, Berlin Institute for Medical Systems Biology (BIMSB), Max Delbrück Center for Molecular Medicine, Berlin, Germany

² University of Potsdam, Potsdam, Germany

*Correspondence- altuna.akalin@mdc-berlin.de*
---

## What is here

```
atlas_tissue_representation/
├── README.md                  ← this file
├── TUTORIAL.md                ← how to use the pre-trained model (get embeddings + predictions)
├── LICENSE                    ← MIT (code)
├── scripts/                   ← analysis and model-training code
│   ├── csv_to_h5.py                  build the HDF5 training compendium from CSVs
│   ├── h5_dataloader.py              memory-safe HDF5 dataloader (see also PR #146)
│   ├── train_denoising_vae_h5.py     train the supervised VAE (standard + denoising)
│   ├── train_denoising_vae.py        DenoisingVAE class + evaluation routine
│   ├── baseline_hvg_knn_v3.py        HVG + kNN baseline for comparison
│   ├── build_v3_webapp_artifacts.py  export embeddings/artifacts for the demo app
│   └── get_embeddings.py             apply the pre-trained model to new data (inference)
├── figures/                   ← final manuscript figures (vector PDF)
│   ├── Figure_1.pdf
│   ├── Figure_2.pdf
│   ├── Figure_3.pdf
│   ├── Figure_4.pdf
│   ├── Figure_5.pdf
│   ├── Figure_6.pdf
│   ├── Figure_7.pdf
│   └── Figure_8.pdf
└── webapp/                    ← HuggingFace demo app (app.py, requirements, sample input)
```

> Note: the HDF5 dataloader is also contributed upstream to the Flexynesis
> package: https://github.com/BIMSBbioinfo/flexynesis/pull/146

---

## Data and model weights (Zenodo)

The following are deposited on Zenodo (DOI: **[10.5281/zenodo.20661013](https://doi.org/10.5281/zenodo.20661013)**):

| Item | Size | Description |
|---|---|---|
| `processed_scaled_411k_tissue_B_h5/` | ~9 GB | HDF5 training compendium — 118,263 train / 28,274 test, 42 UBERON tissues, 16,115 genes |
| `results_denoising_vae_411k_B/` | ~18 GB | Standard + Denoising VAE weights, checkpoints, `results.json`, `target_v3_results.json` |
| `vae_tissue.final_model.pth` | ~8 GB | Trained model weights (used by the demo app) |
| pre-computed embeddings (`embeddings_{train,test}.csv`) | ~190 MB | Latent representations for downstream use |
| BulkFormer embeddings (`ref_emb_bf93M.npy`, `tgt_emb_bf93M.npy`) | ~60 MB | BulkFormer-93M embeddings of reference + TARGET (Figure 6) |

Download these from Zenodo and place them as indicated in the reproduction steps below.

---

## Environment

```bash
mamba create -n atlas_tissue_representation python==3.11
mamba activate atlas_tissue_representation
pip install flexynesis
```

Key dependencies (installed automatically via `pip install flexynesis`):
PyTorch, PyTorch Lightning, h5py (>=3.10), scikit-learn, pandas, numpy, matplotlib.

---

## Reproducing the analyses

> Paths below assume the Zenodo data has been downloaded into the repository
> root. Adjust paths in the scripts' configuration blocks if your layout differs.

**1. Build the HDF5 compendium** (only if rebuilding from source CSVs; otherwise
use the deposited HDF5 directly):
```bash
python scripts/csv_to_h5.py
```

**2. Train the VAE** (standard + denoising variants):
```bash
python scripts/train_denoising_vae_h5.py \
    --data_path processed_scaled_411k_tissue_B_h5 \
    --outdir results_denoising_vae_411k_B \
    --also_train_standard
```

**3. Baseline comparison:**
```bash
python scripts/baseline_hvg_knn_v3.py
```

---

## Manuscript figures

The eight final main figures are available in vector PDF format:

- [Figure 1](figures/Figure_1.pdf)
- [Figure 2](figures/Figure_2.pdf)
- [Figure 3](figures/Figure_3.pdf)
- [Figure 4](figures/Figure_4.pdf)
- [Figure 5](figures/Figure_5.pdf)
- [Figure 6](figures/Figure_6.pdf)
- [Figure 7](figures/Figure_7.pdf)
- [Figure 8](figures/Figure_8.pdf)

---

## Using the pre-trained model

To apply the trained model to your own bulk RNA-seq and get tissue embeddings + predictions, see [TUTORIAL.md](TUTORIAL.md) (or run `python scripts/get_embeddings.py`). Model weights and artifacts are on Zenodo (doi:10.5281/zenodo.20595537).

## Demo app

A live demo runs the trained model on user-supplied bulk RNA-seq:
https://huggingface.co/spaces/akalinLab/flexynesis-tissue-vae

The `webapp/` folder contains the app source and a small sample input
(`test_5samples.csv`).

---

## Licence

- Code (`scripts/`, `webapp/`) — MIT (see `LICENSE`)
- Data and model weights — [Zenodo](https://doi.org/10.5281/zenodo.20661013) — CC-BY-4.0

---

## Contact

amitpande74@gmail.com
