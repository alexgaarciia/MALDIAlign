# ============================================================
# PATH CONFIGURATION
# ============================================================
from pathlib import Path
import os

PROJECT_NAME = "MALDIAlign"

cwd = Path().resolve()

target = None
for parent in [cwd] + list(cwd.parents):
    if parent.name == PROJECT_NAME:
        target = parent
        break

if target is not None and target != cwd:
    os.chdir(target)

print("Working directory:", os.getcwd())


# ============================================================
# IMPORTS
# ============================================================
import pickle
import numpy as np
import pandas as pd
import torch
from datetime import datetime

from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import StratifiedKFold

from maldi_nn.models import MaldiTransformer

from src.config.loader import *
from src.data.datasets import *
from src.data.preprocessing import *
from src.evaluation.metrics import metrics_report_mlp
from src.evaluation.eval import load_model, encode_latent, make_loader
from src.finetuning.malditransformer import get_transformer_latent

from models.baselines.mlp import MLPClassifier_Extended
from models.baselines.mlp_latent import LinearProbe_Extended

from models.deep.VAEBernoulli import VAE_Bernoulli_Extended
from models.deep.MultiVAEPrior import MultiVAE_Bernoulli_SpeciesPrior_Extended
from models.deep.DANN import DANNFull_Extended
from models.deep.MultiVAECoral import MultiVAE_CORAL


# ============================================================
# CONFIG
# ============================================================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_PATH = Path(f"experiments/spectral_similarity/results/{timestamp}/domain_clf.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1011]
N_FOLDS = 5
N_PEAKS = 200

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARCH_CONFIGS = {
    "vae": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_bernoulli/20260614_235638",
    "vae_species_head": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_bernoulli/20261109_075609",
    "vae_prior": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_bernoulli/20260614_235109",
    "vae_multidecoder": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_bernoulli/20260614_235237",
    "vae_multidecoder_prior": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_multidecoder_prior/20260409_100009",  # DALMA
    "dann": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/dann/20260412_160450",
    "coral": "/export/usuarios01/agnavarr/MALDIAlign/experiments/results/vae_multidecoder_coral/20260412_160952",
}

MALDIT_FT_CKPT = Path("/export/usuarios01/agnavarr/MALDIAlign/assets/MaldiTransformerXL_ft.ckpt")


# ============================================================
# DATA LOADING
# ============================================================
cfg = load_config()

driams_dict = load_driams(cfg["data"]["DRIAMS_FULL"])
marisma_dict = load_marisma(cfg["data"]["MARISMa_FULL"])
rki_dict = load_rki(cfg["data"]["RKI_FULL"])
msumg_dict = load_msumg(cfg["data"]["MSUMG_FULL"])

species_to_keep = [
    "Klebsiella_Pneumoniae", "Escherichia_Coli", "Staphylococcus_Aureus",
    "Pseudomonas_Aeruginosa", "Enterococcus_Faecium", "Enterobacter_cloacae_complex"
]

mask_driams = np.isin(driams_dict["label"], species_to_keep)
data_driams = driams_dict["data"][mask_driams]
label_driams = driams_dict["label"][mask_driams]
meta_driams = driams_dict["meta"][mask_driams].reset_index(drop=True)
meta_driams["hospital"] = meta_driams["hospital"].str.replace("-", "_", regex=False)

mask_marisma = np.isin(marisma_dict["label"], species_to_keep)
data_marisma = marisma_dict["data"][mask_marisma]
label_marisma = marisma_dict["label"][mask_marisma]

mask_rki = np.isin(rki_dict["label"], species_to_keep)
data_rki = rki_dict["data"][mask_rki]
label_rki = rki_dict["label"][mask_rki]

mask_msumg = np.isin(msumg_dict["label"], species_to_keep)
data_msumg = msumg_dict["data"][mask_msumg]
label_msumg = msumg_dict["label"][mask_msumg]

maskA = meta_driams["hospital"] == "DRIAMS_A"
maskB = meta_driams["hospital"] == "DRIAMS_B"
maskC = meta_driams["hospital"] == "DRIAMS_C"
maskD = meta_driams["hospital"] == "DRIAMS_D"

dataA, labelA = data_driams[maskA], label_driams[maskA]
dataB, labelB = data_driams[maskB], label_driams[maskB]
dataC, labelC = data_driams[maskC], label_driams[maskC]
dataD, labelD = data_driams[maskD], label_driams[maskD]

dataA = row_minmax_normalize(dataA)
dataB = row_minmax_normalize(dataB)
dataC = row_minmax_normalize(dataC)
dataD = row_minmax_normalize(dataD)
data_marisma = row_minmax_normalize(data_marisma)
data_rki = row_minmax_normalize(data_rki)
data_msumg = row_minmax_normalize(data_msumg)


# ============================================================
# POOL ALL 7 DOMAINS
# ============================================================
domain_blocks = [
    ("A", dataA, labelA),
    ("B", dataB, labelB),
    ("C", dataC, labelC),
    ("MARISMA", data_marisma, label_marisma),
    ("RKI", data_rki, label_rki),
    ("D", dataD, labelD),
    ("MSUMG", data_msumg, label_msumg),
]

data_pool = np.vstack([blk[1] for blk in domain_blocks])
species_pool = np.concatenate([blk[2] for blk in domain_blocks])
domain_pool = np.concatenate([np.full(len(blk[1]), blk[0]) for blk in domain_blocks])

strat_label = np.array([f"{d}_{s}" for d, s in zip(domain_pool, species_pool)])

le_domain = LabelEncoder().fit(domain_pool)
y_domain = le_domain.transform(domain_pool)
n_domains = len(le_domain.classes_)
n_species_ckpt = len(np.unique(species_pool))

# ============================================================
# SPECIES ONE-HOT (no usa el espectro en absoluto)
# ============================================================
species_ohe_encoder = OneHotEncoder(sparse_output=False, categories=[species_to_keep])
X_species_ohe = species_ohe_encoder.fit_transform(species_pool.reshape(-1, 1))  # (N, 6)
print(f"X_species_ohe: {X_species_ohe.shape}")


# ============================================================
# DOMAIN CLASSIFIER CV (reused for every space)
# ============================================================
def run_domain_cv(X_pool, space_name, run_rows):
    for seed in SEEDS:
        print(f"\n--- space={space_name} | seed={seed} ---")
        torch.manual_seed(seed)
        np.random.seed(seed)

        outer_skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer_skf.split(X_pool, strat_label)):
            tr_strat = strat_label[tr_idx]
            inner_skf = StratifiedKFold(n_splits=8, shuffle=True, random_state=seed)
            inner_tr_rel, inner_va_rel = next(inner_skf.split(tr_idx, tr_strat))
            tr_idx_final, va_idx = tr_idx[inner_tr_rel], tr_idx[inner_va_rel]

            if space_name in ("original", "species_ohe"):
                model = MLPClassifier_Extended(
                    input_dim=X_pool.shape[1], n_species=n_domains,
                    epochs=200, lr=1e-3, patience=10,
                )
            else:
                model = LinearProbe_Extended(
                    latent_dim=X_pool.shape[1], n_species=n_domains,
                    epochs=200, lr=1e-3, patience=10,
                )

            model.trainloop(
                make_loader(X_pool[tr_idx_final], y_domain[tr_idx_final], shuffle=True),
                make_loader(X_pool[va_idx], y_domain[va_idx]),
                device,
            )

            metrics = metrics_report_mlp(
                make_loader(X_pool[te_idx], y_domain[te_idx]),
                model,
                f"{space_name}-s{seed}-fold{fold_idx}",
                device=device,
                class_names=le_domain.classes_,
            )

            run_rows.append({
                "space": space_name,
                "seed": seed,
                "fold": fold_idx,
                "balanced_accuracy": metrics["Balanced_Accuracy"],
                "f1_macro": metrics["F1_Macro"],
                "recall_macro": metrics["Recall_Macro"],
                "cm": metrics["Confusion Matrix"],
            })

        pd.DataFrame(run_rows).to_csv(OUT_PATH.with_name(OUT_PATH.stem + "_runs.csv"), index=False)

    return run_rows


run_rows = []

# Raw (computed once)
run_rows = run_domain_cv(data_pool, "original", run_rows)

# Species one-hot (no spectrum at all — upper bound from species/domain confounding)
run_rows = run_domain_cv(X_species_ohe, "species_ohe", run_rows)


# ============================================================
# LATENT ENCODING + DOMAIN CV, PER VAE-BASED ARCHITECTURE
# ============================================================
for arch_name, experiment_dir in ARCH_CONFIGS.items():
    print(f"\n===== LATENT ENCODING: {arch_name} =====")
    experiment_dir = Path(experiment_dir)

    if arch_name == "vae_multidecoder_prior":
        model_arch = MultiVAE_Bernoulli_SpeciesPrior_Extended(
            input_dim=data_pool.shape[1], latent_dim=64,
            num_domains=5, n_species=n_species_ckpt)

    elif arch_name == "vae":
        model_arch = VAE_Bernoulli_Extended(
            input_dim=data_pool.shape[1], latent_dim=64)

    elif arch_name == "vae_species_head":
        model_arch = VAE_Bernoulli_Extended(
            input_dim=data_pool.shape[1], latent_dim=64,
            num_domains=1, n_species=n_species_ckpt, use_species_head=True)

    elif arch_name == "vae_prior":
        model_arch = VAE_Bernoulli_Extended(
            input_dim=data_pool.shape[1], latent_dim=64,
            use_species_prior=True, n_species=n_species_ckpt, num_domains=1)

    elif arch_name == "vae_multidecoder":
        model_arch = VAE_Bernoulli_Extended(
            input_dim=data_pool.shape[1], latent_dim=64,
            use_species_prior=False, num_domains=5)

    elif arch_name == "dann":
        model_arch = DANNFull_Extended(
            input_dim=data_pool.shape[1], latent_dim=64,
            n_species=n_species_ckpt, n_domains=5)

    elif arch_name == "coral":
        model_arch = MultiVAE_CORAL(
            input_dim=data_pool.shape[1], latent_dim=64, num_domains=5)

    model_arch = load_model(model_arch, experiment_dir / "model.pth")
    Z_pool = encode_latent(model_arch, data_pool, device)

    run_rows = run_domain_cv(Z_pool, arch_name, run_rows)


# ============================================================
# MALDIT-FT: LATENT ENCODING + DOMAIN CV
# ============================================================
print("\n===== LATENT ENCODING: malditransformer_ft =====")

transformer_model = MaldiTransformer.load_from_checkpoint(MALDIT_FT_CKPT, map_location=device, strict=False)
Z_pool_transformer = get_transformer_latent(data_pool, transformer_model, n_peaks=N_PEAKS, device=device)

run_rows = run_domain_cv(Z_pool_transformer, "malditransformer_ft", run_rows)


# ============================================================
# SUMMARY
# ============================================================
df_runs = pd.DataFrame(run_rows)
df_summary = df_runs.groupby(["space"], sort=False)[["balanced_accuracy", "f1_macro", "recall_macro"]].agg(["mean", "std"])
df_summary.columns = [f"{m}_{s}" for m, s in df_summary.columns]
df_summary = df_summary.reset_index()

chance_row = {
    "space": "random_prediction",
    "balanced_accuracy_mean": 1 / n_domains,
    "balanced_accuracy_std": 0.0,
    "f1_macro_mean": np.nan, "f1_macro_std": np.nan,
    "recall_macro_mean": np.nan, "recall_macro_std": np.nan,
}
df_summary = pd.concat([df_summary, pd.DataFrame([chance_row])], ignore_index=True)

print("\n===== DOMAIN CLASSIFIER: BALANCED ACCURACY =====")
for _, r in df_summary.iterrows():
    print(f"space={r['space']}: {r['balanced_accuracy_mean']:.4f} ± {r['balanced_accuracy_std']:.4f}")

RUNS_PATH = OUT_PATH.with_name(OUT_PATH.stem + "_runs.csv")
df_runs.to_csv(RUNS_PATH, index=False)
df_summary.to_csv(OUT_PATH, index=False)
print("Saved summary:", OUT_PATH)
print("Saved per-fold runs:", RUNS_PATH)
