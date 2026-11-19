"""
Core pipeline logic for the drug-sensitivity dashboard.

This is a refactor of the original script: same feature engineering,
model inference, and SHAP-based plotting logic, but organized into
functions that can be called repeatedly (e.g. from a Streamlit app)
instead of a single __main__ block that only prints "COMPLETED".
"""

import io
from functools import reduce

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from PIL import Image as PILImage
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

from model import PathPCNet


# --------------------------------------------------------------------------
# Loaders (each of these is expensive, so the app should cache the results)
# --------------------------------------------------------------------------

def load_input_transformation(path):
    """Loads the joblib bundle containing per-modality PCA objects and
    the feature normalization stats (min/max/mean per gene)."""
    return joblib.load(path)


def load_drug_list(path):
    """Loads the table of available drugs and their SMILES strings."""
    return pd.read_csv(path).sort_values("drug_name")


def load_background(path):
    """Loads the SHAP DeepExplainer background sample matrix."""
    return np.load(path)


def load_model(input_dim, checkpoint_path, dropout_rate=0.3):
    """Instantiates PathPCNet and loads trained weights."""
    model = PathPCNet(input_dim, dropout_rate=dropout_rate)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    return model


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------

def compute_cell_features(omics_data_path, input_transformation):
    """Builds the cell-line (omics) side of the feature vector: one row of
    per-pathway PCA components for each of the exp/mut/cnv modalities.
    This does not depend on which drug is being scored, so it only needs
    to be computed once per uploaded omics file."""
    omics_df = pd.read_csv(omics_data_path)
    omics_pcs = []
    for modality in ("exp", "mut", "cnv"):
        df = omics_df[
            omics_df["Data_Modality"].str.lower().str.startswith(modality)
        ].iloc[:, 1:].reset_index(drop=True)

        if modality == "exp":
            for col in df:
                rang = (
                    input_transformation["distributions"][modality][col]["max"]
                    - input_transformation["distributions"][modality][col]["min"]
                )
                df[col] = (
                    df[col] - input_transformation["distributions"][modality][col]["min"]
                ) / rang

        result = pd.DataFrame(index=df.index)

        for pathway in input_transformation["pca"][modality].keys():
            genes = input_transformation["pca"][modality][pathway]["genes"]
            pca = input_transformation["pca"][modality][pathway]["pca"]
            missing_genes = [gene for gene in genes if gene not in df]
            if modality == "exp":
                for gene in missing_genes:
                    df[gene] = input_transformation["distributions"][modality][gene]["mean"]

                for col in genes:
                    if df[col].isna().any():
                        df[col] = df[col].fillna(
                            input_transformation["distributions"][modality][col]["mean"]
                        )
            else:
                fill_value = 0.5 if modality == "cnv" else 0
                for gene in missing_genes:
                    df[gene] = fill_value
                df.fillna(fill_value, inplace=True)

            pcs = pca.transform(df[genes])
            result = result.assign(
                **{
                    f"{modality.upper()}_{pathway}.PC{i + 1}": pcs[:, i].tolist()
                    for i in range(pca.n_components)
                }
            )

        omics_pcs.append(result.reset_index())

    cell_features = reduce(lambda x, y: x.merge(y), omics_pcs).set_index("index")
    return cell_features


def compute_drug_features(smiles_list):
    """Builds the drug side of the feature vector (256-bit Morgan
    fingerprint) for one or more SMILES strings, one row per drug."""
    rows = []
    for smiles in smiles_list:
        molecule = Chem.MolFromSmiles(smiles)
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(molecule, radius=2, nBits=256)
        rows.append(list(fingerprint))
    return pd.DataFrame(rows, columns=(f"bit_{i}" for i in range(256)))


def assemble_feature_matrix(drug_features_df, cell_features_df):
    """Pairs each drug row with the (single-row) cell features, producing
    one feature-matrix row per drug."""
    cell_repeated = pd.concat(
        [cell_features_df.reset_index(drop=True)] * len(drug_features_df),
        ignore_index=True,
    )
    return pd.concat(
        [drug_features_df.reset_index(drop=True), cell_repeated], axis=1
    )


def prepare_feature_data(omics_data_path, drug_smiles, input_transformation):
    """Feature matrix for a single drug against a single omics file."""
    cell_features = compute_cell_features(omics_data_path, input_transformation)
    drug_features = compute_drug_features([drug_smiles])
    return assemble_feature_matrix(drug_features, cell_features)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def gen_shap_drug(shap_values, smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # ---------------------------------------------------------
    # 1. Generate Morgan fingerprint bit information
    # ---------------------------------------------------------
    info = {}

    AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=256,
        bitInfo=info
    )

    # ---------------------------------------------------------
    # 2. Accumulate SHAP values to atoms and bonds
    # ---------------------------------------------------------
    atom_shap = np.zeros(mol.GetNumAtoms())
    bond_shap = np.zeros(mol.GetNumBonds())

    for bit_id, occurrences in info.items():

        shap_score = shap_values[bit_id]

        for atom_idx, radius in occurrences:

            env = Chem.FindAtomEnvironmentOfRadiusN(
                mol,
                radius,
                atom_idx
            )

            atoms_in_env = set()

            for bidx in env:

                bond = mol.GetBondWithIdx(bidx)

                atoms_in_env.update([
                    bond.GetBeginAtomIdx(),
                    bond.GetEndAtomIdx()
                ])

                bond_shap[bidx] += shap_score

            for aid in atoms_in_env:
                atom_shap[aid] += shap_score

    # ---------------------------------------------------------
    # 3. Determine ACTUAL data range
    # ---------------------------------------------------------
    candidates_min = [float(atom_shap.min())] if len(atom_shap) > 0 else [0.0]
    candidates_max = [float(atom_shap.max())] if len(atom_shap) > 0 else [0.0]
    if len(bond_shap) > 0:
        candidates_min.append(float(bond_shap.min()))
        candidates_max.append(float(bond_shap.max()))

    vmin = min(candidates_min)
    vmax = max(candidates_max)
    if vmin == vmax == 0.0:
        vmax = 1e-5

    # ---------------------------------------------------------
    # 4. Green -> White -> Red colormap
    # ---------------------------------------------------------
    cdict = {
        'red': (
            (0.0, 0.0, 0.0),
            (0.5, 1.0, 1.0),
            (1.0, 1.0, 1.0)
        ),

        'green': (
            (0.0, 1.0, 1.0),
            (0.5, 1.0, 1.0),
            (1.0, 0.0, 0.0)
        ),

        'blue': (
            (0.0, 0.0, 0.0),
            (0.5, 1.0, 1.0),
            (1.0, 0.0, 0.0)
        ),
    }

    green_red_cmap = LinearSegmentedColormap(
        'GreenRed',
        cdict
    )

    # ---------------------------------------------------------
    # 5. Normalize around ZERO while preserving
    #    the actual min/max values
    # ---------------------------------------------------------
    if vmin < 0 < vmax:

        # Zero is explicitly placed at the midpoint
        norm = mpl.colors.TwoSlopeNorm(
            vmin=vmin,
            vcenter=0,
            vmax=vmax
        )

    elif vmin >= 0:

        # All values are positive.
        # Zero is placed at the beginning.
        norm = mpl.colors.Normalize(
            vmin=0,
            vmax=vmax
        )

    elif vmax <= 0:

        # All values are negative.
        # Zero is placed at the end.
        norm = mpl.colors.Normalize(
            vmin=vmin,
            vmax=0
        )

    else:

        norm = mpl.colors.Normalize(
            vmin=vmin,
            vmax=vmax
        )

    # ---------------------------------------------------------
    # 6. Convert SHAP values to molecule colors
    # ---------------------------------------------------------
    atom_colors = {
        i: green_red_cmap(
            norm(atom_shap[i])
        )[:3]

        for i in range(mol.GetNumAtoms())

        if atom_shap[i] != 0
    }

    bond_colors = {
        i: green_red_cmap(
            norm(bond_shap[i])
        )[:3]

        for i in range(mol.GetNumBonds())

        if bond_shap[i] != 0
    }

    # ---------------------------------------------------------
    # 7. Draw molecule
    # ---------------------------------------------------------
    drawer = Draw.MolDraw2DCairo(
        1500,
        1000
    )

    opts = drawer.drawOptions()

    opts.atomHighlightsAreCircles = True
    opts.highlightBondWidthMultiplier = 15

    for i in range(mol.GetNumAtoms()):
        opts.atomLabels[i] = (
            mol.GetAtomWithIdx(i).GetSymbol()
        )

    Draw.rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,

        highlightAtoms=list(atom_colors.keys()),
        highlightAtomColors=atom_colors,

        highlightAtomRadii={
            i: 0.35
            for i in atom_colors
        },

        highlightBonds=list(bond_colors.keys()),
        highlightBondColors=bond_colors,
    )

    drawer.FinishDrawing()

    png = drawer.GetDrawingText()

    mol_image = PILImage.open(
        io.BytesIO(png)
    )

    # ---------------------------------------------------------
    # 8. Create figure (compact web-optimized sizing)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=(8, 4.8), dpi=160
    )

    ax.imshow(mol_image)
    ax.axis('off')

    # ---------------------------------------------------------
    # 9. Create colorbar using SAME normalization
    # ---------------------------------------------------------
    sm = mpl.cm.ScalarMappable(
        cmap=green_red_cmap,
        norm=norm
    )

    sm.set_array([])

    cbar = plt.colorbar(
        sm,
        ax=ax,
        orientation='horizontal',
        pad=0.02,
        fraction=0.06,
        aspect=28
    )

    cbar.set_label(
        "Accumulated SHAP Value",
        fontsize=11,
        fontweight='bold'
    )

    # ---------------------------------------------------------
    # 10. Colorbar ticks
    # ---------------------------------------------------------
    if vmin < 0 < vmax:
        cbar.set_ticks([vmin, 0, vmax])
        cbar.set_ticklabels([f"{vmin:.2f}", "0", f"{vmax:.2f}"])
    elif vmin >= 0:
        cbar.set_ticks([0, vmax])
        cbar.set_ticklabels(["0", f"{vmax:.2f}"])
    elif vmax <= 0:
        cbar.set_ticks([vmin, 0])
        cbar.set_ticklabels([f"{vmin:.2f}", "0"])

    cbar.ax.tick_params(labelsize=9)

    # ---------------------------------------------------------
    # 11. Biological interpretation labels
    # ---------------------------------------------------------
    cbar.ax.text(
        -0.02,
        0.5,
        'Sensitive',
        va='center',
        ha='right',
        fontsize=10,
        fontweight='bold',
        color='#1b5e20',
        transform=cbar.ax.transAxes
    )

    cbar.ax.text(
        1.02,
        0.5,
        'Resistant',
        va='center',
        ha='left',
        fontsize=10,
        fontweight='bold',
        color='#b71c1c',
        transform=cbar.ax.transAxes
    )

    for label in cbar.ax.get_xticklabels():
        label.set_fontweight('bold')

    plt.tight_layout()
    return fig

    # ---------------------------------------------------------
    # 12. Layout
    # ---------------------------------------------------------
    plt.tight_layout()

    return fig

def gen_top10_path(df_sorted, explanation_type="pathway"):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)

    omics_cols = ["CNV", "EXP", "MUT"]
    palette = {"CNV": "#4C72B0", "EXP": "#55A868", "MUT": "#C44E52"}

    y_pos = np.arange(len(df_sorted))
    pos_offsets = np.zeros(len(df_sorted))
    neg_offsets = np.zeros(len(df_sorted))

    for mod in omics_cols:
        vals = df_sorted[mod].values
        pos_vals = np.where(vals > 0, vals, 0)
        neg_vals = np.where(vals < 0, vals, 0)

        ax.barh(y_pos, pos_vals, left=pos_offsets, color=palette[mod],
                label=mod, alpha=0.85, height=0.52)
        ax.barh(y_pos, neg_vals, left=neg_offsets, color=palette[mod],
                alpha=0.85, height=0.52)

        pos_offsets += pos_vals
        neg_offsets += neg_vals

    ax.scatter(df_sorted["combined"], y_pos, color="black", edgecolor="white",
               marker="D", s=38, zorder=5, label="Net")

    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([p.replace("PID_", "") for p in df_sorted["index"]], fontsize=8)
    ax.set_xlabel("Contribution Score", fontsize=9, fontweight="bold")
    ax.set_title(
        f"{explanation_type.title()} Omics Decomposition",
        fontsize=10.5, fontweight="bold", pad=8
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="lower right", fontsize=7.5, framealpha=0.85)

    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Drug recommendation: predict IC50 for every drug against one omics file
# --------------------------------------------------------------------------

def predict_all_drugs(input_transformation, drug_list_df, smiles_col, omics_data_path, model):
    """Scores every drug in drug_list_df against the given omics file in a
    single batched forward pass (no SHAP — that's only run for whichever
    drug the user picks to explain afterwards, since SHAP is expensive).

    Returns a copy of drug_list_df with a new 'predicted_ic50' column,
    sorted ascending (lowest/most sensitive first).
    """
    cell_features = compute_cell_features(omics_data_path, input_transformation)
    drug_features = compute_drug_features(drug_list_df[smiles_col].tolist())
    feat_matrix_df = assemble_feature_matrix(drug_features, cell_features)

    X = torch.from_numpy(feat_matrix_df.values.astype('float32'))
    with torch.no_grad():
        model.eval()
        preds = model(X).squeeze(-1).numpy()

    result_df = drug_list_df.reset_index(drop=True).copy()
    result_df["predicted_ic50"] = np.exp(preds)
    result_df.sort_values("predicted_ic50", ascending=True, inplace=True)
    return result_df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Full pipeline: features -> prediction -> SHAP -> figures
# --------------------------------------------------------------------------

def run_pipeline(input_transformation, drug_smiles, omics_data_path, model, background):
    """Runs feature prep, model inference, and SHAP explanation for one
    (drug, omics file) pair.

    Returns
    -------
    dict with keys:
        ic50            : float, model prediction
        drug_cont_fig   : matplotlib Figure, atom/bond-level SHAP on the molecule
        pathway_fig     : matplotlib Figure, top-10 pathway contributions
        gene_fig        : matplotlib Figure, top-10 gene contributions
    """
    feat_matrix_df = prepare_feature_data(omics_data_path, drug_smiles, input_transformation)

    X = torch.from_numpy(feat_matrix_df.values.astype('float32'))
    with torch.no_grad():
        model.eval()
        ic50_tensor = model(X)
    ic50 = float(ic50_tensor.squeeze().item())

    explainer = shap.DeepExplainer(model, torch.tensor(background).float())
    shap_values = explainer.shap_values(X)

    shap_df = pd.DataFrame(shap_values.squeeze(), index=feat_matrix_df.columns).T
    drug_cont_fig = gen_shap_drug(shap_df.iloc[0].values[:256], drug_smiles)

    omics_contributions = shap_df.filter(regex=".*PC1").T[0]
    omics_contributions.index = omics_contributions.index.str.split("_", n=1, expand=True)
    omics_contributions = omics_contributions.unstack(0)
    omics_contributions["combined"] = omics_contributions.sum(axis=1)
    omics_contributions.sort_values(["combined"], key=lambda x: abs(x), ascending=False, inplace=True)
    omics_contributions.index = omics_contributions.index.str.rsplit(".", n=1).str[0]
    pathway_fig = gen_top10_path(omics_contributions.iloc[:10].reset_index(), "pathway")

    omics_gene_contributions = []
    for modality in input_transformation["pca"].keys():
        gene_contributions = []
        for pathway in input_transformation["pca"][modality].keys():
            pca = input_transformation["pca"][modality][pathway]["pca"]
            genes = input_transformation["pca"][modality][pathway]["genes"]
            loadings = pca.components_[0]
            gene_contributions.append(
                pd.DataFrame(
                    np.outer(omics_contributions.loc[pathway][modality.upper()], loadings),
                    columns=genes,
                )
            )
        omics_gene_contributions.append(
            pd.concat(gene_contributions).fillna(0).sum().to_frame(modality.upper())
        )

    gene_contributions = pd.concat(omics_gene_contributions, axis=1).fillna(0)
    gene_contributions["combined"] = gene_contributions.sum(axis=1)
    gene_contributions.sort_values("combined", key=abs, ascending=False, inplace=True)

    gene_fig = gen_top10_path(gene_contributions.iloc[:10].reset_index(), "gene")

    return {
        "ic50": np.exp(ic50),
        "ln_ic50": float(ic50),
        "drug_cont_fig": drug_cont_fig,
        "pathway_fig": pathway_fig,
        "gene_fig": gene_fig,
        "top_pathways": omics_contributions.iloc[:10].reset_index(),
        "top_genes": gene_contributions.iloc[:10].reset_index(),
    }