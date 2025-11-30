import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import Optional, Sequence
import torch
from sklearn.decomposition import PCA

from ..utils.vqvae_utils import compute_transition_matrix


def visualize_reconstruction_and_symbols(model, new_series, chunk_size=80, device='cpu', save_path=None):
    """
    Visualize reconstruction and per-chunk symbol assignments for a trained one-code-per-chunk VQ-VAE.
    """
    model.eval()
    model.to(device)

    if hasattr(model, "chunk_length") and model.chunk_length != chunk_size:
        raise ValueError(f"chunk_size ({chunk_size}) must match model.chunk_length ({model.chunk_length}).")

    n_full = len(new_series) // chunk_size
    if n_full == 0:
        raise ValueError(f"Series too short for chunk_size={chunk_size}. Need at least {chunk_size} points.")
    series_used = new_series[: n_full * chunk_size]
    chunks = np.stack(np.split(series_used, n_full), axis=0) 

    tensor_chunks = torch.tensor(chunks, dtype=torch.float32, device=device).unsqueeze(1)

    with torch.no_grad():
        x_recon, _, _, indices = model(tensor_chunks)
        x_recon = x_recon.squeeze(1).cpu().numpy()
        symbol_ids = indices.squeeze(1).view(-1).cpu().tolist()

    reconstructed_series = x_recon.reshape(-1)
    original_series = series_used

    # Plot 1 Original vs Reconstructed 
    plt.figure(figsize=(14, 5))
    plt.plot(original_series, label="Original", linewidth=1)
    plt.plot(reconstructed_series, label="Reconstructed", linewidth=1)
    plt.title("Original vs Reconstructed Time Series")
    plt.legend()
    for i in range(0, len(original_series) + 1, chunk_size):
        plt.axvline(x=i, color='gray', linestyle='--', linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_path}/org_recon.svg")
    plt.show()

    # Plot 2: Symbol Assignments
    colors = plt.cm.get_cmap("tab20", model.codebook.embedding.num_embeddings)

    fig, ax1 = plt.subplots(figsize=(14, 2.8))
    ax2 = ax1.twinx()

    height = 1.0
    for i, sym in enumerate(symbol_ids):
        start = i * chunk_size
        rect = Rectangle((start, 0.0), chunk_size, height * 0.9,
                         color=colors(sym), alpha=0.4)
        ax1.add_patch(rect)
        ax1.text(start + chunk_size / 2, 0.12, str(sym),
                 ha='center', va='bottom', fontsize=8, color='black')

        ax1.axvline(x=start, color='gray', linestyle='--', linewidth=0.5, alpha=0.6)

    ax1.axvline(x=len(series_used), color='gray', linestyle='--', linewidth=0.5, alpha=0.6)

    # overlay original series
    ax2.plot(original_series, color='black', linewidth=1)
    ax2.set_ylim(np.min(original_series), np.max(original_series))
    ax2.axis('off')

    ax1.set_ylim(0, height)
    ax1.set_yticks([])
    ax1.set_xlim(0, len(series_used))
    ax1.set_title("Symbol Assignments per Chunk (1 per Chunk)")
    plt.tight_layout()
    plt.savefig(f"{save_path}/symbol_assign.svg")
    plt.show()

    return reconstructed_series, symbol_ids


def draw_pca(model, save_path):
    weights = model.codebook.embedding.weight.data.cpu().numpy()
    print(weights.shape)

    pca = PCA(n_components=2)
    proj = pca.fit_transform(weights)

    plt.figure(figsize=(8, 6))
    plt.scatter(proj[:, 0], proj[:, 1], c='gray', alpha=0.7)
    plt.title("PCA of Codebook Embeddings")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)
    plt.savefig(f"{save_path}/code_pca.svg")
    plt.show()


def plot_chunks(chunks: np.ndarray, n: int = 8, title: str = "Chunks", figsize=(12, 6)):
    chunks = np.asarray(chunks)
    N = min(n, chunks.shape[0])
    plt.figure(figsize=figsize)
    for i in range(N):
        plt.subplot(N, 1, i+1)
        if chunks.shape[1] == 1:
            plt.plot(chunks[i, 0], lw=1)
        else:
            for c in range(chunks.shape[1]):
                plt.plot(chunks[i, c], lw=1, label=f"ch{c}" if i == 0 else None)
        if i == 0 and chunks.shape[1] > 1:
            plt.legend(loc="best")
    plt.suptitle(title); plt.tight_layout(); plt.show()


def plot_codebook_prototypes_compact(
    model,
    n_cols: int = 4,              # 4x8 like your screenshot
    figsize: tuple = (10, 8),     # wide-ish, not super tall
    color: str = "blue",
    save_path: str | None = None,
    show: bool = True,
):
    """
    Plot decoded prototypes for every symbol in a compact grid:
    """
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        protos = model.get_code_prototypes().to("cpu").numpy()

    K, C, L = protos.shape
    if C != 1:
        P = protos[:, 0, :]
    else:
        P = protos.squeeze(1)

    n_rows = int(np.ceil(K / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

    x = np.arange(L)

    for k in range(K):
        r = k // n_cols
        c = k % n_cols
        ax = axes[r, c]

        ax.plot(x, P[k], color=color, linewidth=1.2)

        ax.tick_params(axis="both", labelsize=6, pad=1)
        ax.set_xticks([0, L-1])
        ax.set_xticklabels(["0", str(L-1)], fontsize=6)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.set_title(f"Code {k}", fontsize=7)

    for k in range(K, n_rows * n_cols):
        axes[k // n_cols, k % n_cols].axis("off")

    fig.suptitle("VQ-VAE codebook prototypes (Traffic)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)



def plot_code_usage(symbols: np.ndarray | list[int],
                    num_codes: int,
                    title: str = "Code usage frequency",
                    save_path: str | None = None,
                    show: bool = True):
    """
    Bar plot of how often each discrete code appears in the symbolized sequence.
    """
    syms = np.asarray(symbols, dtype=int)
    counts = np.bincount(syms, minlength=num_codes)
    idx = np.arange(num_codes)

    plt.figure(figsize=(8, 4))
    plt.bar(idx, counts, width=0.8, edgecolor="black")
    plt.xlabel("Code index")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    return counts


def plot_transition_matrix(symbols: np.ndarray | list[int],
                           num_codes: int,
                           title: str = "Symbol transition matrix",
                           save_path: str | None = None,
                           show: bool = True,
                           vmax: float | None = None):
    """
    Plot heatmap of P(next | current) transitions between codes.
    """
    P = compute_transition_matrix(symbols, num_codes)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(P, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
    plt.colorbar(im, label="P(next | current)")

    plt.xlabel("Next code")
    plt.ylabel("Current code")
    plt.title(title)

    plt.xticks(range(num_codes), range(num_codes), fontsize=7, rotation=90)
    plt.yticks(range(num_codes), range(num_codes), fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
