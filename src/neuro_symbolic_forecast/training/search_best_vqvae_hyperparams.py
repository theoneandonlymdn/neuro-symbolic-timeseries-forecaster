from ..models import VQVAEConfig, VQVAE_OneCodePerChunk
from .vqvae_trainer import EarlyStopping, VQVAETrainer
from ..utils import set_seed, evaluate_avg_loss
from ..viz import draw_pca, visualize_reconstruction_and_symbols

from dataclasses import asdict
from datetime import datetime
from itertools import product

import json, os
import numpy as np
import pandas as pd

def run_vqvae_experiment(
    grid_beta, grid_div, grid_codes, grid_latent,
    base_chunk_len: int,
    loaders,                        # (train_loader, val_loader, test_loader)
    series_for_plots: np.ndarray,   # small slice for visualization
    seed: int = 42,
    device: str = "cuda",
    max_epochs: int = 2000,
    lr: float = 1e-3,
    kmeans_batches: int = 50,
    out_root: str = "experiments"
):
    set_seed(seed)
    os.makedirs(out_root, exist_ok=True)

    train_loader, val_loader, test_loader = loaders
    results = []   # rows for a summary table
    best = {"val_loss": float("inf"), "run_dir": None}

    run_prefix = datetime.now().strftime("%Y%m%d_%H%M%S")

    for beta, div, n_codes, latent_dim in product(grid_beta, grid_div, grid_codes, grid_latent):
        run_name = f"{run_prefix}_codes{n_codes}_latent{latent_dim}_beta{str(beta).replace('.','p')}_div{str(div).replace('.','p')}"
        run_dir = os.path.join(out_root, run_name)
        os.makedirs(run_dir, exist_ok=True)

        vq_cfg = VQVAEConfig(
            input_channels=next(iter(train_loader))[0].shape[1],
            chunk_length=base_chunk_len,
            latent_dim=latent_dim,
            num_codes=n_codes,
            beta=beta,
            diversity_w=div,
            temp=0.5
        )
        model = VQVAE_OneCodePerChunk(vq_cfg)
        trainer = VQVAETrainer(model, device=device, lr=lr, grad_clip=1.0)
        early = EarlyStopping(patience=75, delta=1e-5)
        history = {}

        # Train
        model = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=max_epochs,
            early_stopper=early,
            kmeans_warmstart=True,
            kmeans_batches=kmeans_batches,
            history=history
        )

        val_loss = evaluate_avg_loss(model, val_loader, device=device)
        test_loss = evaluate_avg_loss(model, test_loader, device=device)

        model.save(run_dir)
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        with open(os.path.join(run_dir, "vq_config.json"), "w") as f:
            json.dump(asdict(vq_cfg), f, indent=2)
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump({"val_loss": val_loss, "test_loss": test_loss}, f, indent=2)

        try:
            reconstructed, symbols = visualize_reconstruction_and_symbols(
                model, series_for_plots, chunk_size=base_chunk_len, device=device, save_path=run_dir
            )
        except Exception as e:
            print(f"[warn] reconstruction viz failed: {e}")
        try:
            draw_pca(model, save_path=run_dir)
        except Exception as e:
            print(f"[warn] PCA viz failed: {e}")

        # Record results
        row = {
            "run_dir": run_dir,
            "beta": beta,
            "diversity_w": div,
            "num_codes": n_codes,
            "latent_dim": latent_dim,
            "val_loss": val_loss,
            "test_loss": test_loss
        }
        results.append(row)

        # Track best on validation
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "run_dir": run_dir}

        print(f"[done] {run_name} | val {val_loss:.6f} | test {test_loss:.6f}")

    df = pd.DataFrame(results).sort_values("val_loss")
    df.to_csv(os.path.join(out_root, f"{run_prefix}_summary.csv"), index=False)

    print(f"\nBest model (by val_loss): {best['run_dir']}  val={best['val_loss']:.6f}")
    return df, best
