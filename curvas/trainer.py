"""AMP FP16 multi-core 3D training loop using disk memmap preprocessing cache."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from curvas.config import CurvasConfig, build_hardware_config
from curvas.dataset import (
    CurvasCasePaths,
    CurvasMultiRaterDataset,
    default_cache_dir,
    discover_curvas_cases,
    prepare_preprocessed_cache,
    unpack_raters,
)
from curvas.losses import MultiRaterCurvasLoss
from curvas.metrics import compute_classic_dsc, compute_multi_rater_ece, compute_thresh_dsc
from curvas.model import CurvasResUNet3D


def split_cases(cases: List[CurvasCasePaths], val_fraction: float = 0.15) -> tuple[List[CurvasCasePaths], List[CurvasCasePaths]]:
    if len(cases) <= 1:
        return cases, cases
    n_val = max(1, int(round(len(cases) * val_fraction)))
    return cases[:-n_val], cases[-n_val:]


def train_curvas_model(
    data_dir: Path,
    output_dir: Path,
    epochs: Optional[int] = None,
    fast_mode: bool = False,
    cache_dir: Optional[Path] = None,
) -> dict:
    """Train 3D multi-rater uncertainty-aware PDAC segmentation model safely inside 14GB RAM."""
    cases = discover_curvas_cases(data_dir)
    if not cases:
        raise FileNotFoundError(
            f"No CURVAS cases (image.nii.gz + annotation_1..5.nii.gz) found in {data_dir}. "
            "Run `python -m curvas download` or `python -m curvas synth` first."
        )

    cfg: CurvasConfig = build_hardware_config(data_dir=data_dir, epochs_override=epochs, fast_mode=fast_mode)
    resolved_cache = (cache_dir or default_cache_dir(data_dir)).resolve()
    prepare_preprocessed_cache(cases, resolved_cache, cfg)

    train_cases, val_cases = split_cases(cases, val_fraction=0.15)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CurvasMultiRaterDataset(train_cases, cfg, cache_dir=resolved_cache, is_train=True, seed=42)
    workers = 0 if fast_mode else cfg.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=(workers > 0),
        pin_memory=(device.type == "cuda"),
    )

    model = CurvasResUNet3D(
        in_channels=1,
        base_channels=cfg.base_channels,
        use_grad_checkpoint=cfg.use_grad_checkpoint,
    ).to(device)

    criterion = MultiRaterCurvasLoss(
        w_soft_bce=cfg.w_soft_bce,
        w_multi_dice=cfg.w_multi_dice,
        w_volume_crps=cfg.w_volume_crps,
        w_deep_sup=cfg.w_deep_sup,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    print(
        f"[CURVAS Training] Device={device} | Cases={len(train_cases)} train / {len(val_cases)} val | "
        f"Patch={cfg.patch_size} | BaseCh={cfg.base_channels} | Epochs={cfg.epochs} | Workers={workers}"
    )

    best_score = -1.0
    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    from curvas.inference_engine import sliding_window_predict_volume

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            img = batch["image"].to(device, non_blocking=True)
            t_prob = batch["target_prob"].to(device, non_blocking=True)
            v_w = batch["vessel_weights"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(cfg.use_amp and device.type == "cuda")):
                main_logits, ds_logits = model(img)
                loss = criterion(main_logits, ds_logits, t_prob, v_w)
                loss_scaled = loss / cfg.grad_accum_steps

            scaler.scale(loss_scaled).backward()
            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)

        eval_interval = 1 if cfg.epochs <= 10 else 5
        val_dsc = 0.0
        val_thresh = 0.0
        val_ece = 0.0
        if epoch % eval_interval == 0 or epoch == cfg.epochs:
            model.eval()
            dscs, tdscs, eces = [], [], []
            for vc in val_cases[:3]:
                c_dir = resolved_cache / vc.case_id
                meta = json.loads((c_dir / "meta.json").read_text(encoding="utf-8"))
                ct_norm = np.load(c_dir / "ct.npy").astype(np.float32)
                prob_vol = sliding_window_predict_volume(
                    model=model,
                    volume=ct_norm,
                    patch_size=cfg.patch_size,
                    overlap=0.25 if fast_mode else cfg.sw_overlap,
                    device=device,
                    use_tta=False,
                    use_amp=cfg.use_amp,
                )
                packed = np.load(c_dir / "raters_packed.npy")
                raters = unpack_raters(packed, int(meta["num_raters"]))
                staple = np.load(c_dir / "staple.npy") > 0

                dscs.append(compute_classic_dsc(prob_vol >= cfg.binarize_threshold, staple))
                tdscs.append(compute_thresh_dsc(prob_vol, raters))
                eces.append(compute_multi_rater_ece(prob_vol, raters))
                del ct_norm, prob_vol, packed, raters, staple
                gc.collect()

            val_dsc = float(np.mean(dscs))
            val_thresh = float(np.mean(tdscs))
            val_ece = float(np.mean(eces))
            composite = 0.5 * val_dsc + 0.5 * val_thresh - 0.5 * val_ece

            if composite >= best_score:
                best_score = composite
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": cfg.__dict__,
                        "epoch": epoch,
                        "val_classic_dsc": val_dsc,
                        "val_thresh_dsc": val_thresh,
                        "val_multi_rater_ece": val_ece,
                    },
                    output_dir / "best_model.pt",
                )

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_classic_dsc": round(val_dsc, 4),
            "val_thresh_dsc": round(val_thresh, 4),
            "val_ece": round(val_ece, 5),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{cfg.epochs:03d} | loss={avg_loss:.4f} | "
            f"val_dsc={val_dsc:.4f} | val_thresh={val_thresh:.4f} | val_ece={val_ece:.5f}"
        )

    torch.save(
        {"model_state_dict": model.state_dict(), "config": cfg.__dict__, "epoch": cfg.epochs},
        output_dir / "last_model.pt",
    )

    summary = {
        "duration_s": round(time.perf_counter() - t_start, 2),
        "device": str(device),
        "best_composite_score": round(best_score, 4),
        "checkpoint_dir": str(output_dir),
        "cache_dir": str(resolved_cache),
        "history": history,
    }
    (output_dir / "training_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
