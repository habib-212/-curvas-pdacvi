"""CLI entrypoint for CURVAS-PDACVI (`train`, `calibrate`, `evaluate`, `predict`, `download`, `synth`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from curvas.calibration import fit_optimal_temperature, save_temperature
from curvas.config import build_hardware_config
from curvas.dataset import (
    default_cache_dir,
    discover_curvas_cases,
    load_nifti_canonical,
    prepare_preprocessed_cache,
    unpack_raters,
)
from curvas.inference_engine import (
    load_checkpoint_model,
    load_sitk_image,
    predict_ct_array,
    save_sitk_like,
    sliding_window_predict_volume,
)
from curvas.metrics import evaluate_case_all_metrics
from curvas.trainer import split_cases, train_curvas_model

console = Console()


def _cmd_calibrate(data_dir: Path, ckpt_dir: Path) -> None:
    cases = discover_curvas_cases(data_dir)
    if not cases:
        raise FileNotFoundError(f"No cases found in {data_dir}")
    model, cfg, _ = load_checkpoint_model(ckpt_dir)
    cache_dir = default_cache_dir(data_dir)
    prepare_preprocessed_cache(cases, cache_dir, cfg)
    _, val_cases = split_cases(cases, val_fraction=0.15)
    dev = next(model.parameters()).device

    val_probs = []
    val_raters = []
    for vc in val_cases:
        c_dir = cache_dir / vc.case_id
        meta = json.loads((c_dir / "meta.json").read_text(encoding="utf-8"))
        ct_norm = np.load(c_dir / "ct.npy").astype(np.float32)
        probs = sliding_window_predict_volume(
            model=model,
            volume=ct_norm,
            patch_size=cfg.patch_size,
            overlap=cfg.sw_overlap,
            device=dev,
            use_tta=False,
            use_amp=cfg.use_amp,
            temperature=1.0,
        )
        raters = unpack_raters(np.load(c_dir / "raters_packed.npy"), int(meta["num_raters"]))
        val_probs.append(probs)
        val_raters.append(raters)

    temp, before_ece, after_ece = fit_optimal_temperature(val_probs, val_raters)
    out = save_temperature(ckpt_dir, temp, before_ece, after_ece)
    console.print(
        f"[green]Calibrated Temperature T* = {temp}[/green] | "
        f"ECE: {before_ece:.5f} -> {after_ece:.5f} (saved to {out})"
    )


def _cmd_evaluate(data_dir: Path, ckpt_dir: Path, all_cases: bool = False) -> None:
    cases = discover_curvas_cases(data_dir)
    if not cases:
        raise FileNotFoundError(f"No cases found in {data_dir}")
    _, cfg, _ = load_checkpoint_model(ckpt_dir)
    cache_dir = default_cache_dir(data_dir)
    prepare_preprocessed_cache(cases, cache_dir, cfg)
    _, eval_cases = split_cases(cases, val_fraction=0.15)
    if all_cases:
        eval_cases = cases

    rows = []
    for c in eval_cases:
        ct_raw, zooms = load_nifti_canonical(c.image, dtype=np.float32)
        voxel_ml = float(np.prod(zooms) / 1000.0)
        pred_bin, pred_prob = predict_ct_array(ct_raw, ckpt_dir, use_tta=False, spacing=zooms)
        del ct_raw
        raters = [load_nifti_canonical(p, dtype=np.uint8)[0] > 0 for p in c.annotations]
        staple = (load_nifti_canonical(c.staple, dtype=np.uint8)[0] > 0) if c.staple else None
        vasc = load_nifti_canonical(c.vascular, dtype=np.uint8)[0] if c.vascular else None

        m = evaluate_case_all_metrics(
            pred_prob=pred_prob,
            pred_binary=pred_bin,
            rater_annotations=raters,
            staple_gt=staple,
            vascular_mask=vasc,
            voxel_volume_ml=voxel_ml,
        )
        m["case_id"] = c.case_id
        rows.append(m)

    table = Table(title="CURVAS-PDACVI Evaluation Report")
    table.add_column("Case", style="cyan")
    table.add_column("Classic DSC", justify="right")
    table.add_column("Thresh DSC", justify="right")
    table.add_column("5-Rater ECE", justify="right")
    table.add_column("Volume CRPS", justify="right")
    table.add_column("Mean VI Wass.", justify="right")

    for r in rows:
        table.add_row(
            str(r["case_id"]),
            f"{r['classic_dsc']:.4f}",
            f"{r['thresh_dsc']:.4f}",
            f"{r['multi_rater_ece']:.5f}",
            f"{r['volume_crps']:.4f}",
            f"{r.get('vi_mean_vi_wasserstein', 0.0):.3f}",
        )
    console.print(table)
    (ckpt_dir / "eval_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="curvas", description="CURVAS-PDACVI Multi-Rater Segmentation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    tr_p = sub.add_parser("train", help="Train 3D multi-rater uncertainty-aware model")
    tr_p.add_argument("--data-dir", default="./data/raw")
    tr_p.add_argument("--out-dir", default="./checkpoints")
    tr_p.add_argument("--epochs", type=int, default=None)
    tr_p.add_argument("--fast", action="store_true", help="Fast smoke-test hyperparameters")

    cal_p = sub.add_parser("calibrate", help="Fit temperature scaling on validation set to minimize 5-rater ECE")
    cal_p.add_argument("--data-dir", default="./data/raw")
    cal_p.add_argument("--checkpoint-dir", default="./checkpoints")

    ev_p = sub.add_parser("evaluate", help="Run official CURVAS-PDACVI metrics (DSC, thresh-DSC, ECE, CRPS, VI)")
    ev_p.add_argument("--data-dir", default="./data/raw")
    ev_p.add_argument("--checkpoint-dir", default="./checkpoints")
    ev_p.add_argument("--all", action="store_true", help="Evaluate all cases instead of validation split")

    pr_p = sub.add_parser("predict", help="Predict binary mask + probability matrix on a single CT file")
    pr_p.add_argument("--input", required=True)
    pr_p.add_argument("--output-dir", default="./data/predictions")
    pr_p.add_argument("--checkpoint-dir", default="./checkpoints")

    dl_p = sub.add_parser("download", help="Download official training_set.zip from Zenodo")
    dl_p.add_argument("--out-dir", default="./data/raw")

    sy_p = sub.add_parser("synth", help="Generate synthetic multi-rater NIfTI + MHA dataset for smoke testing")
    sy_p.add_argument("--out-dir", default="./data/synthetic")
    sy_p.add_argument("--cases", type=int, default=4)

    sub.add_parser("hardware", help="Inspect GPU VRAM and hardware-scaled 3D training config")

    sv_p = sub.add_parser("serve", help="Start the CURVAS-PDACVI End-to-End Web UI")
    sv_p.add_argument("--host", default="127.0.0.1")
    sv_p.add_argument("--port", type=int, default=8002)

    args = parser.parse_args(argv)

    if args.command == "train":
        train_curvas_model(
            data_dir=Path(args.data_dir),
            output_dir=Path(args.out_dir),
            epochs=args.epochs,
            fast_mode=args.fast,
        )
    elif args.command == "calibrate":
        _cmd_calibrate(Path(args.data_dir), Path(args.checkpoint_dir))
    elif args.command == "evaluate":
        _cmd_evaluate(Path(args.data_dir), Path(args.checkpoint_dir), all_cases=args.all)
    elif args.command == "predict":
        in_path = Path(args.input)
        ref_img, ct_zyx = load_sitk_image(in_path)
        sitk_spacing = tuple(float(s) for s in ref_img.GetSpacing()[:3])
        ct_xyz = np.transpose(ct_zyx, (2, 1, 0)).copy()
        seg_xyz, prob_xyz = predict_ct_array(ct_xyz, Path(args.checkpoint_dir), spacing=sitk_spacing)
        seg_bin = np.transpose(seg_xyz, (2, 1, 0)).astype(np.uint8)
        prob_map = np.transpose(prob_xyz, (2, 1, 0)).astype(np.float32)
        out_dir = Path(args.output_dir)
        save_sitk_like(seg_bin, ref_img, out_dir / "pdac-segmentation" / in_path.name)
        save_sitk_like(prob_map, ref_img, out_dir / "pdac-confidence" / in_path.name)
        console.print(f"[green]Saved segmentation & confidence outputs to {out_dir}[/green]")
    elif args.command == "download":
        from scripts.download_data import download_curvas_dataset

        download_curvas_dataset(Path(args.out_dir))
    elif args.command == "synth":
        from scripts.generate_synthetic_data import generate_synthetic_dataset

        generate_synthetic_dataset(Path(args.out_dir), num_cases=args.cases, gc_input_dir=Path("./data/gc_test/input"))
        console.print(f"[green]Generated {args.cases} synthetic cases in {args.out_dir}[/green]")
    elif args.command == "hardware":
        cfg = build_hardware_config()
        cuda_ok = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        console.print_json(json.dumps({"gpu": gpu, "cuda": cuda_ok, **cfg.__dict__}, indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("curvas.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main(sys.argv[1:])
