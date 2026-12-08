"""FastAPI end-to-end web server for CURVAS-PDACVI: Inference, 3D Slice Viewer, Training Jobs, and Metrics."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy.ndimage import binary_dilation

from curvas.config import build_hardware_config
from curvas.dataset import (
    default_cache_dir,
    discover_curvas_cases,
    load_nifti_canonical,
    unpack_raters,
)
from curvas.inference_engine import load_sitk_image, predict_ct_array, save_sitk_like
from curvas.metrics import (
    VASCULAR_STRUCTURES,
    _max_vi_degrees_per_plane,
    analyze_detected_lesions,
    evaluate_case_all_metrics,
)
from curvas.preprocessing import resample_volume, window_and_normalize_ct

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
WEB_OUTPUT_DIR = PROJECT_ROOT / "data" / "web_outputs"

app = FastAPI(title="CURVAS-PDACVI End-to-End Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Keep at most 3 recent 3D viewer sessions in RAM to protect 14 GB memory
_VIEWER_SESSIONS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_VIEWER_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


class CasePredictRequest(BaseModel):
    dataset_name: str = "synthetic"
    case_id: str
    checkpoint_name: str = "checkpoints_demo"
    use_tta: bool = True


class PipelineJobRequest(BaseModel):
    action: str  # synth | train | calibrate | evaluate
    dataset_name: str = "synthetic"
    checkpoint_name: str = "checkpoints_demo"
    epochs: int = 4
    fast_mode: bool = True
    cases: int = 4


def _resolve_dataset_dir(name: str) -> Path:
    mapping = {
        "raw": PROJECT_ROOT / "data" / "raw",
        "synthetic": PROJECT_ROOT / "data" / "synthetic",
    }
    if name in mapping:
        return mapping[name]
    raise HTTPException(status_code=400, detail=f"Unknown dataset: {name}")


def _resolve_ckpt_dir(name: str) -> Path:
    allowed = {
        "checkpoints": PROJECT_ROOT / "checkpoints",
        "checkpoints_demo": PROJECT_ROOT / "checkpoints_demo",
    }
    if name in allowed:
        return allowed[name]
    raise HTTPException(status_code=400, detail=f"Unknown checkpoint folder: {name}")


def _store_viewer_session(session_id: str, payload: Dict[str, Any]) -> None:
    with _VIEWER_LOCK:
        _VIEWER_SESSIONS[session_id] = payload
        _VIEWER_SESSIONS.move_to_end(session_id)
        while len(_VIEWER_SESSIONS) > 3:
            _VIEWER_SESSIONS.popitem(last=False)


def _checkpoint_summary(name: str, path: Path) -> Dict[str, Any]:
    has_best = (path / "best_model.pt").exists()
    has_last = (path / "last_model.pt").exists()
    cal = None
    if (path / "calibration.json").exists():
        cal = json.loads((path / "calibration.json").read_text(encoding="utf-8"))
    hist = None
    if (path / "training_history.json").exists():
        hist = json.loads((path / "training_history.json").read_text(encoding="utf-8"))
    evals = None
    if (path / "eval_metrics.json").exists():
        evals = json.loads((path / "eval_metrics.json").read_text(encoding="utf-8"))
    return {
        "name": name,
        "ready": has_best or has_last,
        "calibration": cal,
        "training_history": hist,
        "eval_metrics": evals,
    }


def _compute_clinical_vi_risk(pred_bin: np.ndarray, vascular: Optional[np.ndarray]) -> Dict[str, Any]:
    if vascular is None:
        return {}
    risk: Dict[str, Any] = {}
    for vessel_name, vid in VASCULAR_STRUCTURES.items():
        degs = _max_vi_degrees_per_plane(pred_bin, vascular, vid)
        peak_deg = round(max(degs.values()), 1)
        status = (
            "Encasement (>=180°)"
            if peak_deg >= 180.0
            else "Abutment (<180°)"
            if peak_deg > 0.0
            else "No Contact (0°)"
        )
        risk[vessel_name] = {"max_degrees": peak_deg, "planes": degs, "status": status}
    return risk


def _summarize_prediction(
    session_id: str,
    title: str,
    ct_disp: np.ndarray,
    seg_bin: np.ndarray,
    prob_map: np.ndarray,
    spacing: tuple[float, float, float],
    vascular: Optional[np.ndarray],
    metrics: Optional[Dict[str, float]],
    files_out: Dict[str, str],
    ct_hu: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    voxel_ml = float(np.prod(spacing)) / 1000.0
    soft_vol_ml = round(float(prob_map.sum()) * voxel_ml, 3)
    bin_vol_ml = round(float(seg_bin.sum()) * voxel_ml, 3)
    lesion_info = analyze_detected_lesions(seg_bin, prob_map, spacing=spacing, ct_hu=ct_hu)

    # Mean predictive binary entropy in active ROI (prob > 0.05)
    roi = prob_map > 0.05
    if np.any(roi):
        p = np.clip(prob_map[roi], 1e-5, 1.0 - 1e-5)
        entropy = float(np.mean(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))))
    else:
        entropy = 0.0

    # Find slice with largest tumor area per plane for initial viewer positioning
    if np.any(prob_map >= 0.2):
        best_cor = int(np.argmax(prob_map.sum(axis=(1, 2))))
        best_sag = int(np.argmax(prob_map.sum(axis=(0, 2))))
        best_ax = int(np.argmax(prob_map.sum(axis=(0, 1))))
    else:
        best_cor, best_sag, best_ax = (s // 2 for s in ct_disp.shape)

    _store_viewer_session(
        session_id,
        {
            "ct": ct_disp.astype(np.float32),
            "seg": seg_bin.astype(np.uint8),
            "prob": prob_map.astype(np.float32),
            "vascular": vascular.astype(np.uint8) if vascular is not None else None,
            "files": files_out,
        },
    )

    return {
        "session_id": session_id,
        "title": title,
        "shape": list(ct_disp.shape),
        "spacing_mm": [round(float(s), 3) for s in spacing],
        "soft_volume_ml": soft_vol_ml,
        "binary_volume_ml": bin_vol_ml,
        "lesion_count": lesion_info["lesion_count"],
        "lesions": lesion_info["lesions"],
        "roi_entropy_bits": round(entropy, 4),
        "default_slices": {"cor": best_cor, "sag": best_sag, "ax": best_ax},
        "vascular_risk": _compute_clinical_vi_risk(seg_bin, vascular),
        "metrics": metrics,
        "downloads": {
            k: f"/api/download/{session_id}/{k}" for k in files_out
        },
    }


@app.get("/")
async def serve_index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return {"status": "CURVAS-PDACVI API running", "docs": "/docs"}
    return FileResponse(idx)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#090d16"/>'
        '<circle cx="32" cy="32" r="18" fill="none" stroke="#06b6d4" stroke-width="5"/>'
        '<path d="M22 32 H42 M32 22 V42" stroke="#f43f5e" stroke-width="5" stroke-linecap="round"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/status")
async def api_status():
    vm = psutil.virtual_memory()
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if cuda_ok
        else None
    )
    cfg = build_hardware_config()

    datasets = {}
    for ds_name in ("synthetic", "raw"):
        d_path = PROJECT_ROOT / "data" / ds_name
        cases = discover_curvas_cases(d_path)
        datasets[ds_name] = {
            "count": len(cases),
            "cases": [c.case_id for c in cases],
        }

    ckpts = {
        name: _checkpoint_summary(name, PROJECT_ROOT / name)
        for name in ("checkpoints_demo", "checkpoints")
    }

    return {
        "hardware": {
            "cpu_cores": os.cpu_count() or 1,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_total_mb": vram_mb,
            "patch_size": list(cfg.patch_size),
            "base_channels": cfg.base_channels,
        },
        "datasets": datasets,
        "checkpoints": ckpts,
    }


@app.post("/api/predict/case")
async def predict_dataset_case(req: CasePredictRequest):
    ds_dir = _resolve_dataset_dir(req.dataset_name)
    ckpt_dir = _resolve_ckpt_dir(req.checkpoint_name)
    if not (ckpt_dir / "best_model.pt").exists() and not (ckpt_dir / "last_model.pt").exists():
        raise HTTPException(
            status_code=400,
            detail=f"No trained checkpoint found in `{req.checkpoint_name}`. Train a model first.",
        )

    cases = {c.case_id: c for c in discover_curvas_cases(ds_dir)}
    case = cases.get(req.case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"Case `{req.case_id}` not found in `{req.dataset_name}`")

    # Prefer preprocessed memmap space for fast, low-RAM interactive viewing when cached
    cache_case = default_cache_dir(ds_dir) / case.case_id
    t0 = time.perf_counter()
    if (cache_case / "meta.json").exists():
        meta = json.loads((cache_case / "meta.json").read_text(encoding="utf-8"))
        ct_norm = np.load(cache_case / "ct.npy").astype(np.float32)
        from curvas.inference_engine import load_checkpoint_model, sliding_window_predict_volume

        model, cfg, temp = load_checkpoint_model(ckpt_dir)
        dev = next(model.parameters()).device
        prob_map = sliding_window_predict_volume(
            model=model,
            volume=ct_norm,
            patch_size=cfg.patch_size,
            overlap=cfg.sw_overlap,
            device=dev,
            use_tta=req.use_tta,
            use_amp=cfg.use_amp,
            temperature=temp,
        )
        seg_bin = (prob_map >= cfg.binarize_threshold).astype(np.uint8)
        ct_disp = np.clip((ct_norm + 2.5) / 5.0, 0.0, 1.0).astype(np.float32)
        spacing = tuple(float(s) for s in meta["target_spacing"])
        raters = unpack_raters(np.load(cache_case / "raters_packed.npy"), int(meta["num_raters"]))
        staple = np.load(cache_case / "staple.npy") > 0
        vasc = np.load(cache_case / "vascular.npy").astype(np.uint8)
    else:
        ct_raw, spacing = load_nifti_canonical(case.image, dtype=np.float32)
        seg_bin, prob_map = predict_ct_array(ct_raw, ckpt_dir, use_tta=req.use_tta, spacing=spacing)
        ct_disp = np.clip((ct_raw - (-125.0)) / 400.0, 0.0, 1.0).astype(np.float32)
        ct_hu_ref = ct_raw
        raters = [load_nifti_canonical(p, dtype=np.uint8)[0] > 0 for p in case.annotations]
        staple = (load_nifti_canonical(case.staple, dtype=np.uint8)[0] > 0) if case.staple else None
        vasc = load_nifti_canonical(case.vascular, dtype=np.uint8)[0] if case.vascular else None

    voxel_ml = float(np.prod(spacing)) / 1000.0
    metrics = evaluate_case_all_metrics(
        pred_prob=prob_map,
        pred_binary=seg_bin,
        rater_annotations=raters,
        staple_gt=staple,
        vascular_mask=vasc,
        voxel_volume_ml=voxel_ml,
    )
    metrics["inference_s"] = round(time.perf_counter() - t0, 2)

    session_id = f"sess_{uuid.uuid4().hex[:10]}"
    sess_out = WEB_OUTPUT_DIR / session_id
    sess_out.mkdir(parents=True, exist_ok=True)
    import SimpleITK as sitk

    ref_img = sitk.GetImageFromArray(np.transpose(ct_disp, (2, 1, 0)))
    ref_img.SetSpacing(spacing)
    seg_path = save_sitk_like(np.transpose(seg_bin, (2, 1, 0)), ref_img, sess_out / f"{case.case_id}_seg.mha")
    prob_path = save_sitk_like(np.transpose(prob_map, (2, 1, 0)), ref_img, sess_out / f"{case.case_id}_prob.mha")

    res = _summarize_prediction(
        session_id=session_id,
        title=f"{req.dataset_name} / {case.case_id}",
        ct_disp=ct_disp,
        seg_bin=seg_bin,
        prob_map=prob_map,
        spacing=spacing,  # type: ignore[arg-type]
        vascular=vasc,
        metrics=metrics,
        files_out={"segmentation": str(seg_path), "confidence": str(prob_path)},
        ct_hu=locals().get("ct_hu_ref"),
    )
    return res


@app.post("/api/predict/upload")
async def predict_uploaded_ct(
    file: UploadFile = File(...),
    checkpoint_name: str = Form("checkpoints_demo"),
    use_tta: bool = Form(True),
):
    ckpt_dir = _resolve_ckpt_dir(checkpoint_name)
    if not (ckpt_dir / "best_model.pt").exists() and not (ckpt_dir / "last_model.pt").exists():
        raise HTTPException(status_code=400, detail=f"No trained model in `{checkpoint_name}`.")

    session_id = f"sess_{uuid.uuid4().hex[:10]}"
    sess_dir = WEB_OUTPUT_DIR / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "scan.nii.gz").name
    in_path = sess_dir / safe_name
    with in_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    t0 = time.perf_counter()
    if safe_name.lower().endswith(".mha"):
        ref_img, ct_zyx = load_sitk_image(in_path)
        spacing = tuple(float(s) for s in ref_img.GetSpacing()[:3])
        ct_xyz = np.transpose(ct_zyx, (2, 1, 0)).copy()
        seg_xyz, prob_xyz = predict_ct_array(ct_xyz, ckpt_dir, use_tta=use_tta, spacing=spacing)
        ct_disp = np.clip((ct_xyz - (-125.0)) / 400.0, 0.0, 1.0).astype(np.float32)
        seg_out = save_sitk_like(np.transpose(seg_xyz, (2, 1, 0)), ref_img, sess_dir / "pdac_segmentation.mha")
        prob_out = save_sitk_like(np.transpose(prob_xyz, (2, 1, 0)), ref_img, sess_dir / "pdac_confidence.mha")
    else:
        ct_xyz, spacing = load_nifti_canonical(in_path, dtype=np.float32)
        seg_xyz, prob_xyz = predict_ct_array(ct_xyz, ckpt_dir, use_tta=use_tta, spacing=spacing)
        ct_disp = np.clip((ct_xyz - (-125.0)) / 400.0, 0.0, 1.0).astype(np.float32)
        import SimpleITK as sitk

        ref_img = sitk.GetImageFromArray(np.transpose(ct_disp, (2, 1, 0)))
        ref_img.SetSpacing(spacing)
        seg_out = save_sitk_like(np.transpose(seg_xyz, (2, 1, 0)), ref_img, sess_dir / "pdac_segmentation.mha")
        prob_out = save_sitk_like(np.transpose(prob_xyz, (2, 1, 0)), ref_img, sess_dir / "pdac_confidence.mha")

    # Resample display arrays to target_spacing if raw scan is huge so slice viewer stays responsive
    from curvas.preprocessing import resample_volume

    ct_hu_disp = ct_xyz
    if max(ct_disp.shape) > 384:
        ct_disp = resample_volume(ct_disp, spacing, (1.5, 1.5, 2.0), order=1)
        ct_hu_disp = resample_volume(ct_xyz, spacing, (1.5, 1.5, 2.0), order=1)
        seg_xyz = resample_volume(seg_xyz, spacing, (1.5, 1.5, 2.0), order=0)
        prob_xyz = resample_volume(prob_xyz, spacing, (1.5, 1.5, 2.0), order=1)
        spacing = (1.5, 1.5, 2.0)

    return _summarize_prediction(
        session_id=session_id,
        title=safe_name,
        ct_disp=ct_disp,
        seg_bin=seg_xyz,
        prob_map=prob_xyz,
        spacing=spacing,  # type: ignore[arg-type]
        vascular=None,
        metrics={"inference_s": round(time.perf_counter() - t0, 2)},
        files_out={"segmentation": str(seg_out), "confidence": str(prob_out)},
        ct_hu=ct_hu_disp,
    )


@app.get("/api/viewer/{session_id}/slice")
async def render_slice_png(
    session_id: str,
    plane: str = Query("ax", pattern="^(ax|sag|cor)$"),
    idx: int = Query(0, ge=0),
    heat_alpha: float = Query(0.55, ge=0.0, le=1.0),
    show_contour: bool = Query(True),
    show_vessels: bool = Query(True),
):
    with _VIEWER_LOCK:
        sess = _VIEWER_SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Viewer session expired or not found")

    ct = sess["ct"]
    seg = sess["seg"]
    prob = sess["prob"]
    vasc = sess["vascular"]

    axis = {"cor": 0, "sag": 1, "ax": 2}[plane]
    clamped = max(0, min(ct.shape[axis] - 1, idx))

    if plane == "cor":
        ct_sl, seg_sl, prob_sl = ct[clamped, :, :], seg[clamped, :, :], prob[clamped, :, :]
        vasc_sl = vasc[clamped, :, :] if vasc is not None else None
    elif plane == "sag":
        ct_sl, seg_sl, prob_sl = ct[:, clamped, :], seg[:, clamped, :], prob[:, clamped, :]
        vasc_sl = vasc[:, clamped, :] if vasc is not None else None
    else:
        ct_sl, seg_sl, prob_sl = ct[:, :, clamped], seg[:, :, clamped], prob[:, :, clamped]
        vasc_sl = vasc[:, :, clamped] if vasc is not None else None

    # Base RGB grayscale
    gray = np.clip(ct_sl * 255.0, 0, 255).astype(np.float32)
    rgb = np.stack([gray, gray, gray], axis=-1)

    # Vessel anatomical overlay
    if show_vessels and vasc_sl is not None:
        vessel_colors = {
            1: np.array([59, 130, 246], dtype=np.float32),   # PORTA - blue
            2: np.array([168, 85, 247], dtype=np.float32),   # SMV - purple
            3: np.array([249, 115, 22], dtype=np.float32),   # AORTA - orange
            4: np.array([236, 72, 153], dtype=np.float32),   # CELIAC - pink
            5: np.array([20, 184, 166], dtype=np.float32),   # SMA - teal
        }
        for vid, col in vessel_colors.items():
            mask = vasc_sl == vid
            if np.any(mask):
                rgb[mask] = 0.55 * rgb[mask] + 0.45 * col

    # Probabilistic PDAC confidence thermal heatmap
    if heat_alpha > 0.0:
        active = prob_sl >= 0.08
        if np.any(active):
            p = np.clip(prob_sl[active], 0.0, 1.0)
            heat = np.zeros((p.shape[0], 3), dtype=np.float32)
            # Cyan -> Yellow -> Crimson confidence ramp
            heat[:, 0] = np.clip(255.0 * (1.8 * p), 0, 255)
            heat[:, 1] = np.clip(255.0 * (1.5 - 1.4 * np.abs(p - 0.5)), 0, 255)
            heat[:, 2] = np.clip(255.0 * (1.0 - p), 0, 255)
            a = heat_alpha * np.clip(p * 1.25, 0.25, 1.0)[:, None]
            rgb[active] = (1.0 - a) * rgb[active] + a * heat

    # Binary PDAC contour outline in crisp lime green
    if show_contour and np.any(seg_sl > 0):
        s_bin = seg_sl > 0
        contour = binary_dilation(s_bin) ^ s_bin
        rgb[contour] = np.array([74, 222, 128], dtype=np.float32)

    # Rotate 90 deg for standard radiological axial orientation
    rgb_u8 = np.rot90(np.clip(rgb, 0, 255).astype(np.uint8))
    img = Image.fromarray(rgb_u8, mode="RGB")
    if max(img.size) < 384:
        scale = 384 / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/download/{session_id}/{kind}")
async def download_prediction(session_id: str, kind: str):
    with _VIEWER_LOCK:
        sess = _VIEWER_SESSIONS.get(session_id)
    if sess is None or kind not in sess.get("files", {}):
        raise HTTPException(status_code=404, detail="Output file not found")
    fpath = Path(sess["files"][kind])
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="File removed")
    return FileResponse(fpath, filename=fpath.name, media_type="application/octet-stream")


def _run_job_thread(job_id: str, cmd: List[str]) -> None:
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            with _JOBS_LOCK:
                _JOBS[job_id]["logs"].append(line.rstrip())
                _JOBS[job_id]["logs"] = _JOBS[job_id]["logs"][-120:]
        rc = proc.wait()
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed" if rc == 0 else "failed"
            _JOBS[job_id]["returncode"] = rc
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["logs"].append(f"ERROR: {exc}")


@app.post("/api/jobs/run")
async def start_pipeline_job(req: PipelineJobRequest):
    py = sys.executable
    data_dir = str(_resolve_dataset_dir(req.dataset_name))
    ckpt_dir = str(_resolve_ckpt_dir(req.checkpoint_name))

    if req.action == "synth":
        cmd = [py, "-m", "curvas", "synth", "--out-dir", "./data/synthetic", "--cases", str(req.cases)]
    elif req.action == "train":
        cmd = [py, "-m", "curvas", "train", "--data-dir", data_dir, "--out-dir", ckpt_dir, "--epochs", str(req.epochs)]
        if req.fast_mode:
            cmd.append("--fast")
    elif req.action == "calibrate":
        cmd = [py, "-m", "curvas", "calibrate", "--data-dir", data_dir, "--checkpoint-dir", ckpt_dir]
    elif req.action == "evaluate":
        cmd = [py, "-m", "curvas", "evaluate", "--data-dir", data_dir, "--checkpoint-dir", ckpt_dir, "--all"]
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported job action: {req.action}")

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "action": req.action,
            "status": "running",
            "command": " ".join(cmd),
            "logs": [f"Started: {' '.join(cmd)}"],
            "returncode": None,
        }

    t = threading.Thread(target=_run_job_thread, args=(job_id, cmd), daemon=True)
    t.start()
    return _JOBS[job_id]


@app.get("/api/jobs")
async def list_jobs():
    with _JOBS_LOCK:
        return list(_JOBS.values())[-10:]


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
