"""Command-Line Interface for Bird-Drone Recognition Project."""

from __future__ import annotations
import argparse
import sys
import shutil
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from bird_drone.common.config import load_config
from bird_drone.datasets.svanstrom import SvanstromDatasetAdapter
from bird_drone.datasets.lat_birddrone import LATBirdDroneDatasetAdapter
from bird_drone.audit.inventory import scan_directory
from bird_drone.audit.validators import run_validation_checks
from bird_drone.audit.reports import generate_markdown_report
from bird_drone.audit.visual_checks import generate_diagnostic_samples
from bird_drone.fusion.pairing import evaluate_pairing_feasibility
from bird_drone.preprocessing.splits import generate_leakage_safe_splits
from bird_drone.preprocessing.frames import extract_yolo_dataset
from bird_drone.preprocessing.crops import extract_crops
from bird_drone.visual.embeddings import (
    load_dinov2_backbone,
    extract_dinov2_embeddings_batch,
    extract_hog_embedding_single,
    compute_class_prototypes,
    evaluate_majority_baseline,
    evaluate_prototype_classifier,
    evaluate_embedding_classifier,
    evaluate_mlp_classifier,
)
from bird_drone.motion.features import extract_dataset_motion_features, FEATURE_NAMES
from bird_drone.motion.classifier import KinematicRandomForestClassifier
from bird_drone.fusion.late_fusion import LateFusionClassifier, evaluate_late_fusion, _eval_at_weight
from bird_drone.analysis.errors import inspect_failure_cases


def get_adapters(config: dict, dataset_arg: str):
    """Instantiate dataset adapters according to CLI argument."""
    adapters = {}
    ds_cfg = config.get("datasets", {})

    if dataset_arg in ("all", "svanstrom"):
        sv_cfg = ds_cfg.get("svanstrom", {})
        root = sv_cfg.get("resolved_root", sv_cfg.get("root_dir", ""))
        adapters["svanstrom"] = SvanstromDatasetAdapter(root, sv_cfg)

    if dataset_arg in ("all", "lat", "lat_birddrone"):
        lat_cfg = ds_cfg.get("lat_birddrone", {})
        root = lat_cfg.get("resolved_root", lat_cfg.get("root_dir", ""))
        adapters["lat_birddrone"] = LATBirdDroneDatasetAdapter(root, lat_cfg)

    return adapters


def cmd_audit(args):
    """Run automated dataset inventory and audit."""
    print(f"\n[1/4] Loading configuration and initializing adapters for dataset: {args.dataset}...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)

    summaries = {}
    all_records = []

    print("[2/4] Discovering files, metadata, and inspecting media streams...")
    for ds_key, adapter in adapters.items():
        print(f" -> Discovering {adapter.name} at: {adapter.root_dir}")
        summary = adapter.discover(deep_video_check=args.deep, video_limit=args.limit)
        summaries[ds_key] = summary

        print(f"    Discovered: {summary.total_files:,} files ({summary.total_size_bytes / (1024*1024):.1f} MB)")
        print(f"    Videos: {summary.video_count}, Annotations: {summary.annotation_file_count}")

        # Read annotations for validation
        print(f" -> Decoding sample annotations (limit_videos={args.limit or 20})...")
        records = adapter.read_annotations(limit_videos=args.limit or 20)
        all_records.extend(records)
        anomalies = adapter.validate_annotations(records)
        summary.anomalies.extend(anomalies)
        print(f"    Decoded {len(records):,} frame records, found {len(anomalies)} anomalies/notices.")

    print("[3/4] Evaluating visual-motion pairing feasibility...")
    pairing_info = evaluate_pairing_feasibility(all_records)
    print(f"    Pairing conclusion: {pairing_info.get('conclusion')}")

    print("[4/4] Generating comprehensive audit report...")
    out_dir = Path(args.output) if args.output else Path(config["resolved_output"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "audit_report.md"

    generate_markdown_report(
        summaries=summaries,
        records=all_records,
        pairing_info=pairing_info,
        output_path=report_file
    )

    # Also dump JSON summary
    json_summary = {k: v.to_dict() for k, v in summaries.items()}
    json_file = out_dir / "audit_summary.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=2)

    print(f"\n[SUCCESS] Audit completed.")
    print(f" -> Markdown report written to: {report_file}")
    print(f" -> JSON statistics written to: {json_file}\n")


def cmd_validate(args):
    """Execute validation checks on annotations."""
    print(f"\n[1/3] Loading adapters for: {args.dataset}...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)

    all_anomalies = []
    print("[2/3] Reading annotations and running 18 Stage 6 validation rules...")
    for ds_key, adapter in adapters.items():
        print(f" -> Validating {adapter.name} (limit_videos={args.limit or 30})...")
        records = adapter.read_annotations(limit_videos=args.limit or 30)
        anomalies = adapter.validate_annotations(records)
        all_anomalies.extend(anomalies)
        print(f"    Records checked: {len(records):,}, Anomalies detected: {len(anomalies)}")

    print("[3/3] Compiling validation anomalies...")
    out_dir = Path(args.output) if args.output else Path(config["resolved_output"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    val_file = out_dir / "validation_anomalies.json"

    with open(val_file, "w", encoding="utf-8") as f:
        json.dump([a.to_dict() for a in all_anomalies], f, indent=2)

    print(f"\n[SUCCESS] Validation finished. Total anomalies: {len(all_anomalies)}")
    print(f" -> Saved to: {val_file}\n")


def cmd_samples(args):
    """Generate diagnostic sample overlays and contact sheets."""
    print(f"\n[1/3] Loading adapters and records for visual QA: {args.dataset}...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)

    records = []
    for ds_key, adapter in adapters.items():
        recs = adapter.read_annotations(limit_videos=args.limit or 25)
        records.extend(recs)

    print(f"[2/3] Generating contact sheets (seed={args.seed})...")
    out_dir = Path(args.output) if args.output else Path(config["resolved_output"]["samples_dir"])
    res = generate_diagnostic_samples(
        records=records,
        adapters=adapters,
        output_dir=out_dir,
        seed=args.seed,
        max_samples_per_category=args.max_samples
    )

    print(f"[3/3] Generated {len(res['generated_sheets'])} contact sheets ({res['sample_count']} samples):")
    for s in res['generated_sheets']:
        print(f" -> {s}")
    if res.get("manifest_path"):
        print(f" -> Manifest CSV: {res['manifest_path']}")
    print("\n[SUCCESS] Visual QA samples ready.\n")


def cmd_pairing(args):
    """Check image-trajectory pairing feasibility."""
    print(f"\n[1/2] Loading annotations for visual-motion pairing: {args.dataset}...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)

    records = []
    for ds_key, adapter in adapters.items():
        recs = adapter.read_annotations(limit_videos=args.limit or 40)
        records.extend(recs)

    print(f"[2/2] Analyzing pairing and track continuity over {len(records):,} records...")
    res = evaluate_pairing_feasibility(records)

    print("\n=== VISUAL-MOTION PAIRING FEASIBILITY REPORT ===")
    print(f"Overall Status: {res.get('conclusion')}")
    print(f"Total Paired Observations: {res.get('total_paired_observations'):,}\n")

    for ds_name, stats in res.get("datasets", {}).items():
        print(f"--- Dataset: {ds_name} ---")
        print(f"  Videos evaluated: {stats.get('total_videos')}")
        print(f"  Videos with verified tracks: {stats.get('videos_with_tracks')}")
        print(f"  Valid annotated frames: {stats.get('valid_annotated_frames'):,}")
        print(f"  Target absent frames: {stats.get('target_absent_frames'):,}")
        print(f"  Unique tracks: {stats.get('unique_tracks')}")
        print(f"  Continuous sequences (>=10 frames): {stats.get('continuous_sequences')}")
        print(f"  Average track length: {stats.get('average_track_length', 0):.1f} frames")
        print(f"  Class breakdown: {stats.get('class_distribution')}")
        print(f"  Pairing supported: {stats.get('pairing_supported')}\n")


def cmd_preprocess(args):
    """Execute leakage-safe partitioning, frame extraction, and causal target crop generation."""
    print(f"\n[1/4] Loading configuration and adapters for preprocessing: {args.dataset}...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)

    print(f"[2/4] Reading annotations (video limit={args.limit or 'all'})...")
    records = []
    for ds_key, adapter in adapters.items():
        recs = adapter.read_annotations(limit_videos=args.limit)
        records.extend(recs)
    print(f" -> Loaded {len(records):,} total annotation records across {len(set(r.source_video_id for r in records))} videos.")

    manifest_dir = Path(config["resolved_output"]["manifests_dir"])
    processed_dir = Path(args.output) if args.output else Path(config["resolved_output"]["processed_dir"])

    print(f"[3/4] Generating session-grouped, leakage-safe video partition (70/15/15)...")
    splits_data = generate_leakage_safe_splits(
        records=records,
        seed=args.seed,
        output_dir=manifest_dir
    )
    video_to_split = splits_data["video_assignments"]
    counts = splits_data["metadata"]["split_counts"]
    print(f" -> Partitioned {len(video_to_split)} unique videos: Train={counts['train']}, Val={counts['val']}, Test={counts['test']}")

    if args.dry_run:
        print("\n[DRY RUN COMPLETE] Split manifests generated. Data writing skipped (--dry-run).")
        return

    print(f"[4/4] Extracting frames and uniform causal crops (stride={args.stride}, max_crops={args.max_crops_per_video}, window={args.window})...")
    if not args.crops_only:
        print(" -> Generating Ultralytics YOLO dataset (RGB & IR)...")
        yolo_res = extract_yolo_dataset(
            records=records,
            video_to_split=video_to_split,
            adapters=adapters,
            output_base_dir=processed_dir / "yolo",
            stride=args.stride,
            max_frames_per_video=args.max_frames_per_video
        )
        print(f"    YOLO dataset complete. Extracted: {yolo_res['extracted_counts']}")
        for mod, ypath in yolo_res["dataset_yamls"].items():
            print(f"    YOLO config: {ypath}")

    if not args.yolo_only:
        # Compute strictly causal past trajectory windows first (stride=1) so every visual crop
        # has an unbroken past window [t - W, t] with zero future lookahead leakage.
        print(" -> Identifying frames with valid causal kinematic histories...")
        df_causal = extract_dataset_motion_features(
            records=records,
            video_to_split=video_to_split,
            window_size=args.window,
            stride=1,
        )
        causal_keys = set(
            zip(df_causal["source_video_id"], df_causal["track_id"].astype(int), df_causal["frame_index"].astype(int))
        )
        print(f" -> Eligible causal visual-motion frames: {len(causal_keys):,}")

        crops_dir = processed_dir / "crops"
        if crops_dir.exists() and not args.keep_existing:
            print(f" -> Cleaning stale crops directory: {crops_dir}")
            shutil.rmtree(crops_dir)

        print(" -> Extracting uniformly sampled padded object crops across video spans...")
        crops_res = extract_crops(
            records=records,
            video_to_split=video_to_split,
            adapters=adapters,
            output_dir=crops_dir,
            stride=max(1, args.stride),
            max_crops_per_video=args.max_crops_per_video,
            causal_keys=causal_keys,
        )
        print(f"    Crops complete. Total: {crops_res['total_crops']:,} crops ({crops_res['class_counts']})")
        print(f"    Crops manifest: {crops_res['manifest_path']}")

    print("\n[SUCCESS] Preprocessing completed successfully.\n")


def cmd_embed(args):
    """Extract DINOv2 and HOG embeddings, tune strictly on val, and evaluate on untouched test."""
    print(f"\n[1/5] Scanning cropped targets manifest...")
    config = load_config(args.config)
    processed_dir = Path(config["resolved_output"]["processed_dir"])
    crops_dir = processed_dir / "crops"
    manifest_csv = crops_dir / "crops_manifest.csv"

    if not manifest_csv.exists():
        print(f"[ERROR] Crops manifest not found at: {manifest_csv}")
        return

    df = pd.read_csv(manifest_csv)
    print(f" -> Found {len(df):,} cropped targets ({dict(df['class_name'].value_counts())})")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f" -> Strict partitions: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")

    embeddings_out = processed_dir / "embeddings"
    embeddings_out.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    train_y = np.array(train_df["canonical_class_id"].values, dtype=int)
    val_y = np.array(val_df["canonical_class_id"].values, dtype=int)
    test_y = np.array(test_df["canonical_class_id"].values, dtype=int)

    summary_records: Dict[str, Any] = {
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    }

    # Baseline: Majority class fitted strictly on train
    maj_metrics = evaluate_majority_baseline(train_y, test_y)
    summary_records["majority_baseline"] = {
        k: v for k, v in maj_metrics.items() if k not in ("predictions", "probabilities")
    }
    print(f"\n === Reference Baseline (Majority Class) [Test N={len(test_y)}] ===")
    print(f"  Accuracy: {maj_metrics['accuracy']*100:.2f}% | Macro-F1: {maj_metrics['macro_f1']:.4f} | CM: {maj_metrics['confusion_matrix']}")

    val_results_df = val_df.copy()
    test_results_df = test_df.copy()

    if args.method in ("dinov2", "all"):
        dino_tr_p = embeddings_out / "dinov2_train.npy"
        dino_va_p = embeddings_out / "dinov2_val.npy"
        dino_te_p = embeddings_out / "dinov2_test.npy"

        if not args.recompute and dino_tr_p.exists() and dino_va_p.exists() and dino_te_p.exists():
            train_X_dino = np.load(str(dino_tr_p))
            val_X_dino = np.load(str(dino_va_p))
            test_X_dino = np.load(str(dino_te_p))
            if len(train_X_dino) == len(train_df) and len(val_X_dino) == len(val_df) and len(test_X_dino) == len(test_df):
                print(f"\n[2/5] Loaded cached DINOv2 embeddings matching current split sizes.")
            else:
                args.recompute = True

        if args.recompute or not (dino_tr_p.exists() and dino_va_p.exists() and dino_te_p.exists()):
            print(f"\n[2/5] Extracting DINOv2 embeddings ({args.model_name}, frozen backbone)...")
            processor, model, device = load_dinov2_backbone(args.model_name)
            print(f" -> Model loaded on device: {device}", flush=True)
            train_X_dino = extract_dinov2_embeddings_batch(train_df["crop_path"].tolist(), processor, model, device, batch_size=args.batch_size)
            val_X_dino = extract_dinov2_embeddings_batch(val_df["crop_path"].tolist(), processor, model, device, batch_size=args.batch_size)
            test_X_dino = extract_dinov2_embeddings_batch(test_df["crop_path"].tolist(), processor, model, device, batch_size=args.batch_size)

            prototypes = compute_class_prototypes(train_X_dino, train_y)
            np.save(str(dino_tr_p), train_X_dino)
            np.save(str(dino_va_p), val_X_dino)
            np.save(str(dino_te_p), test_X_dino)
            if 0 in prototypes:
                np.save(str(embeddings_out / "bird_prototype_dinov2.npy"), prototypes[0]["average"])
            if 1 in prototypes:
                np.save(str(embeddings_out / "drone_prototype_dinov2.npy"), prototypes[1]["average"])

        print("\n[3/5] Evaluating DINOv2 Models (tuning hyperparams on Val -> testing untouched Test)...")
        proto_metrics = evaluate_prototype_classifier(train_X_dino, train_y, test_X_dino, test_y)
        dino_svm_val = evaluate_embedding_classifier(train_X_dino, train_y, val_X_dino, val_y)
        dino_svm_test = evaluate_embedding_classifier(
            train_X_dino, train_y, test_X_dino, test_y, val_X=val_X_dino, val_y=val_y
        )
        # Ensure val predictions come from the exact same selected_c classifier
        dino_svm_val = evaluate_embedding_classifier(
            train_X_dino, train_y, val_X_dino, val_y, c_param=dino_svm_test["selected_c"]
        )

        dino_mlp_test = evaluate_mlp_classifier(
            train_X_dino, train_y, test_X_dino, test_y, val_X=val_X_dino, val_y=val_y
        )
        dino_mlp_val = evaluate_mlp_classifier(
            train_X_dino, train_y, val_X_dino, val_y, alpha_grid=[dino_mlp_test["selected_alpha"]]
        )
        # Re-fit final MLP cleanly with locked alpha on train
        from sklearn.neural_network import MLPClassifier
        mlp_clf = dino_mlp_test["classifier"]
        joblib.dump(dino_svm_test["classifier"], str(models_dir / "dinov2_svm.joblib"))
        joblib.dump(mlp_clf, str(models_dir / "dinov2_mlp.joblib"))

        # Modality & Dataset Breakdown on untouched Test for DINOv2+MLP
        by_stratum = {}
        for (ds, mod), idx_df in test_df.groupby(["dataset", "modality"]):
            idx = idx_df.index.values
            m_acc = float(accuracy_score(test_y[idx], dino_mlp_test["predictions"][idx]))
            _, _, m_f1, _ = precision_recall_fscore_support(test_y[idx], dino_mlp_test["predictions"][idx], average="macro", zero_division=0)
            by_stratum[f"{ds}_{mod}"] = {"n": int(len(idx)), "accuracy": m_acc, "macro_f1": float(m_f1)}

        # Cross-dataset transfer check (DINOv2+MLP)
        sv_tr_m = (train_df["dataset"] == "svanstrom").values
        lat_te_m = (test_df["dataset"] == "lat_birddrone").values
        sv_to_lat = evaluate_mlp_classifier(train_X_dino[sv_tr_m], train_y[sv_tr_m], test_X_dino[lat_te_m], test_y[lat_te_m])

        for label, m in [
            ("DINOv2 Cosine Prototype", proto_metrics),
            (f"DINOv2 + Calibrated Linear SVM (C={dino_svm_test['selected_c']})", dino_svm_test),
            (f"DINOv2 + Syllabus MLP (alpha={dino_mlp_test['selected_alpha']})", dino_mlp_test),
        ]:
            print(f" === {label} [Untouched Test] ===")
            print(f"  Accuracy: {m['accuracy']*100:.2f}% | Macro-F1: {m['macro_f1']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | CM: {m['confusion_matrix']}")
        print(f"  -> By Dataset/Modality (MLP): {by_stratum}")
        print(f"  -> Cross-Dataset Transfer (Train Svanstrom -> Test LAT, MLP): Acc={sv_to_lat['accuracy']*100:.2f}%, F1={sv_to_lat['macro_f1']:.4f}")

        summary_records["dinov2_prototype"] = {k: v for k, v in proto_metrics.items() if k not in ("predictions", "probabilities")}
        summary_records["dinov2_svm"] = {k: v for k, v in dino_svm_test.items() if k not in ("predictions", "probabilities", "classifier")}
        summary_records["dinov2_mlp"] = {k: v for k, v in dino_mlp_test.items() if k not in ("predictions", "probabilities", "classifier")}
        summary_records["dinov2_mlp_by_stratum"] = by_stratum
        summary_records["cross_dataset_sv_to_lat_mlp"] = {k: v for k, v in sv_to_lat.items() if k not in ("predictions", "probabilities", "classifier")}

        val_results_df["dino_svm_pred"] = evaluate_embedding_classifier(train_X_dino, train_y, val_X_dino, val_y, c_param=dino_svm_test["selected_c"])["predictions"]
        val_results_df["dino_svm_p_drone"] = evaluate_embedding_classifier(train_X_dino, train_y, val_X_dino, val_y, c_param=dino_svm_test["selected_c"])["probabilities"]
        val_results_df["dino_mlp_pred"] = mlp_clf.predict(val_X_dino)
        val_results_df["dino_mlp_p_drone"] = mlp_clf.predict_proba(val_X_dino)[:, 1]

        test_results_df["dino_svm_pred"] = dino_svm_test["predictions"]
        test_results_df["dino_svm_p_drone"] = dino_svm_test["probabilities"]
        test_results_df["dino_mlp_pred"] = dino_mlp_test["predictions"]
        test_results_df["dino_mlp_p_drone"] = dino_mlp_test["probabilities"]
        test_results_df["dino_proto_pred"] = proto_metrics["predictions"]
        test_results_df["dino_proto_p_drone"] = proto_metrics["probabilities"]

    if args.method in ("hog", "all"):
        print(f"\n[4/5] Extracting Classical HOG Features (Dalal-Triggs)...")
        hog_tr_p = embeddings_out / "hog_train.npy"
        hog_va_p = embeddings_out / "hog_val.npy"
        hog_te_p = embeddings_out / "hog_test.npy"

        if not args.recompute and hog_tr_p.exists() and hog_va_p.exists() and hog_te_p.exists():
            train_X_hog = np.load(str(hog_tr_p))
            val_X_hog = np.load(str(hog_va_p))
            test_X_hog = np.load(str(hog_te_p))
            if len(train_X_hog) != len(train_df) or len(val_X_hog) != len(val_df) or len(test_X_hog) != len(test_df):
                args.recompute = True

        if args.recompute or not (hog_tr_p.exists() and hog_va_p.exists() and hog_te_p.exists()):
            train_X_hog = np.array([extract_hog_embedding_single(p) for p in train_df["crop_path"].tolist()])
            val_X_hog = np.array([extract_hog_embedding_single(p) for p in val_df["crop_path"].tolist()])
            test_X_hog = np.array([extract_hog_embedding_single(p) for p in test_df["crop_path"].tolist()])
            np.save(str(hog_tr_p), train_X_hog)
            np.save(str(hog_va_p), val_X_hog)
            np.save(str(hog_te_p), test_X_hog)

        hog_test = evaluate_embedding_classifier(
            train_X_hog, train_y, test_X_hog, test_y, val_X=val_X_hog, val_y=val_y
        )
        hog_clf = hog_test["classifier"]
        joblib.dump(hog_clf, str(models_dir / "hog_svm.joblib"))

        print(f" === Classical HOG + Calibrated SVM (C={hog_test['selected_c']}) [Untouched Test] ===")
        print(f"  Accuracy: {hog_test['accuracy']*100:.2f}% | Macro-F1: {hog_test['macro_f1']:.4f} | ROC-AUC: {hog_test['roc_auc']:.4f} | CM: {hog_test['confusion_matrix']}")

        summary_records["hog_svm"] = {k: v for k, v in hog_test.items() if k not in ("predictions", "probabilities", "classifier")}

        val_results_df["hog_pred"] = hog_clf.predict(val_X_hog)
        val_results_df["hog_p_drone"] = hog_clf.predict_proba(val_X_hog)[:, 1]
        test_results_df["hog_pred"] = hog_test["predictions"]
        test_results_df["hog_p_drone"] = hog_test["probabilities"]

    # Svanstrom-only ablation (strictly excluding LAT-BirdDrone from train, val, and test)
    if args.method == "all" and (train_df["dataset"] == "svanstrom").any() and (test_df["dataset"] == "svanstrom").any():
        sv_tr = (train_df["dataset"] == "svanstrom").values
        sv_va = (val_df["dataset"] == "svanstrom").values
        sv_te = (test_df["dataset"] == "svanstrom").values

        sv_maj = evaluate_majority_baseline(train_y[sv_tr], test_y[sv_te])
        sv_hog = evaluate_embedding_classifier(train_X_hog[sv_tr], train_y[sv_tr], test_X_hog[sv_te], test_y[sv_te], val_X=val_X_hog[sv_va], val_y=val_y[sv_va])
        sv_dsvm = evaluate_embedding_classifier(train_X_dino[sv_tr], train_y[sv_tr], test_X_dino[sv_te], test_y[sv_te], val_X=val_X_dino[sv_va], val_y=val_y[sv_va])
        sv_dmlp = evaluate_mlp_classifier(train_X_dino[sv_tr], train_y[sv_tr], test_X_dino[sv_te], test_y[sv_te], val_X=val_X_dino[sv_va], val_y=val_y[sv_va])

        val_results_df["sv_only_dino_mlp_p_drone"] = np.nan
        val_results_df.loc[sv_va, "sv_only_dino_mlp_p_drone"] = sv_dmlp["classifier"].predict_proba(val_X_dino[sv_va])[:, 1]
        test_results_df["sv_only_dino_mlp_p_drone"] = np.nan
        test_results_df.loc[sv_te, "sv_only_dino_mlp_p_drone"] = sv_dmlp["probabilities"]

        summary_records["svanstrom_only_ablation"] = {
            "split_sizes": {"train": int(sv_tr.sum()), "val": int(sv_va.sum()), "test": int(sv_te.sum())},
            "majority": {k: v for k, v in sv_maj.items() if k not in ("predictions", "probabilities")},
            "hog_svm": {k: v for k, v in sv_hog.items() if k not in ("predictions", "probabilities", "classifier")},
            "dinov2_svm": {k: v for k, v in sv_dsvm.items() if k not in ("predictions", "probabilities", "classifier")},
            "dinov2_mlp": {k: v for k, v in sv_dmlp.items() if k not in ("predictions", "probabilities", "classifier")},
        }
        print(f" === Svanstrom-Only Visual Ablation (No LAT Data) [Test N={int(sv_te.sum())}] ===")
        print(f"  Majority: {sv_maj['accuracy']*100:.2f}% | HOG+SVM: {sv_hog['accuracy']*100:.2f}% | DINOv2+SVM: {sv_dsvm['accuracy']*100:.2f}% | DINOv2+MLP: {sv_dmlp['accuracy']*100:.2f}% (F1={sv_dmlp['macro_f1']:.4f})")

    print(f"\n[5/5] Saving Visual Val & Test predictions & summary JSON...")
    val_pred_csv = embeddings_out / "visual_val_predictions.csv"
    test_pred_csv = embeddings_out / "visual_test_predictions.csv"
    val_results_df.to_csv(val_pred_csv, index=False)
    test_results_df.to_csv(test_pred_csv, index=False)

    reports_dir = Path("reports/experiments")
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "visual_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_records, f, indent=2)

    print(f" -> Val predictions saved:  {val_pred_csv}")
    print(f" -> Test predictions saved: {test_pred_csv}")
    print("[SUCCESS] Visual embedding extraction and evaluation complete.\n")


def cmd_motion(args):
    """Extract resolution-invariant kinematic motion features, tune on Val, and evaluate untouched Test."""
    print(f"\n[1/5] Loading configurations and reading trajectory annotations...")
    config = load_config(args.config)
    adapters = get_adapters(config, args.dataset)
    manifest_dir = Path(config["resolved_output"]["manifests_dir"])
    split_file = manifest_dir / "split_manifest.json"

    if not split_file.exists():
        print(f"[ERROR] Split manifest not found at {split_file}. Run `preprocess` first.")
        return

    with open(split_file, "r", encoding="utf-8") as f:
        splits_data = json.load(f)
    video_to_split = splits_data["video_assignments"]

    records = []
    for ds_key, adapter in adapters.items():
        recs = adapter.read_annotations(limit_videos=args.limit)
        records.extend(recs)
    print(f" -> Loaded {len(records):,} annotations across {len(video_to_split)} partitioned videos.")

    processed_dir = Path(args.output) if args.output else Path(config["resolved_output"]["processed_dir"])
    motion_dir = processed_dir / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    features_csv = motion_dir / "motion_features.csv"

    print(f"[2/5] Extracting scale-invariant causal kinematic features (window={args.window}, train_stride={args.stride}, eval_stride=1)...")
    df_motion = extract_dataset_motion_features(
        records=records,
        video_to_split=video_to_split,
        window_size=args.window,
        stride=1,
    )

    if len(df_motion) == 0:
        print("[ERROR] No continuous trajectory features extracted.")
        return

    df_motion.to_csv(features_csv, index=False)
    print(f" -> Extracted {len(df_motion):,} causal window observations ({dict(df_motion['canonical_class'].value_counts())})")

    train_df = df_motion[df_motion["split"] == "train"].iloc[::max(1, args.stride)].reset_index(drop=True)
    val_df = df_motion[df_motion["split"] == "val"].reset_index(drop=True)
    test_df = df_motion[df_motion["split"] == "test"].reset_index(drop=True)

    print(f"[3/5] Tuning & Training Kinematic Random Forest (train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,})...")
    rf_clf = KinematicRandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed
    )
    best_depth = rf_clf.tune_and_fit(train_df, val_df)

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "kinematic_rf.joblib"
    rf_clf.save(model_path)
    print(f" -> Selected max_depth={best_depth} on Val; saved model to {model_path}")

    print(f"[4/5] Evaluating on untouched Test split + running ablation & cross-dataset diagnostics...")
    results = rf_clf.evaluate(test_df)

    # Breakdown by dataset & modality
    by_stratum = {}
    for (ds, mod), sub_df in test_df.groupby(["dataset", "modality"]):
        by_stratum[f"{ds}_{mod}"] = rf_clf.evaluate(sub_df)

    # Ablation: Pure Centroid Kinematics (no bounding box shape/area rates)
    centroid_feats = [f for f in FEATURE_NAMES if f not in ("aspect_ratio_var_coef", "mean_area_change_rate", "std_area_change_rate")]
    rf_centroid = KinematicRandomForestClassifier(n_estimators=args.n_estimators, max_depth=best_depth, random_state=args.seed, feature_names=centroid_feats)
    rf_centroid.fit(train_df)
    centroid_res = rf_centroid.evaluate(test_df)

    # Cross-dataset transfer & Svanstrom-only ablation
    sv_tr = train_df[train_df["dataset"] == "svanstrom"]
    sv_va = val_df[val_df["dataset"] == "svanstrom"]
    lat_te = test_df[test_df["dataset"] == "lat_birddrone"]
    rf_sv = KinematicRandomForestClassifier(n_estimators=args.n_estimators, max_depth=best_depth, random_state=args.seed)
    sv_best_depth = rf_sv.tune_and_fit(sv_tr, sv_va)
    sv_to_lat = rf_sv.evaluate(lat_te)

    lat_tr = train_df[train_df["dataset"] == "lat_birddrone"]
    sv_te = test_df[test_df["dataset"] == "svanstrom"]
    sv_only_rf_res = rf_sv.evaluate(sv_te)
    rf_lat = KinematicRandomForestClassifier(n_estimators=args.n_estimators, max_depth=best_depth, random_state=args.seed)
    rf_lat.fit(lat_tr)
    lat_to_sv = rf_lat.evaluate(sv_te)

    print(f"\n === Kinematic Motion Random Forest Results [Untouched Test] ===")
    print(f"  Accuracy:  {results['accuracy'] * 100:.2f}% | Macro-F1: {results['macro_f1']:.4f} | ROC-AUC: {results['roc_auc']:.4f}")
    print(f"  Confusion Matrix (0=bird, 1=drone): {results['confusion_matrix']}")
    print(f"  Centroid-Only Kinematics Ablation: Acc={centroid_res['accuracy']*100:.2f}%, F1={centroid_res['macro_f1']:.4f}")
    print(f"  Svanstrom-Only Retrained RF (depth={sv_best_depth}, No LAT Data): Acc={sv_only_rf_res['accuracy']*100:.2f}%, F1={sv_only_rf_res['macro_f1']:.4f}")
    print(f"  Cross-Dataset (Train Svanstrom -> Test LAT): Acc={sv_to_lat['accuracy']*100:.2f}%, F1={sv_to_lat['macro_f1']:.4f}")
    print(f"  Cross-Dataset (Train LAT -> Test Svanstrom): Acc={lat_to_sv['accuracy']*100:.2f}%, F1={lat_to_sv['macro_f1']:.4f}")
    print("  Breakdown by dataset/modality:")
    for k, m in by_stratum.items():
        print(f"    -> {k}: N={m['sample_count_test']}, Acc={m['accuracy']*100:.2f}%, F1={m['macro_f1']:.4f}")

    print("\n Top 10 Predictive Resolution-Invariant Kinematic Features:")
    for i, imp in enumerate(results["feature_importances"][:10], 1):
        print(f"  {i:2d}. {imp['feature']:<30} (importance: {imp['importance']:.4f})")

    print(f"\n[5/5] Saving Val & Test motion predictions and summary JSON...")
    for split_name, sub_df in [("val", val_df), ("test", test_df)]:
        out_df = sub_df.copy()
        out_df["motion_pred"] = rf_clf.predict(sub_df)
        out_df["motion_p_drone"] = rf_clf.predict_proba(sub_df)[:, 1]
        out_df["sv_only_motion_p_drone"] = np.nan
        sv_mask = (out_df["dataset"] == "svanstrom").values
        if sv_mask.any():
            out_df.loc[sv_mask, "sv_only_motion_p_drone"] = rf_sv.predict_proba(out_df[sv_mask])[:, 1]
        out_df.to_csv(motion_dir / f"motion_{split_name}_predictions.csv", index=False)

    reports_dir = Path("reports/experiments")
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "motion_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "test_overall": results,
            "by_stratum": {k: {mk: mv for mk, mv in v.items() if mk != "classification_report"} for k, v in by_stratum.items()},
            "centroid_only_ablation": {k: v for k, v in centroid_res.items() if k != "classification_report"},
            "svanstrom_only_rf": {k: v for k, v in sv_only_rf_res.items() if k != "classification_report"},
            "cross_dataset_sv_to_lat": {k: v for k, v in sv_to_lat.items() if k != "classification_report"},
            "cross_dataset_lat_to_sv": {k: v for k, v in lat_to_sv.items() if k != "classification_report"},
        }, f, indent=2)

    print("[SUCCESS] Kinematic motion pipeline complete.\n")


def cmd_fusion(args):
    """Evaluate Val-tuned Late Decision Fusion + Physical Image Degradation + Distance Stratification."""
    print(f"\n[1/4] Loading Val and Test predictions (strictly separated)...")
    config = load_config(args.config)
    processed_dir = Path(config["resolved_output"]["processed_dir"])
    vis_val_csv = processed_dir / "embeddings" / "visual_val_predictions.csv"
    vis_test_csv = processed_dir / "embeddings" / "visual_test_predictions.csv"
    mot_val_csv = processed_dir / "motion" / "motion_val_predictions.csv"
    mot_test_csv = processed_dir / "motion" / "motion_test_predictions.csv"

    for p in (vis_val_csv, vis_test_csv, mot_val_csv, mot_test_csv):
        if not p.exists():
            print(f"[ERROR] Missing required prediction file: {p}. Run `embed` and `motion` first.")
            return

    vis_val = pd.read_csv(vis_val_csv)
    vis_test = pd.read_csv(vis_test_csv)
    mot_val = pd.read_csv(mot_val_csv)
    mot_test = pd.read_csv(mot_test_csv)

    # Exact causal key join (source_video_id, track_id, frame_index) - zero future lookahead!
    pair_keys = ["source_video_id", "track_id", "frame_index"]
    val_paired = pd.merge(vis_val, mot_val, on=pair_keys, how="inner", suffixes=("", "_mot"))
    test_paired = pd.merge(vis_test, mot_test, on=pair_keys, how="inner", suffixes=("", "_mot"))

    print(f" -> Exact causal paired observations: Val={len(val_paired):,}/{len(vis_val):,}, Test={len(test_paired):,}/{len(vis_test):,}")

    if len(val_paired) == 0 or len(test_paired) == 0:
        print("[ERROR] Zero exact causal visual-motion matches found.")
        return

    y_val = np.array(val_paired["canonical_class_id"].values, dtype=int)
    y_test = np.array(test_paired["canonical_class_id"].values, dtype=int)
    p_mot_val = np.array(val_paired["motion_p_drone"].values, dtype=float)
    p_mot_test = np.array(test_paired["motion_p_drone"].values, dtype=float)

    print(f"\n[2/4] Tuning Late Fusion weights on Val -> Evaluating ONCE on untouched Test...")
    fusion_results_all = {}
    for vis_name, col in [
        ("DINOv2_MLP", "dino_mlp_p_drone"),
        ("DINOv2_SVM", "dino_svm_p_drone"),
        ("HOG_SVM", "hog_p_drone"),
    ]:
        if col not in test_paired.columns:
            continue
        res = evaluate_late_fusion(
            p_vis=np.array(test_paired[col].values, dtype=float),
            p_motion=p_mot_test,
            y_true=y_test,
            p_vis_val=np.array(val_paired[col].values, dtype=float),
            p_motion_val=p_mot_val,
            y_val=y_val,
        )
        fusion_results_all[vis_name] = res
        print(f"\n === Multimodal Fusion ({vis_name} + Kinematic RF) ===")
        print(f"  Pure Visual Test Acc:  {res['pure_visual_metrics']['accuracy']*100:.2f}% | F1: {res['pure_visual_metrics']['macro_f1']:.4f}")
        print(f"  Pure Motion Test Acc:  {res['pure_motion_metrics']['accuracy']*100:.2f}% | F1: {res['pure_motion_metrics']['macro_f1']:.4f}")
        print(f"  Equal Sum (w=0.5) Acc: {res['equal_weight_metrics']['accuracy']*100:.2f}% | F1: {res['equal_weight_metrics']['macro_f1']:.4f}")
        print(f"  Val-Tuned w* = {res['best_visual_weight']} -> Untouched Test Acc: {res['best_accuracy']*100:.2f}% | Macro-F1: {res['best_macro_f1']:.4f} | ROC-AUC: {res['best_roc_auc']:.4f}")
        print(f"  Confusion Matrix (0=bird, 1=drone): {res['best_confusion_matrix']}")

    # Primary fusion choice
    primary_key = "DINOv2_MLP" if "DINOv2_MLP" in fusion_results_all else "DINOv2_SVM"
    primary_res = fusion_results_all[primary_key]
    best_w = primary_res["best_visual_weight"]

    print(f"\n[3/4] Controlled Experiment 1: Real Physical Image Degradation on Held-Out Test Crops...")
    models_dir = Path("models")
    hog_clf = joblib.load(str(models_dir / "hog_svm.joblib"))
    dino_mlp_clf = joblib.load(str(models_dir / "dinov2_mlp.joblib"))
    processor, dino_model, device = load_dinov2_backbone(args.model_name)

    test_paths = test_paired["crop_path"].tolist()
    degradation_levels = [
        {"label": "Clean (128px, blur=0)", "downscale": None, "blur": 0.0, "noise": 0.0},
        {"label": "Mild (32px, blur=1.0)", "downscale": 32, "blur": 1.0, "noise": 0.0},
        {"label": "Moderate (16px, blur=2.0)", "downscale": 16, "blur": 2.0, "noise": 0.0},
        {"label": "Severe (8px, blur=2.5, noise=12)", "downscale": 8, "blur": 2.5, "noise": 12.0},
    ]

    degradation_table = []
    for idx_lvl, lvl in enumerate(degradation_levels):
        print(f" -> Running real optical degradation [{idx_lvl+1}/{len(degradation_levels)}]: {lvl['label']}...", flush=True)
        if lvl["downscale"] is None and lvl["blur"] == 0.0 and lvl["noise"] == 0.0:
            p_dino_deg = np.array(test_paired["dino_mlp_p_drone"].values, dtype=float)
            p_hog_deg = np.array(test_paired["hog_p_drone"].values, dtype=float)
        else:
            X_dino_deg = extract_dinov2_embeddings_batch(
                test_paths, processor, dino_model, device,
                batch_size=args.batch_size,
                downscale_size=lvl["downscale"],
                blur_sigma=lvl["blur"],
                noise_std=lvl["noise"],
                seed=42 + idx_lvl,
                verbose=False,
            )
            p_dino_deg = dino_mlp_clf.predict_proba(X_dino_deg)[:, 1]

            rng_h = np.random.default_rng(42 + idx_lvl)
            X_hog_deg = np.array([
                extract_hog_embedding_single(
                    p, downscale_size=lvl["downscale"], blur_sigma=lvl["blur"], noise_std=lvl["noise"], rng=rng_h
                )
                for p in test_paths
            ])
            p_hog_deg = hog_clf.predict_proba(X_hog_deg)[:, 1]

        m_hog = _eval_at_weight(p_hog_deg, p_mot_test, y_test, 1.0)
        m_dino = _eval_at_weight(p_dino_deg, p_mot_test, y_test, 1.0)
        m_fuse = _eval_at_weight(p_dino_deg, p_mot_test, y_test, best_w)
        m_eq = _eval_at_weight(p_dino_deg, p_mot_test, y_test, 0.5)

        degradation_table.append({
            "condition": lvl["label"],
            "downscale_px": lvl["downscale"] or 128,
            "blur_sigma": lvl["blur"],
            "noise_std": lvl["noise"],
            "hog_acc": round(m_hog["accuracy"] * 100, 2),
            "hog_f1": round(m_hog["macro_f1"], 4),
            "dinov2_mlp_acc": round(m_dino["accuracy"] * 100, 2),
            "dinov2_mlp_f1": round(m_dino["macro_f1"], 4),
            "motion_only_acc": round(primary_res["pure_motion_metrics"]["accuracy"] * 100, 2),
            "fused_tuned_acc": round(m_fuse["accuracy"] * 100, 2),
            "fused_tuned_f1": round(m_fuse["macro_f1"], 4),
            "fused_equal_acc": round(m_eq["accuracy"] * 100, 2),
            "fusion_gain_over_vis_acc": round((m_fuse["accuracy"] - m_dino["accuracy"]) * 100, 2),
            "fusion_gain_over_vis_f1": round(m_fuse["macro_f1"] - m_dino["macro_f1"], 4),
        })

    print("\n Real Optical Degradation Stress-Test (Untouched Test Split):")
    print(" Condition                          | HOG Acc | DINO Acc | Motion Acc | Fused Acc | Gain vs Vis")
    print(" -----------------------------------|---------|----------|------------|-----------|------------")
    for r in degradation_table:
        print(f" {r['condition']:<34} | {r['hog_acc']:6.2f}% | {r['dinov2_mlp_acc']:7.2f}% | {r['motion_only_acc']:9.2f}% | {r['fused_tuned_acc']:8.2f}% | {r['fusion_gain_over_vis_acc']:+6.2f}%")

    print(f"\n[4/4] Controlled Experiment 2: Natural Standoff Distance Bins (Svanstrom Test Set)...")
    sv = SvanstromDatasetAdapter(config["datasets"]["svanstrom"]["resolved_root"], config["datasets"]["svanstrom"])
    df_sv = sv.read_metadata()
    df_sv["source_video_id"] = df_sv["SENSOR"] + "_" + df_sv["CLASS"] + "_" + df_sv["NUMBER"].astype(str).str.zfill(3)
    sv_test_merged = test_paired[test_paired["dataset"] == "svanstrom"].merge(
        df_sv[["source_video_id", "DISTANCE BIN"]], on="source_video_id", how="left"
    )
    distance_bin_results = []
    for dbin in ["CLOSE", "MEDIUM", "DISTANT"]:
        sub = sv_test_merged[sv_test_merged["DISTANCE BIN"] == dbin]
        if len(sub) == 0:
            continue
        sy = np.array(sub["canonical_class_id"].values, dtype=int)
        pv = np.array(sub["dino_mlp_p_drone"].values, dtype=float)
        pm = np.array(sub["motion_p_drone"].values, dtype=float)
        ph = np.array(sub["hog_p_drone"].values, dtype=float)
        mh = _eval_at_weight(ph, pm, sy, 1.0)
        mv = _eval_at_weight(pv, pm, sy, 1.0)
        mm = _eval_at_weight(pv, pm, sy, 0.0)
        mf = _eval_at_weight(pv, pm, sy, best_w)
        distance_bin_results.append({
            "distance_bin": dbin,
            "n": int(len(sub)),
            "n_bird": int((sy == 0).sum()),
            "n_drone": int((sy == 1).sum()),
            "hog_acc": round(mh["accuracy"] * 100, 2),
            "hog_f1": round(mh["macro_f1"], 4),
            "vis_acc": round(mv["accuracy"] * 100, 2),
            "mot_acc": round(mm["accuracy"] * 100, 2),
            "fused_acc": round(mf["accuracy"] * 100, 2),
            "vis_f1": round(mv["macro_f1"], 4),
            "mot_f1": round(mm["macro_f1"], 4),
            "fused_f1": round(mf["macro_f1"], 4),
        })
        print(f"  {dbin:8s} (N={len(sub):3d}): HOG={mh['accuracy']*100:.2f}% | DINO-MLP={mv['accuracy']*100:.2f}% | Motion={mm['accuracy']*100:.2f}% | Fused={mf['accuracy']*100:.2f}%")

    # Subgroup evaluation of primary combined model + Pure Svanstrom-Only trained ablation (no LAT bias)
    dataset_subgroups = {}
    for ds_name in ["svanstrom", "lat_birddrone"]:
        sub = test_paired[test_paired["dataset"] == ds_name]
        if len(sub) == 0:
            continue
        sy = np.array(sub["canonical_class_id"].values, dtype=int)
        pv = np.array(sub["dino_mlp_p_drone"].values, dtype=float)
        pm = np.array(sub["motion_p_drone"].values, dtype=float)
        ph = np.array(sub["hog_p_drone"].values, dtype=float)
        mh = _eval_at_weight(ph, pm, sy, 1.0)
        mv = _eval_at_weight(pv, pm, sy, 1.0)
        mm = _eval_at_weight(pv, pm, sy, 0.0)
        mf = _eval_at_weight(pv, pm, sy, best_w)
        dataset_subgroups[ds_name] = {
            "n": int(len(sub)),
            "n_bird": int((sy == 0).sum()),
            "n_drone": int((sy == 1).sum()),
            "hog_acc": round(mh["accuracy"] * 100, 2),
            "hog_f1": round(mh["macro_f1"], 4),
            "vis_acc": round(mv["accuracy"] * 100, 2),
            "vis_f1": round(mv["macro_f1"], 4),
            "mot_acc": round(mm["accuracy"] * 100, 2),
            "mot_f1": round(mm["macro_f1"], 4),
            "fused_acc": round(mf["accuracy"] * 100, 2),
            "fused_f1": round(mf["macro_f1"], 4),
        }

    sv_only_retrained_fusion = None
    if "sv_only_dino_mlp_p_drone" in test_paired.columns and "sv_only_motion_p_drone" in test_paired.columns:
        sv_v = val_paired[val_paired["dataset"] == "svanstrom"].dropna(subset=["sv_only_dino_mlp_p_drone", "sv_only_motion_p_drone"])
        sv_t = test_paired[test_paired["dataset"] == "svanstrom"].dropna(subset=["sv_only_dino_mlp_p_drone", "sv_only_motion_p_drone"])
        if len(sv_v) > 0 and len(sv_t) > 0:
            sv_only_retrained_fusion = evaluate_late_fusion(
                p_vis=np.array(sv_t["sv_only_dino_mlp_p_drone"].values, dtype=float),
                p_motion=np.array(sv_t["sv_only_motion_p_drone"].values, dtype=float),
                y_true=np.array(sv_t["canonical_class_id"].values, dtype=int),
                p_vis_val=np.array(sv_v["sv_only_dino_mlp_p_drone"].values, dtype=float),
                p_motion_val=np.array(sv_v["sv_only_motion_p_drone"].values, dtype=float),
                y_val=np.array(sv_v["canonical_class_id"].values, dtype=int),
            )
            print(f"\n === Svanstrom-Only Retrained Fusion Ablation (Zero LAT Data) [Test N={len(sv_t)}] ===")
            print(f"  Vis Acc={sv_only_retrained_fusion['pure_visual_metrics']['accuracy']*100:.2f}% | Mot Acc={sv_only_retrained_fusion['pure_motion_metrics']['accuracy']*100:.2f}% | Fused (w*={sv_only_retrained_fusion['best_visual_weight']}) Acc={sv_only_retrained_fusion['best_accuracy']*100:.2f}% (F1={sv_only_retrained_fusion['best_macro_f1']:.4f})")

    reports_dir = Path("reports/experiments")
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "fusion_and_ablation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "primary_visual_backbone": primary_key,
            "fusion_models": fusion_results_all,
            "physical_degradation_experiment": degradation_table,
            "svanstrom_distance_bins": distance_bin_results,
            "dataset_subgroups": dataset_subgroups,
            "svanstrom_only_retrained_fusion": sv_only_retrained_fusion,
        }, f, indent=2)
    print(f"\n[SAVED] Comprehensive report written to: {summary_path}\n")


def cmd_errors(args):
    """Run dynamic failure mode inspection and generate visual error analysis cards on Test split."""
    print(f"\n[1/2] Analyzing multimodal errors and edge cases on untouched Test split...")
    config = load_config(args.config)
    processed_dir = Path(config["resolved_output"]["processed_dir"])
    vis_csv = processed_dir / "embeddings" / "visual_test_predictions.csv"
    mot_csv = processed_dir / "motion" / "motion_test_predictions.csv"
    out_dir = Path(args.output) if args.output else Path("reports/experiments")

    # Auto-resolve val-tuned w* from fusion summary if present
    weight = args.weight
    fus_json = Path("reports/experiments/fusion_and_ablation_summary.json")
    if weight is None and fus_json.exists():
        with open(fus_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        pkey = data.get("primary_visual_backbone", "DINOv2_MLP")
        weight = data["fusion_models"][pkey]["best_visual_weight"]
    if weight is None:
        weight = 0.7

    res = inspect_failure_cases(
        visual_csv=vis_csv,
        motion_csv=mot_csv,
        output_dir=out_dir,
        visual_weight=weight,
    )

    print(f"[2/2] Generated error report and visual cards (w*={weight}):")
    print(f" -> Paired test observations: {res['total_paired']}")
    print(f" -> Misclassified test samples: {res['total_errors']}")
    print(f" -> Vis rescued by Mot: {res['vis_rescued_by_mot']}, Mot rescued by Vis: {res['mot_rescued_by_vis']}")
    print(f" -> Report written to: {res['report_file']}\n")


def cmd_figures(args):
    """Generate the 6 high-DPI evaluation, ablation, and error-analysis figures."""
    from bird_drone.analysis.figures import build_all_figures

    print("\n[1/1] Generating 6 high-DPI evaluation figures...")
    figs = build_all_figures()
    for k, p in figs.items():
        print(f" -> {k}: {p}")
    print("[SUCCESS] Figures generated.\n")


def main():
    parser = argparse.ArgumentParser(
        prog="python -m bird_drone",
        description="Visual and Kinematic Bird-Drone Recognition Pipeline CLI"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom datasets.yaml")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # audit command
    p_audit = subparsers.add_parser("audit", help="Discover datasets, inventory media, and generate audit report")
    p_audit.add_argument("--dataset", choices=["all", "svanstrom", "lat", "lat_birddrone"], default="all", help="Target dataset")
    p_audit.add_argument("--deep", action="store_true", help="Perform deep OpenCV video header reading")
    p_audit.add_argument("--limit", type=int, default=None, help="Limit number of videos to inspect")
    p_audit.add_argument("--output", type=str, default=None, help="Output directory for reports")
    p_audit.set_defaults(func=cmd_audit)

    # validate command
    p_val = subparsers.add_parser("validate", help="Run 18 Stage 6 validation checks on annotations")
    p_val.add_argument("--dataset", choices=["all", "svanstrom", "lat", "lat_birddrone"], default="all", help="Target dataset")
    p_val.add_argument("--limit", type=int, default=None, help="Limit videos to validate")
    p_val.add_argument("--output", type=str, default=None, help="Output directory for validation log")
    p_val.set_defaults(func=cmd_validate)

    # samples command
    p_samp = subparsers.add_parser("samples", help="Generate diagnostic contact sheets with bounding box overlays")
    p_samp.add_argument("--dataset", choices=["all", "svanstrom", "lat", "lat_birddrone"], default="all", help="Target dataset")
    p_samp.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling")
    p_samp.add_argument("--limit", type=int, default=None, help="Limit videos to sample from")
    p_samp.add_argument("--max-samples", type=int, default=8, help="Max samples per category in contact sheet")
    p_samp.add_argument("--output", type=str, default=None, help="Output directory for contact sheets")
    p_samp.set_defaults(func=cmd_samples)

    # check-pairing command
    p_pair = subparsers.add_parser("check-pairing", help="Evaluate image-to-trajectory pairing feasibility")
    p_pair.add_argument("--dataset", choices=["all", "lat", "lat_birddrone", "svanstrom"], default="all", help="Target dataset")
    p_pair.add_argument("--limit", type=int, default=None, help="Limit videos to inspect")
    p_pair.set_defaults(func=cmd_pairing)

    # preprocess command
    p_prep = subparsers.add_parser("preprocess", help="Partition videos into session-grouped leakage-safe splits and extract frames/crops")
    p_prep.add_argument("--dataset", choices=["all", "svanstrom", "lat", "lat_birddrone"], default="all", help="Target dataset")
    p_prep.add_argument("--stride", type=int, default=5, help="Frame sampling stride")
    p_prep.add_argument("--window", type=int, default=10, help="Causal past window size required for eligible paired crops")
    p_prep.add_argument("--seed", type=int, default=42, help="Random seed for split partitioning")
    p_prep.add_argument("--dry-run", action="store_true", help="Generate partition manifests without writing extracted image files")
    p_prep.add_argument("--crops-only", action="store_true", help="Extract only cropped objects (skip YOLO dataset)")
    p_prep.add_argument("--yolo-only", action="store_true", help="Extract only full frames for YOLO (skip crops)")
    p_prep.add_argument("--limit", type=int, default=None, help="Limit number of source videos to process")
    p_prep.add_argument("--max-frames-per-video", type=int, default=None, help="Max full YOLO frames per video")
    p_prep.add_argument("--max-crops-per-video", type=int, default=10, help="Max uniformly sampled causal crops per video")
    p_prep.add_argument("--keep-existing", action="store_true", help="Keep existing crops directory instead of wiping stale crops")
    p_prep.add_argument("--output", type=str, default=None, help="Output directory for processed data")
    p_prep.set_defaults(func=cmd_preprocess)

    # embed command
    p_emb = subparsers.add_parser("embed", help="Extract DINOv2 and HOG embeddings and evaluate calibrated classifiers")
    p_emb.add_argument("--method", choices=["dinov2", "hog", "all"], default="all", help="Embedding extraction method")
    p_emb.add_argument("--model-name", type=str, default="facebook/dinov2-small", help="Hugging Face DINOv2 model identifier")
    p_emb.add_argument("--batch-size", type=int, default=64, help="Batch size for ViT inference")
    p_emb.add_argument("--recompute", action="store_true", help="Force recomputation of embeddings instead of loading cache")
    p_emb.set_defaults(func=cmd_embed)

    # motion command
    p_mot = subparsers.add_parser("motion", help="Extract scale-invariant trajectory features and train Random Forest")
    p_mot.add_argument("--dataset", choices=["all", "svanstrom", "lat", "lat_birddrone"], default="all", help="Target dataset")
    p_mot.add_argument("--window", type=int, default=10, help="Sliding window size in frames")
    p_mot.add_argument("--stride", type=int, default=2, help="Window sampling stride")
    p_mot.add_argument("--n-estimators", type=int, default=150, help="Number of trees in Random Forest")
    p_mot.add_argument("--max-depth", type=int, default=12, help="Default max tree depth")
    p_mot.add_argument("--seed", type=int, default=42, help="Random seed")
    p_mot.add_argument("--limit", type=int, default=None, help="Limit number of videos to read")
    p_mot.add_argument("--output", type=str, default=None, help="Output directory for motion features")
    p_mot.set_defaults(func=cmd_motion)

    # fusion command
    p_fus = subparsers.add_parser("fusion", help="Evaluate Val-tuned Late Decision Fusion and controlled degradation")
    p_fus.add_argument("--model-name", type=str, default="facebook/dinov2-small", help="DINOv2 backbone for real degradation runs")
    p_fus.add_argument("--batch-size", type=int, default=64, help="Batch size for degraded ViT inference")
    p_fus.set_defaults(func=cmd_fusion)

    # errors command
    p_err = subparsers.add_parser("errors", help="Run dynamic failure mode inspection on untouched Test split")
    p_err.add_argument("--weight", type=float, default=None, help="Override visual weight w in late fusion")
    p_err.add_argument("--output", type=str, default=None, help="Output directory for error analysis")
    p_err.set_defaults(func=cmd_errors)

    # figures command
    p_fig = subparsers.add_parser("figures", help="Generate evaluation, degradation, and error-analysis figures")
    p_fig.set_defaults(func=cmd_figures)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

