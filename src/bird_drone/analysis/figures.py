"""Publication-grade figure generation for benchmark, ablation, and error analysis."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def generate_architecture_figure(output_path: Path) -> None:
    """Figure 1: System pipeline & causal late decision fusion architecture."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F0F4F8", ec="#2B4C7E", tc="#102A43", fs=8.5, bold=False):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal"
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#334E68", lw=1.4)
        )

    # Column 1: Input & Splitting
    box(1.5, 16, 17, 12, "Multi-Spectral Video\nSvanstrom (RGB, IR)\nLAT-BirdDrone (IR)\n476 Binary Videos", fc="#E6EEF8", bold=True)
    box(21.5, 16, 16, 12, "Stem/Session-Grouped Split\n70% Train (333 vids)\n15% Val (72 vids)\n15% Test (71 vids)\n[Zero Stem/Session Leak]", fc="#FFF4E5", ec="#B45309", tc="#78350F", fs=8.0)
    arrow(19.1, 22, 20.9, 22)

    # Branch to Visual and Motion
    # Top branch: Visual
    box(41.0, 29, 18.0, 11, "Causal Crop Extraction\n128x128 (15% Padding)\nSampled at t >= W\n4,550 Uniform Causal Crops", fc="#ECFDF5", ec="#047857", tc="#064E3B", fs=8.0)
    box(62.5, 34, 16, 7.5, "Frozen DINOv2 ViT-S/14\n(384-D L2 Embedding)\n+ Tuned MLP / SVM", fc="#E0F2FE", ec="#0369A1", tc="#0C4A6E")
    box(62.5, 24.5, 16, 7.5, "Dalal-Triggs HOG\n(9-Bin, 8x8 Cell)\n+ Calibrated SVM", fc="#F1F5F9", ec="#475569", tc="#1E293B")

    arrow(38.1, 25, 40.4, 34.5)
    arrow(59.6, 36.5, 61.9, 37.8)
    arrow(59.6, 32.0, 61.9, 28.2)

    # Bottom branch: Motion
    box(41.0, 5, 18.0, 12, "Contiguous Trajectory\nWindow (W = 10 frames)\nFOV-Diag Normalization\nNo Static Size Leak", fc="#FDF2F8", ec="#9D174D", tc="#831843")
    box(62.5, 5, 16, 12, "21 Kinematic Features\nAccel, Jerk, Speed CV\nGated Turn Rate, Hover\n150-Tree Random Forest", fc="#FCE7F3", ec="#9D174D", tc="#831843")
    arrow(38.1, 19, 40.4, 11)
    arrow(59.6, 11, 61.9, 11)

    # Late Fusion Box
    box(81.5, 15, 17.2, 14, "Val-Tuned Late Fusion\nExact Causal Match\nP_fused = w*P_vis +\n(1 - w)*P_mot\n(w* locked on Val)\n\nBird vs Drone", fc="#EDE9FE", ec="#5B21B6", tc="#3B0764", fs=8.1, bold=True)
    arrow(79.1, 36.5, 80.9, 25.0)
    arrow(79.1, 11.0, 80.9, 19.0)

    ax.set_title("Figure 1: Leakage-Free Visual-Motion Multimodal Pipeline Architecture", pad=8)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_dataset_overview_figure(crops_csv: Path, split_csv: Path, output_path: Path) -> None:
    """Figure 2: Multi-spectral sample grid & dataset split class balance."""
    df_c = pd.read_csv(crops_csv)
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    # Top row: 4 representative real target crops across datasets/modalities
    sample_specs = [
        ("svanstrom", "RGB", "bird", "Svanstrom RGB: Bird"),
        ("svanstrom", "RGB", "drone", "Svanstrom RGB: Drone"),
        ("svanstrom", "IR", "drone", "Svanstrom IR: Drone"),
        ("lat_birddrone", "IR", "bird", "LAT-BirdDrone IR: Bird"),
    ]
    for idx, (ds, mod, cls, title) in enumerate(sample_specs):
        ax = fig.add_subplot(gs[0, idx])
        sub = df_c[(df_c["dataset"] == ds) & (df_c["modality"] == mod) & (df_c["class_name"] == cls)]
        if len(sub) > 0:
            row = sub.iloc[min(2, len(sub) - 1)]
            img = cv2.imread(row["crop_path"])
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img_rgb)
                ax.set_xlabel(f"Raw box: {row['original_box_w']:.0f}x{row['original_box_h']:.0f}px", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom left: Video partition counts by dataset/modality/class
    ax_v = fig.add_subplot(gs[1, :2])
    df_s = pd.read_csv(split_csv)
    df_s["group_lbl"] = df_s["dataset"].replace({"svanstrom": "Svan.", "lat_birddrone": "LAT"}) + " " + df_s["modality"] + " " + df_s["dominant_class"]
    piv_v = df_s.groupby(["group_lbl", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    piv_v.plot(kind="bar", stacked=True, ax=ax_v, color=["#2B6CB0", "#ED8936", "#38A169"])
    ax_v.set_title("A. Partitioned Source Videos (476 Total)")
    ax_v.set_ylabel("Number of Videos")
    ax_v.set_xlabel("")
    ax_v.tick_params(axis="x", rotation=22)
    ax_v.legend(title="Partition", frameon=False)

    # Bottom right: Extracted causal crop counts
    ax_c = fig.add_subplot(gs[1, 2:])
    df_c["group_lbl"] = df_c["dataset"].replace({"svanstrom": "Svan.", "lat_birddrone": "LAT"}) + " " + df_c["modality"] + " " + df_c["class_name"]
    piv_c = df_c.groupby(["group_lbl", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    piv_c.plot(kind="bar", stacked=True, ax=ax_c, color=["#2B6CB0", "#ED8936", "#38A169"])
    ax_c.set_title(f"B. Extracted Uniform Causal Crops ({len(df_c):,} Total)")
    ax_c.set_ylabel("Number of Crops")
    ax_c.set_xlabel("")
    ax_c.tick_params(axis="x", rotation=22)
    ax_c.legend(title="Partition", frameon=False)

    fig.suptitle("Figure 2: Multi-Spectral Imagery Samples and Leakage-Free Group Partitions", fontsize=11, fontweight="bold", y=1.01)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_kinematics_figure(motion_csv: Path, motion_summary_json: Path, output_path: Path) -> None:
    """Figure 3: Top kinematic feature importances and empirical physical class distributions."""
    with open(motion_summary_json, "r", encoding="utf-8") as f:
        msum = json.load(f)
    df_m = pd.read_csv(motion_csv)
    test_m = df_m[df_m["split"] == "test"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Feature importances
    imps = msum["test_overall"]["feature_importances"][:12][::-1]
    names = [x["feature"] for x in imps]
    vals = [x["importance"] for x in imps]
    colors = ["#9D174D" if "accel" in n or "jerk" in n or "speed" in n or "turn" in n or "hover" in n else "#0369A1" for n in names]
    axes[0].barh(names, vals, color=colors, edgecolor="#1E293B", linewidth=0.5)
    axes[0].set_title("A. Top 12 Resolution-Invariant Feature Importances")
    axes[0].set_xlabel("Random Forest Gini Importance")

    # Panel B: Log-boxplots of key physical discriminators on untouched Test set
    plot_feats = ["norm_mean_accel", "norm_mean_jerk", "mean_turn_rate", "aspect_ratio_var_coef"]
    labels = ["Norm. Accel\n(diag/s^2)", "Norm. Jerk\n(diag/s^3)", "Gated Turn\nRate (rad/s)", "Aspect Ratio\nCV (Wingbeat)"]
    bird_vals = [np.log10(np.clip(test_m[test_m["canonical_class_id"] == 0][c].values, 1e-4, None)) for c in plot_feats]
    drone_vals = [np.log10(np.clip(test_m[test_m["canonical_class_id"] == 1][c].values, 1e-4, None)) for c in plot_feats]

    pos = np.arange(len(plot_feats))
    bp1 = axes[1].boxplot(bird_vals, positions=pos - 0.17, widths=0.28, patch_artist=True, showfliers=False)
    bp2 = axes[1].boxplot(drone_vals, positions=pos + 0.17, widths=0.28, patch_artist=True, showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor("#2B6CB0")
        b.set_alpha(0.8)
    for b in bp2["boxes"]:
        b.set_facecolor("#D97706")
        b.set_alpha(0.8)
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("log10(Feature Magnitude)")
    axes[1].set_title("B. Empirical Test Distributions (Bird vs Drone)")
    axes[1].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Bird", "Drone"], loc="upper right", frameon=False)

    fig.suptitle("Figure 3: Kinematic Feature Importance and Physical Class Separation (Untouched Test)", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_benchmark_and_cm_figure(
    visual_json: Path,
    fusion_json: Path,
    output_path: Path,
) -> None:
    """Figure 4: Confusion matrices across models + Validation vs Test Fusion weight sweep."""
    with open(visual_json, "r", encoding="utf-8") as f:
        vsum = json.load(f)
    with open(fusion_json, "r", encoding="utf-8") as f:
        fsum = json.load(f)

    pkey = fsum.get("primary_visual_backbone", "DINOv2_MLP")
    fres = fsum["fusion_models"][pkey]

    fig = plt.figure(figsize=(10.5, 4.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.14, 1.55], wspace=0.35, hspace=0.68)

    cms = [
        ("HOG + SVM\n(Visual Classical)", vsum["hog_svm"]["confusion_matrix"], vsum["hog_svm"]["accuracy"]),
        (f"DINOv2 + MLP\n(Visual Deep+Sys)", vsum["dinov2_mlp"]["confusion_matrix"], vsum["dinov2_mlp"]["accuracy"]),
        ("Kinematic RF\n(Motion Only)", fres["pure_motion_metrics"]["confusion_matrix"], fres["pure_motion_metrics"]["accuracy"]),
        (f"Late Fusion (w*={fres['best_visual_weight']})\n(Visual + Motion)", fres["best_confusion_matrix"], fres["best_accuracy"]),
    ]

    for idx, (title, cm_list, acc) in enumerate(cms):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, c])
        cm = np.array(cm_list)
        ax.imshow(cm, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() * 0.55 else "#0F172A"
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontweight="bold", fontsize=9.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Bird", "Drone"], fontsize=8)
        ax.set_yticklabels(["Bird", "Drone"], fontsize=8)
        if c == 0:
            ax.set_ylabel("True", fontsize=8.5)
        if r == 1:
            ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_title(f"{title}\nAcc={acc*100:.2f}%", fontsize=8.5)

    # Right panel: Weight sweep curve on Val & Test
    ax_s = fig.add_subplot(gs[:, 3])
    val_tbl = fres["val_sweep_table"]
    te_tbl = fres["sweep_table"]
    ws = [x["visual_weight"] for x in te_tbl]
    val_f1 = [x["macro_f1"] for x in val_tbl]
    te_f1 = [x["macro_f1"] for x in te_tbl]
    te_acc = [x["accuracy"] for x in te_tbl]

    ax_s.plot(ws, val_f1, "o--", color="#D97706", label="Validation Macro-F1 (Tuning)", lw=1.8)
    ax_s.plot(ws, te_f1, "s-", color="#2B6CB0", label="Test Macro-F1 (Locked Eval)", lw=2.0)
    ax_s.plot(ws, te_acc, "^:", color="#047857", label="Test Accuracy", lw=1.6)
    ax_s.axvline(fres["best_visual_weight"], color="#DC2626", linestyle="--", lw=1.3, label=f"Selected w*={fres['best_visual_weight']}")
    ax_s.set_xlabel("Visual Weight w  (Motion Weight = 1 - w)")
    ax_s.set_ylabel("Score")
    ax_s.set_ylim(0.75, 1.00)
    ax_s.set_title("Late Fusion Weight Sweep (Val -> Test)")
    ax_s.grid(alpha=0.25)
    ax_s.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.suptitle("Figure 4: Held-Out Test Confusion Matrices and Validation-Tuned Fusion Curve", fontsize=11, fontweight="bold", y=1.02)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_controlled_experiments_figure(fusion_json: Path, output_path: Path) -> None:
    """Figure 5: Controlled physical optical degradation and Svanstrom range stratification."""
    with open(fusion_json, "r", encoding="utf-8") as f:
        fsum = json.load(f)

    deg = fsum["physical_degradation_experiment"]
    bins = fsum["svanstrom_distance_bins"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left panel: Real Physical Image Degradation
    x_labels = [
        "Clean\n(128px, blur=0)",
        "Mild\n(32px, blur=1.0)",
        "Moderate\n(16px, blur=2.0)",
        "Severe\n(8px, noise=12)",
    ]
    x = np.arange(len(deg))
    axes[0].plot(x, [d["hog_acc"] for d in deg], "d:", color="#64748B", lw=1.8, label="HOG + SVM")
    axes[0].plot(x, [d["dinov2_mlp_acc"] for d in deg], "o-", color="#D97706", lw=2.0, label="DINOv2 + MLP (Visual Only)")
    axes[0].plot(x, [d["motion_only_acc"] for d in deg], "--", color="#9D174D", lw=1.8, label="Kinematic RF (Motion Only)")
    axes[0].plot(x, [d["fused_tuned_acc"] for d in deg], "s-", color="#2B6CB0", lw=2.4, label="Fused System (Locked w*)")

    for i, d in enumerate(deg):
        axes[0].annotate(f"{d['fused_tuned_acc']:.1f}%", (x[i], d["fused_tuned_acc"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color="#1E3A8A")
        off_y = -13 if i < 3 else -14
        axes[0].annotate(f"{d['dinov2_mlp_acc']:.1f}%", (x[i], d["dinov2_mlp_acc"]), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=8, color="#B45309")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels, fontsize=8)
    axes[0].set_ylim(30, 103)
    axes[0].set_ylabel("Untouched Test Accuracy (%)")
    axes[0].set_title("A. Simulated Crop Degradation Stress-Test")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", frameon=True, fontsize=7.8)

    # Right panel: Svanstrom Real Standoff Distance Bins
    if bins:
        bx = np.arange(len(bins))
        w = 0.2
        axes[1].bar(bx - 1.5*w, [b["hog_acc"] for b in bins], w, label="HOG+SVM", color="#94A3B8")
        axes[1].bar(bx - 0.5*w, [b["vis_acc"] for b in bins], w, label="DINOv2+MLP", color="#D97706")
        axes[1].bar(bx + 0.5*w, [b["mot_acc"] for b in bins], w, label="Kinematic RF", color="#9D174D")
        axes[1].bar(bx + 1.5*w, [b["fused_acc"] for b in bins], w, label="Late Fusion", color="#2B6CB0")
        axes[1].set_xticks(bx)
        axes[1].set_xticklabels([f"{b['distance_bin']}\n(N={b['n']})" for b in bins])
        axes[1].set_ylim(50, 108)
        axes[1].set_ylabel("Test Accuracy (%)")
        axes[1].set_title("B. Natural Standoff Range Stratification (Svanstrom)")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(loc="upper center", ncol=4, frameon=True, fontsize=7.2, columnspacing=0.9, handletextpad=0.4)

    fig.suptitle("Figure 5: Controlled Degradation and Real-World Standoff Range Evaluation", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_error_montage_figure(cases_dir: Path, output_path: Path) -> None:
    """Figure 6: Combined 7-case error and fusion rescue diagnostic panel."""
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.7))
    axes_flat = axes.flatten()
    for idx in range(7):
        p = cases_dir / f"error_case_{idx+1}.png"
        ax = axes_flat[idx]
        if p.exists():
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes_flat[7].axis("off")
    axes_flat[7].text(
        0.04, 0.5,
        "Diagnostic Legend:\n"
        "- P_vis: DINOv2+MLP prob.\n"
        "- P_mot: Kinematic RF prob.\n"
        "- P_fuse: Combined score\n\n"
        "Cases 1, 2, 5, 6, 7:\n"
        "  5 Late Fusion Errors\n"
        "Cases 3-4: Fusion Rescues",
        va="center", fontsize=8.3, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )

    fig.suptitle("Figure 6: Qualitative Failure Modes (Cases 1-2, 5-7) and Rescues (Cases 3-4) on Held-Out Test Samples", fontsize=10.8, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_all_figures() -> Dict[str, str]:
    """Generate all 6 publication figures in reports/figures/."""
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    generate_architecture_figure(fig_dir / "fig1_pipeline_architecture.png")
    paths["fig1"] = str(fig_dir / "fig1_pipeline_architecture.png")

    generate_dataset_overview_figure(
        Path("data/processed/crops/crops_manifest.csv"),
        Path("data/manifests/split_manifest.csv"),
        fig_dir / "fig2_dataset_overview_and_samples.png",
    )
    paths["fig2"] = str(fig_dir / "fig2_dataset_overview_and_samples.png")

    generate_kinematics_figure(
        Path("data/processed/motion/motion_features.csv"),
        Path("reports/experiments/motion_benchmark_summary.json"),
        fig_dir / "fig3_kinematic_features_and_importance.png",
    )
    paths["fig3"] = str(fig_dir / "fig3_kinematic_features_and_importance.png")

    generate_benchmark_and_cm_figure(
        Path("reports/experiments/visual_benchmark_summary.json"),
        Path("reports/experiments/fusion_and_ablation_summary.json"),
        fig_dir / "fig4_confusion_matrices_and_weight_sweep.png",
    )
    paths["fig4"] = str(fig_dir / "fig4_confusion_matrices_and_weight_sweep.png")

    generate_controlled_experiments_figure(
        Path("reports/experiments/fusion_and_ablation_summary.json"),
        fig_dir / "fig5_controlled_experiments.png",
    )
    paths["fig5"] = str(fig_dir / "fig5_controlled_experiments.png")

    generate_error_montage_figure(
        Path("reports/experiments/cases"),
        fig_dir / "fig6_error_analysis_panel.png",
    )
    paths["fig6"] = str(fig_dir / "fig6_error_analysis_panel.png")

    return paths
