"""Turn the result CSVs into the headline tables for the write-up and slides.

Headline table: results/robustness.csv, mean ± sd over seeds, plus the strict split
(figures/results_summary.png). The later experiments (patient split, readout fix, Grad-CAM on
tumor masks, blur-the-tumor) get their own tables (figures/results_summary_patient.png).
Everything is also written to results/summary.md.

Usage:  python scripts/summary_table.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

ROWS = [  # (column in robustness.csv, label, format as percent?)
    ("test_acc", "Test accuracy", True),
    ("test_balanced", "Balanced accuracy", True),
    ("acc_tumor_512", "Accuracy, 512×512 tumors", True),
    ("acc_glioma_non512", "Accuracy, unfamiliar-source gliomas", True),
    ("acc_meningioma_non512", "Accuracy, unfamiliar-source meningiomas", True),
    ("within_probe_layer3", "Within-source probe AUROC (layer3)", False),
    ("within_metadata", "  metadata-only baseline AUROC", False),
    ("steer_B_tumor", "Steering: missed tumors rescued (layer3, α=1)", True),
    ("steer_B_shuffled", "  shuffled-label control", True),
    ("steer_A_tumor", "Steering: healthy scans flipped to tumor", True),
    ("steer_A_shuffled", "  shuffled-label control", True),
]


def fmt(v, pct):
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def ms(x, pct=True, digits=1):
    """mean ± sd of a series."""
    k = 100 if pct else 1
    return f"{k * x.mean():.{digits}f} ± {k * x.std():.{digits}f}{'%' if pct else ''}"


def later_tables():
    """(title, header, rows) for each experiment run after the robustness script."""
    res = REPO / "results"
    ps = pd.read_csv(res / "patient_split_runs.csv")
    full = pd.read_csv(res / "robustness.csv").query("split == 'standard'")
    sm = pd.read_csv(res / "patient_split_source_matched.csv")
    patient = [[label, ms(ps[ps["split"] == "patient"][c]), ms(ps[ps["split"] == "size_matched_random"][c]),
                ms(sm[c]), ms(full[c])]
               for c, label in [("test_acc", "Test accuracy"), ("acc_tumor_512", "Accuracy, 512×512 tumors"),
                                ("acc_glioma_non512", "Accuracy, unfamiliar-source gliomas"),
                                ("acc_meningioma_non512", "Accuracy, unfamiliar-source meningiomas")]]

    fx = pd.read_csv(res / "fix_readout.csv")
    names = {"global": "Global threshold (as shipped)", "threshold": "Per-source threshold (cross-validated)",
             "readout": "Logistic readout on layer4 (cross-validated)", "rebalanced": "Source-rebalanced retraining"}
    readout = [[names[m], ms(fx[fx["method"] == m]["tumor_recall_non512"]), ms(fx[fx["method"] == m]["false_alarm_non512"])]
               for m in names]

    fp = pd.read_csv(res / "fix_readout_probes.csv")
    labels = {"global": "global", "threshold": "per-source threshold", "readout": "logistic readout"}
    probes = [[f"{mod} probe, {labels[m]}", ms(g["tumor_recall_non512"]), ms(g["false_alarm_non512"])]
              for (mod, m), g in fp.groupby(["model", "method"], sort=False)]

    gc = pd.read_csv(res / "gradcam_tumor.csv").query("correct_type")
    cam = [[f"{mod}, {lay}", f"{100 * g.mass_in.mean():.1f}%", f"{100 * g.other_in.mean():.1f}%", f"{100 * g.area.mean():.1f}%"]
           for (mod, lay), g in gc.groupby(["model", "layer"], sort=False)]

    bl = pd.read_csv(res / "blur_tumor.csv").assign(drop=lambda d: d.p_true_before - d.p_true_after)
    edit_name = {"blur": "Blur", "ring_mean": "Ring-mean fill"}
    region_name = {"tumor": "the tumor", "mirror": "mirrored region (control)", "other": "another scan's region (control)"}
    blur = [[f"{edit_name[e]}: {region_name[r]}", f"{100 * g['drop'].mean():.1f} pts", f"{100 * g.flipped.mean():.1f}%", f"{100 * g.to_no_tumor.mean():.1f}%"]
            for (e, r), g in bl.groupby(["edit", "region"], sort=False)]

    return [
        ("Patient-level split (3 seeds, ~490 training images)",
         ["", "patient split", "class-matched random", "class+source-matched random", "full standard split"], patient),
        ("Fixing the readout (unfamiliar-source tumors, 3 seeds)", ["", "tumor recall", "false alarm"], readout),
        ("Fixing the readout, frozen SigLIP / MedSigLIP probes (unfamiliar-source tumors, 3 seeds)",
         ["", "tumor recall", "false alarm"], probes),
        ("Grad-CAM mass inside the tumor mask (correctly typed 512×512 tumors)",
         ["", "on tumor", "on another scan's mask", "uniform CAM"], cam),
        ("Blur-the-tumor (correctly classified 512×512 tumors)",
         ["", "drop in p(true class)", "prediction flipped", "flipped to no tumor"], blur),
    ]


def draw_tables(tables, path):
    heights = [len(rows) + 2.2 for _, _, rows in tables]
    fig, axes = plt.subplots(len(tables), 1, figsize=(10, 0.42 * sum(heights)), gridspec_kw=dict(height_ratios=heights))
    for ax, (title, header, rows) in zip(axes, tables):
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        t = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="left",
                     colWidths=[0.40] + [0.60 / (len(header) - 1)] * (len(header) - 1))
        t.auto_set_font_size(False)
        t.set_fontsize(9.5)
        t.scale(1, 1.35)
        for (r, _), cell in t.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if r == 0:
                cell.set_text_props(weight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")


def main():
    d = pd.read_csv(REPO / "results" / "robustness.csv")
    std, strict = d[d["split"] == "standard"], d[d["split"] == "strict"]
    table = []
    for col, label, pct in ROWS:
        m, s = std[col].mean(), std[col].std()
        spread = f"{100 * s:.1f}" if pct else f"{s:.3f}"
        table.append([label, f"{fmt(m, pct)} ± {spread}{'%' if pct else ''}",
                      fmt(strict[col].iloc[0], pct) if len(strict) else "–"])
    header = [" ", f"3 seeds (mean ± sd)", "strict split (1 seed)"]

    md = ["| " + " | ".join(header) + " |", "|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in table]
    later = later_tables()
    for title, head, rows in later:
        md += ["", f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows]
    (REPO / "results" / "summary.md").write_text("\n".join(md) + "\n")
    draw_tables(later, REPO / "figures" / "results_summary_patient.png")

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(table) + 0.6))
    ax.axis("off")
    t = ax.table(cellText=table, colLabels=header, loc="center", cellLoc="left", colWidths=[0.58, 0.24, 0.22])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.4)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_text_props(weight="bold")
    plt.tight_layout()
    plt.savefig(REPO / "figures" / "results_summary.png", dpi=200, bbox_inches="tight")
    print("\n".join(md))


if __name__ == "__main__":
    main()
