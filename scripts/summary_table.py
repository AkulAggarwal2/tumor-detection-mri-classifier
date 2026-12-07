"""Turn results/robustness.csv into the headline table: mean ± sd over seeds, plus the strict split.

Writes results/summary.md (for the write-up) and figures/results_summary.png (for slides).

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
    (REPO / "results" / "summary.md").write_text("\n".join(md) + "\n")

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
