"""Reproduce the project's results in order: notebooks 01-04 and the scripts they depend on.

  python scripts/run_all.py --list            what the stages are, what each needs and makes
  python scripts/run_all.py --dry-run         what would run, without running it
  python scripts/run_all.py                   run every stage whose outputs are missing
  python scripts/run_all.py --force           redo everything (deletes the stage's outputs first)
  python scripts/run_all.py --only blur_tumor,summary_table   (reruns them even if done)
  python scripts/run_all.py --skip embed_medsiglip
  python scripts/run_all.py --with medgemma   also run the ~2 h MedGemma zero-shot (off by default)

Stages run in the order below and stop at the first failure. A stage counts as done when all its
outputs exist, so an interrupted run resumes where it stopped. Missing inputs (data, Hugging Face
token, outputs of an earlier stage) are reported before anything runs. Notebooks are executed
into results/notebook_runs/ (gitignored) so the committed notebooks are left alone.

Rough cost on an M2 Max: notebook 01 and robustness.py ~25 min each, the SigLIP embeddings ~15 min each
plus a multi-GB download, MedGemma ~2 h, everything else a few minutes.
"""

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA = Path(os.environ.get("BRAIN_MRI_DIR", REPO / "data" / "archive"))
SIGLIP = "google/siglip-so400m-patch14-384"
MEDSIGLIP = "google/medsiglip-448"


@dataclass
class Stage:
    name: str
    cmd: list
    outputs: list = field(default_factory=list)  # relative to REPO; all present = done
    needs: list = field(default_factory=list)    # relative to REPO (or absolute) inputs
    needs_hf_token: bool = False
    reset: bool = True        # delete outputs on --force (False for resumable stages)
    optional: bool = False    # only with --with <name>
    what: str = ""


def notebook(n, name, outputs, needs=(), what=""):
    cmd = [PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir",
           "results/notebook_runs", "--ExecutePreprocessor.timeout=-1", f"notebooks/{name}.ipynb"]
    return Stage(f"nb{n:02d}", cmd, list(outputs), list(needs), what=what)


def script(name, *args, **kw):
    return Stage(kw.pop("stage", name), [PY, f"scripts/{name}.py", *args], **kw)


STAGES = [
    notebook(1, "01_data_audit_and_training", ["checkpoints/resnet18_best.pt", "features/test.npz", "figures/training_curves.png"],
             [DATA], "audit, dedup, fine-tune, checkpoint + ResNet features"),
    notebook(2, "02_source_shift", ["figures/missed_tumors.png"], ["checkpoints/resnet18_best.pt"],
             "errors by class x source"),
    notebook(3, "03_probing_gradcam_steering", ["figures/steer_vs_threshold.png"], ["checkpoints/resnet18_best.pt", "features/test.npz"],
             "probes, Grad-CAM, steering with controls"),
    script("robustness", outputs=["results/robustness.csv"], needs=[DATA], what="3 seeds + strict split (~20 min per run)"),
    script("embed_siglip", SIGLIP, "siglip", stage="embed_siglip", outputs=["features/siglip.npz"], needs=[DATA],
           what="frozen SigLIP embeddings (downloads the model)"),
    script("embed_siglip", MEDSIGLIP, "medsiglip", stage="embed_medsiglip", outputs=["features/medsiglip.npz"], needs=[DATA],
           needs_hf_token=True, what="frozen MedSigLIP embeddings (gated model)"),
    script("zero_shot_prompts", SIGLIP, "siglip", stage="prompts_siglip", outputs=["features/siglip_prompts.npz"],
           needs=["features/siglip.npz"], what="6 zero-shot prompt sets"),
    script("zero_shot_prompts", MEDSIGLIP, "medsiglip", stage="prompts_medsiglip", outputs=["features/medsiglip_prompts.npz"],
           needs=["features/medsiglip.npz"], needs_hf_token=True, what="6 zero-shot prompt sets"),
    script("medgemma_zero_shot", outputs=["results/medgemma_zero_shot.csv"], needs=[DATA], needs_hf_token=True, reset=False,
           optional=True, what="MedGemma 2 E4B zero-shot, ~2 h, resumable"),
    notebook(4, "04_foundation_models", ["figures/foundation_model_comparison.png"],
             ["checkpoints/resnet18_best.pt", "features/siglip.npz", "features/medsiglip.npz",
              "features/siglip_prompts.npz", "features/medsiglip_prompts.npz", "results/medgemma_zero_shot.csv"],
             "fine-tuned vs. probe vs. zero-shot"),
    script("figshare_match", outputs=["results/figshare_matches.csv"], needs=[DATA, "data/figshare"],
           what="match Kaggle to Figshare slices (patient IDs, masks); Figshare must be unzipped into data/figshare/x_*/"),
    script("patient_split", outputs=["results/patient_split_runs.csv", "results/patient_split.csv"],
           needs=["results/figshare_matches.csv"], what="patient-level split + size-matched control (3 seeds)"),
    script("patient_split_source_matched", outputs=["results/patient_split_source_matched.csv"],
           needs=["results/figshare_matches.csv"], what="control matching class x source counts of the patient split (3 seeds)"),
    script("gradcam_tumor", outputs=["results/gradcam_tumor.csv", "figures/gradcam_tumor_overlap.png"],
           needs=["results/figshare_matches.csv", "data/figshare", "checkpoints/resnet18_best.pt"], what="Grad-CAM vs. tumor masks"),
    script("blur_tumor", outputs=["results/blur_tumor.csv"],
           needs=["results/figshare_matches.csv", "data/figshare", "checkpoints/resnet18_best.pt"], what="blur-the-tumor test"),
    script("fix_readout", outputs=["results/fix_readout.csv"], what="threshold / readout / rebalancing on the ResNet (3 seeds, ~25 min)"),
    script("fix_readout_probes", outputs=["results/fix_readout_probes.csv"],
           needs=["features/siglip.npz", "features/medsiglip.npz"], what="same readout fixes on SigLIP / MedSigLIP probes"),
    script("summary_table", outputs=[], needs=["results/robustness.csv", "results/patient_split_runs.csv", "results/patient_split_source_matched.csv",
                                                "results/fix_readout.csv",
                                                "results/fix_readout_probes.csv", "results/gradcam_tumor.csv", "results/blur_tumor.csv"],
           what="results/summary.md + summary figures (always re-run, cheap)"),
]


def has_hf_token():
    if os.environ.get("HF_TOKEN"):
        return True
    env = REPO / ".env"
    return env.exists() and any(line.startswith("HF_TOKEN=") and line.strip() != "HF_TOKEN=" for line in env.read_text().splitlines())


def path(p):
    return Path(p) if Path(p).is_absolute() else REPO / p


def done(st):
    return bool(st.outputs) and all(path(o).exists() for o in st.outputs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo selected stages from scratch")
    ap.add_argument("--only", default="", help="comma-separated stage names")
    ap.add_argument("--skip", default="", help="comma-separated stage names")
    ap.add_argument("--with", dest="extra", default="", help="comma-separated optional stages to include")
    a = ap.parse_args()
    names = {s.name for s in STAGES}
    for opt in (a.only, a.skip, a.extra):
        bad = set(filter(None, opt.split(","))) - names
        if bad:
            ap.error(f"unknown stage(s): {', '.join(sorted(bad))}; see --list")

    if a.list:
        for s in STAGES:
            flag = " [optional: --with]" if s.optional else ""
            print(f"{s.name:18s} {'done' if done(s) else 'todo':4s} {s.what}{flag}")
            if s.needs:
                print(f"{'':23s}needs:   {', '.join(map(str, s.needs))}{' + HF token' if s.needs_hf_token else ''}")
            if s.outputs:
                print(f"{'':23s}outputs: {', '.join(s.outputs)}")
        return

    only, skip, extra = (set(filter(None, x.split(","))) for x in (a.only, a.skip, a.extra))
    chosen = [s for s in STAGES if (not only or s.name in only) and s.name not in skip and (not s.optional or s.name in extra)]
    redo = lambda s: a.force or s.name in only  # rerun even if done: outputs are deleted first (some scripts append)
    todo = [s for s in chosen if redo(s) or not done(s) or not s.outputs]

    # Preflight: everything an upcoming stage reads must already exist or be made by an earlier selected stage.
    will_make = set()
    problems = []
    for s in todo:
        for n in s.needs:
            if not path(n).exists() and n not in will_make:
                problems.append(f"{s.name}: missing {n}")
        if s.needs_hf_token and not has_hf_token():
            problems.append(f"{s.name}: needs HF_TOKEN (environment or .env) and accepted model terms")
        will_make.update(s.outputs)
    if problems:
        sys.exit("Cannot start:\n  " + "\n  ".join(problems))

    print(f"{len(todo)} stage(s) to run: {', '.join(s.name for s in todo) or 'none'}")
    for s in todo:
        print(f"\n=== {s.name}: {s.what}\n$ {' '.join(map(str, s.cmd))}", flush=True)
        if a.dry_run:
            continue
        if redo(s) and s.reset:
            for o in s.outputs:
                path(o).unlink(missing_ok=True)
        (REPO / "results" / "notebook_runs").mkdir(parents=True, exist_ok=True)
        if subprocess.run(s.cmd, cwd=REPO).returncode:
            sys.exit(f"stage {s.name} failed; fix it and rerun (finished stages are skipped)")
    print("\nall requested stages finished" if not a.dry_run else "\n(dry run: nothing executed)")


if __name__ == "__main__":
    main()
