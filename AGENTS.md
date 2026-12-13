# AGENTS.md

YOLOv3 training/inference scripts for the xView satellite-imagery challenge (2018-era Darknet-cfg PyTorch; not a package, no tests).

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
pip3 install -U -r requirements.txt
python train.py           # set train_path near the top of main() first
python train.py -resume 1 # resume from weights/latest.pt
python detect.py -image_folder path/to/images
```

- CI is only `format.yml` (Ultralytics Actions: Ruff, docformatter, Prettier, codespell, lychee), `cla.yml`, and `stale.yml`; nothing builds or runs the code. Smoke-test model changes with `python -c "import torch; from models import Darknet; Darknet('cfg/c60_a30symmetric.cfg', 320)(torch.zeros(1, 3, 320, 320))"`.

## Where to look

- Model: `models.py` (`parse_model_config` → `create_modules` → `Darknet`, `YOLOLayer` loss/metrics); architectures in `cfg/*.cfg` (default `cfg/c60_a30symmetric.cfg`, 60 classes, 30 anchors).
- Data: `utils/datasets.py` (`ListDataset` for training, `ImageFolder` for inference); labels/sampling weights from `utils/targets_c60.mat`.
- Helpers: `utils/utils.py` (xView class remapping, class weights, `build_targets`, NMS, AP, plotting); `utils/utils_xview.py` builds the `.mat` label file.
- `scoring/`: the official xView scorer vendored from DIU under Apache-2.0; keep its license text and avoid edits.
- `utils/analysis.m`: MATLAB anchor/outlier analysis, not part of the Python pipeline.

## Pitfalls

- Scripts use single-dash argparse flags (`-img_size`, `-batch_size`). `-resume` has no `type` and `-plot_flag`/`-secondary_classifier` use `type=bool`, so any non-empty value (including `0`) is truthy.
- Paths are hard-coded: `train.py`/`detect.py` pick data paths by `sys.platform` (macOS vs Linux), and `detect.py` loads `weights/xview_best_lite.pt`, forces CPU (`cuda = False`), and `rm -rf`s `-output_folder` (and `<output_folder>_img`) on start.
- `ListDataset` reads `<path>/<n>.tif` for image numbers sampled from the `.mat` file, crops 8 chips per image, so a `-batch_size 8` step yields 64 chips that `train.py` feeds to the model 4 at a time.
- Class indices: xView IDs 11–94 are remapped to 0–59 by `xview_classes2indices`; the 60-class count is hard-coded in `train.py` and the dataset.
- No version, release, or hosted weights; the old Google Cloud Storage weight URLs return 404.
