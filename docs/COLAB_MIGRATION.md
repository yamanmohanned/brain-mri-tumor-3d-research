# Running the SegResNet / BraTS 2023 experiment on Google Colab

Notebook: [`notebooks/colab_seg_resnet_brats2023.ipynb`](../notebooks/colab_seg_resnet_brats2023.ipynb) · Support code: [`braintumor/colab/`](../braintumor/colab) · Tests: `tests/test_colab_support.py`, `tests/test_colab_notebook.py`

The research code (`braintumor.model`, `.data`, `.train` loss/batch logic, `.metrics`, `.splits`, `.datasets`) is **re-used unchanged**. The only edit to an existing file is one new, *unverified* registry entry in `configs/datasets.yaml`.

---

## 1. Repository audit (what was found, and what it means)

| # | Finding | Consequence / decision |
|---|---|---|
| 1 | **The repository's experiment is BraTS 2020**, not 2023 (368 patients, `splits/legacy_seed42.json` = 257/55/56, Kaggle download in `scripts/cloud_run.py`). `configs/datasets.yaml` had no BraTS 2023 entry; `REPORT.md` lists BraTS 2023 as *blocked on access*. | Added `brats2023_gli` (patterns `*-t1n/t1c/t2w/t2f/seg`, labels NCR 1 / ED 2 / **ET 3**) with `verified: false`. The notebook scans **every** segmentation and writes a *run-time* registry with `verified: true` only if the labels match. A new patient-level split is created for BraTS 2023; the 2020 split is not applicable. |
| 2 | **ET = 3 in BraTS 2023 (4 in 2020/2021).** MONAI's `ConvertToMultiChannelBasedOnBratsClasses` (used by the legacy notebook) hard-codes 4 and would silently give an **empty ET channel** on 2023 data. | The repo's own `RegionsFromLabelsd` uses a per-dataset ET value, so it is re-used; a test proves MONAI's transform would have dropped the 2023 ET voxels. |
| 3 | "≈1251 patients" is the BraTS **2021 and 2023** glioma count (2020 has 369). | Notebook reports the actual count, accepts ≥ 90 % of 1251, stops below that. |
| 4 | **No Synapse download code exists in the repo.** (`cloud_run.py` only has Kaggle for BraTS 2020; `.env.example` has no Synapse entry.) | New implementation `braintumor/colab/synapse_data.py`. |
| 5 | **Synapse client API:** in `synapseclient` 4.15 `Synapse.get` is deprecated since 4.11.0 and `Synapse.getChildren` since 4.9.0, both *to be removed in 5.0.0*. | Only `synapseclient.operations.get` + `FileOptions` + `Project/Folder.walk` are used; pinned `synapseclient>=4.11,<5`. A test fails if any deprecated call appears. |
| 6 | **Checkpointing in `train.py`:** atomic `last.pth` every epoch ✓, versioned best ✓, resume ✓ (`weights_only=True`) — but no periodic checkpoints, no read-back verification/fsync, no fall-back copy, no RNG state, no validation loss, no CSV / TensorBoard, no precision/recall during training, DataLoader re-created every epoch, `FileExistsError` unless `--resume`. | Colab engine (`trainer.py`, `checkpointing.py`) adds these while keeping the recipe line for line (AdamW, warm-up + cosine, AMP + GradScaler, accumulation, BraTS empty-region Dice). Interrupt→resume produces the **same** losses/Dice/LR/weights as an uninterrupted run (tested). |
| 7 | **Early stopping** default `patience: 12` validation checks (= 60 epochs at `val_interval: 5`) would end the "150 epoch" run early. | Colab default `EARLY_STOP_PATIENCE = 0` (off); change in cell 1 if you want it. (0 in the repo's `train.py` would stop at epoch 1 — different semantics, hence the Colab-specific field.) |
| 8 | **Loss:** repo default is already `dicece` (Dice + BCE), "not yet ablated"; the legacy notebook used Dice only (zero gradient for an absent region — measured in `REPORT.md`, re-measured in cell 19). | Dice + BCE kept as requested; `LOSS = "dice"` reproduces the legacy loss. |
| 9 | **Legacy run facts:** the committed legacy notebook shows SegResNet at **30** epochs (3 → 10 → 30) and U-Net 15 → 30; an "epoch 18" run is not in the repo. Legacy checkpoints lived in `MyDrive/brain-tumor-3d-print/weights/{segresnet,unet}_{best,last}.pth` (best = bare `state_dict`, last = dict with `best_dice`). | Cell 5 lists every `.pth/.pt/.ckpt` on your Drive (read-only). Old BraTS 2020 weights are **never** used to resume a BraTS 2023 run (different data → different experiment). |
| 10 | `requirements.txt` pins a Windows/Qt desktop stack (`PyQt6`, `pyvista`, `vtk`, `torch==2.9.1` …) irrelevant for training. | Colab keeps its own torch/numpy/scipy (matched to the GPU driver); only missing packages are installed, MONAI pinned to 1.6.2. |
| 11 | Existing `cloud_gpu_pipeline.ipynb` puts the GitHub token in the clone URL (visible in process args until scrubbed), assumes a T4 (`gpuType`), writes to `brain-tumor-3d-print/runs_v2`. | New notebook passes the token via an environment header (never in a URL/`.git/config`), adapts to any GPU, uses the requested `Brain_Tumor_Research/` layout. The old notebook is untouched. |
| 12 | **Pre-existing, not fixed here:** `braintumor/evaluate.py` calls `boxplot(labels=…)`, removed in matplotlib ≥ 3.11 (the error is swallowed → no `dice_boxplot.png`; `test_evaluation_pipeline_outputs_…` fails on matplotlib 3.11). The deployed-pipeline evaluator has never run on real data (`REPORT.md`). | The notebook uses its own per-patient evaluation built on `braintumor.metrics`; `braintumor.evaluate` remains available from the CLI (the notebook exports `BRAINTUMOR_REGISTRY` for it). |

### Bug found while building this (and fixed)
MONAI's `PersistentDataset` returns freshly computed items and cache hits with different types for `CropForegroundd`'s bookkeeping keys; a batch mixing both crashes the collate. That is exactly the state after a disconnect **while the cache was half built**. The engine drops those two unused keys (`DeleteItemsd`), covered by a regression test that fails without the fix.

---

## 2. Required changes to the existing project

| File | Change |
|---|---|
| `configs/datasets.yaml` | + `brats2023_gli` entry, `verified: false` |
| `braintumor/colab/*` | **new** supplementary package (8 modules) |
| `notebooks/colab_seg_resnet_brats2023.ipynb` | **new** |
| `tests/test_colab_support.py`, `tests/test_colab_notebook.py` | **new** (59 tests) |
| `docs/COLAB_MIGRATION.md` | **new** (this file) |

Nothing else is modified.

---

## 3. Colab Secrets (tokens)

Left sidebar ▸ **key icon (Secrets)** ▸ *Add new secret*, switch **Notebook access ON** for each:

| Name | Value | How to create |
|---|---|---|
| `SYNAPSE_AUTH_TOKEN` | Synapse personal access token | https://www.synapse.org/#!PersonalAccessTokens: ▸ *View* + *Download* |
| `GITHUB_TOKEN` | fine-grained read-only token | GitHub ▸ Settings ▸ Developer settings ▸ Fine-grained tokens ▸ this repository only ▸ *Contents: Read-only* |

How the code uses them (`braintumor/colab/synapse_data.get_secret`, notebook cells 6 and 9):

```python
from google.colab import userdata
token = userdata.get("SYNAPSE_AUTH_TOKEN")      # read at the moment of use; never printed
syn.login(authToken=token, silent=True)         # official token login
token = None
```
Tokens are not written to the notebook, outputs, logs, git config, URLs or exception messages (`redact()` scrubs messages; a test asserts the token never appears in notebook output). Never paste a token into a cell or a chat.

## 4. Connecting GitHub
Cell 6 clones `REPO_REF` of `yamanmohanned/brain-mri-tumor-3d-research` with `git -c http.extraheader` supplied through environment variables (so nothing is persisted), prints the commit and shows that the remote URL contains no credentials. Until the Colab pull request is merged, `REPO_REF` points at the development branch; after merging set `REPO_REF = "main"` in cell 1.

## 5. Dataset download
BraTS 2023 requires that **you** obtain access: request via the BraTS data-access form and accept the access terms on the Synapse project (project `syn51156910`, https://www.synapse.org/brats2023). The notebook cannot and does not bypass this.
* Cell 9: login (skipped entirely if the data are already on Drive).
* Cell 10: walks the project for the glioma **training** archive (`ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip` per the public repositories using it; the pattern is deliberately a little looser), lists candidates, **refuses to guess** if several match (then set `SYNAPSE_ENTITY_ID`), checks free Drive space, downloads with retries/backoff, verifies md5/size, records them in `dataset/raw/download_record.json`. An existing verified file is never downloaded again.
* Cells 11–13: archive integrity (per-modality file counts), resumable extraction, scan of all cases, `dataset_manifest.json`.

**Confirmed on a real run (2026-11-29, Colab L4):** the project walk found exactly one candidate, `syn51514132` = `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip` (folder `BraTS 2023 Challenge/Data/BraTS-GLI`), 12.27 GiB, md5 `1abc1e06776230cc440977e4472dd5e1` (matched Synapse after download); the archive has 6255 members = **1251 cases x 5 files** (t1n, t1c, t2w, t2f, seg).

**Drive budget.** The archive is ~12.3 GiB. Unzipped on Drive it needs ~12.3 GiB more, plus ~2 GiB for checkpoints, logs and reports. A free 15 GB Drive therefore cannot hold both. `EXTRACT_MODE` (cell 1) controls this: `"auto"` (default) unzips on Drive only if the data fit **and** leave 3 GiB free, otherwise onto the VM's local disk (`LOCAL_DATA_DIR`, fast, temporary). The verified zip always stays on Drive; after a runtime reset cells 9-12 skip the Synapse login and simply unzip again (minutes). For a 150-epoch run a larger Google One plan is the comfortable option; with 15 GB the zip + results leave only ~1 GiB of slack.

## 6. Resuming training
Reconnect → run the notebook from cell 1. Finished work is skipped; cell 23 loads the newest checkpoint that loads and validates (`latest_checkpoint.pth` → `.prev.pth` → newest `checkpoint_epoch_NNN.pth`) and continues at the next epoch with model, optimiser, scheduler, GradScaler, best score, early-stopping counter, history and RNG states restored. Settings that define the experiment cannot silently change on resume (explicit `ALLOW_CONFIG_CHANGE_ON_RESUME`), and a different split file is always refused. `MAX_HOURS_PER_SESSION` stops cleanly after the epoch that crosses the budget.

**After a repository update, restart the Python session.** Cell 6 re-fetches the newest commit of `REPO_REF`, but Python keeps already-imported modules in memory, so later cells could run old code (`module ... has no attribute ...`). Cell 6 now detects this (repository changed while old code is loaded) and stops with the instruction *Runtime ▸ Restart session*, then run again from cell 1. Drive and the VM disk are kept; finished steps are skipped.

**Keep the training code frozen during a run.** Every resume re-fetches the newest commit of `REPO_REF`, and a long run spans many sessions. Each session's code commit is stored in the checkpoint, in `config_resolved.json` and as one line in `logs/sessions.jsonl`; if a resume finds a different commit than the checkpoint was written with, `training.log` shows `CODE VERSION CHANGED a -> b`. Changes to evaluation/plotting code are harmless to the experiment; changes to `trainer.py`, `checkpointing.py`, `data.py`, `train.py` or `model.py` are not - check the commit diff before trusting results. To freeze completely, point `REPO_REF` at a tag after merging.

## 7. Where results are stored (`MyDrive/Brain_Tumor_Research/`)
```
dataset/raw/  extracted/  processed/(patient_split.json, scan_cache.json, datasets_runtime.yaml)   dataset/dataset_manifest.json
experiments/SegResNet_BraTS2023/
  checkpoints/     latest_checkpoint.pth (every epoch), latest_checkpoint.prev.pth, checkpoint_epoch_010.pth …, checkpoint_index.json (sha256)
  best_model/      best_seg_resnet.pth (+ .card.json), versions/best_epoch_NNN.pth
  logs/            training_history.csv, training.log, status.json, sessions.jsonl (one line per session: code commit, start epoch), history_backups/
  tensorboard/  predictions/test/*_pred.nii.gz  evaluation/{val,test}_*  visualizations/  configurations/
reports/           <experiment>_report_*.md / _summary_*.json / CSV copies
```
Only the MONAI cache (rebuildable) is on local `/content`.

---

## 8. What was verified, and what could not be

**Verified here (CPU, synthetic BraTS-2023-structured phantoms, torch 2.15 / MONAI 1.6.2):** all 59 new tests (atomic/verified checkpoints, truncated-file fall-back, NaN refusal, RNG round-trip, interrupt-and-resume ≡ uninterrupted run, resume with a half-built cache, time-budget pause, config-change refusal, download skip/retry/quarantine/redaction with a fake backend, resumable and zip-slip-safe extraction, label-convention gate, patient-level split, test-set reuse guard, figures) and an **end-to-end execution of all 30 notebook cells in two sessions** (download once, simulated disconnect, second session skips login/download/split and resumes at epoch 2 to completion; final audit all PASS). The repository's own training/data/metrics tests still pass (the one pre-existing matplotlib-3.11 failure is item 12 above).

**Not verifiable here — please watch these on first use:**
1. **Live Synapse calls:** the sandbox could not reach Synapse, but the first real Colab run confirmed login with a personal access token, `Project.walk`, discovery of the training archive, the download and the md5 check (see section 5). Not yet exercised live: the retry path after a mid-download disconnect.
2. **GPU behaviour and speed** (VRAM headroom, AMP, real epoch time, Drive write time). A first Colab run on an L4 (compute capability 8.9) showed that the torch build lists `sm_86` but no `sm_89`; the earlier exact-name check wrongly rejected it (fixed: the test is now a real kernel launch). **Measured in the real run (section 10):** about 13.5 h of recorded training for 150 epochs, with large and unexplained swings in epoch time; the "~5 h" first guess was wrong, so treat cell 22's estimate as a lower bound.
3. **Colab specifics** (Secrets prompt, Drive mount, pre-installed package versions, local disk size for the MONAI cache — cell 17 projects the cache size and warns).
4. **Real BraTS 2023 file layout** beyond the documented `BraTS-GLI-NNNNN-NNN-{t1n,t1c,t2w,t2f,seg}.nii.gz`; cells 11–13 fail loudly if it differs.

---

## 9. Checklist before starting the 150-epoch run

- [ ] Colab runtime type = GPU; cell 3 shows the GPU you expect.
- [ ] Secrets `SYNAPSE_AUTH_TOKEN` and `GITHUB_TOKEN` exist with *Notebook access ON* (cell 4 says `found`).
- [ ] Synapse BraTS 2023 access granted and terms accepted (cell 10 lists exactly one candidate archive).
- [ ] Cell 11 PASS (equal file counts) and cell 13 says `label mapping verified: True` with observed labels `[0, 1, 2, 3]`.
- [ ] Cell 14 figure checked by eye: overlays match the tumours, modality order T1 / T1ce / T2 / FLAIR.
- [ ] Cell 15: patient overlap `0`; split file saved (sha256 noted).
- [ ] Cell 16 all PASS (label counts equal the raw file); cell 17 cache projection fits the local disk.
- [ ] Cells 18–21 PASS; cell 22 preflight PASSED (interrupt-and-resume smoke test) and the measured estimate is acceptable.
- [ ] Hyper-parameters in cell 1 are the ones you intend (defaults = `configs/train.yaml`); `EXPERIMENT_NAME` is new if you change any of them.
- [ ] Enough Google Drive space for archive + extraction + ~1 GB of checkpoints.
- [ ] You know the restart procedure: reconnect → run cell 1 … cell 23.
- [ ] Decision made in advance: the test set (cell 27) is evaluated **once**, after training, with no changes afterwards.

---

## 10. Run record: `SegResNet_BraTS2023` (real Colab run, notebook executed end to end)

All 30 cells were run on Colab and the notebook was saved with its outputs (`notebooks/colab_seg_resnet_brats2023.ipynb`). Cell 30 reported **12 of 12 checks PASS**. The figures below are copied from those saved outputs; nothing here is estimated.

**Data and split.** BraTS 2023 glioma training archive (`ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`, 12.6 GB), 1251 exams, labels `{0,1,2,3}` verified (ET = 3). Patient-level 70/15/15 split, sha256 `2b82000d55073bd4...`: train 794 patients / 868 exams, validation 171 / 191, test 168 / 192.

**Model and training.** MONAI SegResNet, 4,702,227 parameters, Dice + BCE, AdamW, AMP, 150 epochs (3 warm-up + cosine), 128^3 patches. Recorded training time 13.45 h; no skipped batches; peak GPU memory 5.69 GB. Best validation Dice 0.9105 at epoch 110, flat from about epoch 85 (best checkpoint sha256 `b984a56f4ae725788e77ad166366971f92eab9882f46d18aefa8a5494a480f7f`).

**Two sessions, two GPUs.** The first session ended after epoch 117 (the computer shut down and the A100 usage limit was reached). Everything came back from Drive: training resumed from the epoch-117 checkpoint on a **T4** and finished at epoch 150. Epochs 1-117 therefore ran on an A100 and 118-150 on a T4. The first session predates the per-session code record (`sessions.jsonl`). Since the first commit of this notebook (`ddfaafd`), the only change to `trainer.py` up to the end of the run is bookkeeping (recording the commit), and `checkpointing.py`, `data.py`, `train.py` and `model.py` are unchanged, so the training maths is the same in both sessions. Later commits on `main` touch `trainer.py` only in the preflight helper and `model.py` only to route the unified-model bundle format, so SegResNet training behaves as it did.

**Final evaluation** (best checkpoint, sliding-window overlap 0.5, threshold 0.5, evaluated once; the test split was never used for training, checkpoint selection or tuning). Dice is the mean over exams with a 95% interval from resampling whole patients.

| Region | Validation Dice | Test Dice [95% CI] | Test median Dice | Test precision | Test recall | Test HD95 median (mm) | Test HD95 mean, penalised (mm) |
|---|---|---|---|---|---|---|---|
| TC | 0.9220 | **0.9177** [0.897, 0.936] | 0.9628 | 0.9223 | 0.9297 | 1.41 | 4.20 |
| WT | 0.9340 | **0.9295** [0.916, 0.941] | 0.9539 | 0.9466 | 0.9223 | 2.24 | 4.64 |
| ET | 0.8754 | **0.8830** [0.858, 0.905] | 0.9341 | 0.8887 | 0.8994 | 1.00 | 6.43 |
| mean of 3 | 0.9105 | **0.9100** | | | | | |

Validation and test differ by at most 0.008 per region, well inside the intervals. The training-time validation score (overlap 0.25) and this evaluation (overlap 0.5) agree to four decimals, which also confirms that the evaluation code reproduces the trainer's number. Evaluation took 13 min (validation) and 20.5 min (test).

**How to read the numbers.** The median is higher than the mean in every region: most cases are segmented very well and a small tail of failures lowers the average. The penalised HD95 mean is larger than the median because cases with one empty mask are charged the volume diagonal. These are scores on a split of the public training data with an exam-level, empty-region-aware Dice; they are **not** comparable to BraTS challenge leaderboard numbers (hidden test set, lesion-wise metrics). One seed, one split: the intervals reflect which patients were sampled, not variation between trainings.

**Qualitative check (cell 28, test patients).** The best, median and two random cases look right on the figure. The worst whole-tumour case (`BraTS-GLI-01364-000`, WT 0.257 with TC 0.932 and ET 0.878) is a **missed peritumoral-oedema region**: on the displayed slice the reference marks a large oedema area (subtle FLAIR signal, no enhancing core on that slice) and the model predicts almost none of it, while the tumour core is found correctly. In `BraTS-GLI-00014-001` (ET 0.667) the reference labels the whole mass as enhancing, whereas the model splits it into enhancing and necrotic parts; TC and WT are still 0.85 and 0.94. This is a description of single slices of single patients, not an analysis of error causes.

**Known issues observed in this run (none changed a result):**
1. **Epoch time was unstable.** Median training time per epoch on the A100 was 74 s (epochs 2-25), 134 s (26-85) and 687 s (86-117); on the T4 about 250 s (119-125), 373 s (126-139, maximum 1153 s) and 304 s (140-150). Validation stayed near 128 s. Speed recovered without restarting the runtime, so it is not an accumulating bug in the code. A shared-CPU bottleneck in the augmentation-heavy training loader is a hypothesis only: no CPU or disk measurements of the slow epochs are recorded here. A future run should log CPU load (the optional system-monitor cell) to settle it.
2. **Harmless `Exception ignored ... DataLoader ... child process` messages** (about 110 in the training output) appear when worker processes are torn down. Training and results are unaffected.
3. The MONAI `Orientationd` `FutureWarning` in evaluation is cosmetic.
4. `braintumor/evaluate.py` still has the pre-existing matplotlib 3.11 box-plot incompatibility (audit table, item 12); the Colab notebook does not use it.
