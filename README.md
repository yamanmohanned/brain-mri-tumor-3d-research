# Brain MRI tumour segmentation, type prediction, measurement and 3D reconstruction (research prototype)

> **Experimental research software - not a medical device.** Outputs are model predictions (or supplied annotations), not confirmed anatomy, and must not be used for
> diagnosis, grading or treatment decisions. Scientific status, measured results and open problems: [REPORT.md](REPORT.md). How to use everything: [USER_GUIDE.md](USER_GUIDE.md).

Pipeline: 4-modality MRI (T1, T1ce, T2, FLAIR; NIfTI or MR-DICOM) -> validation/QC -> RAS 1 mm working grid -> 3D SegResNet / U-Net (MONAI; BraTS regions WT/TC/ET) -> conservative
post-processing -> marching-cubes surfaces in scanner mm -> physical measurements -> PyQt6 + VTK GUI and NIfTI/STL/OBJ/PLY/CSV/HTML export. Evaluation: patient-level splits, BraTS-convention metrics,
bootstrap CIs, measurement errors, paired model comparison, pre-specified acceptance criteria and a conservative evidence label.

**Results** (locked test, 373 exams from the training collections): whole-tumour Dice 0.91 glioma, 0.84 meningioma, 0.69 metastasis. The suggested tumour type is **unreliable on scans from other
sources**. Read [REPORT.md](REPORT.md) before relying on any number.

**The trained model is not in this repository** (and neither is any image data). Ask the project owner for `unified_bundle.pth` and `unified_bundle.card.json` (about 95 MB), put both in
`weights\`, start the application, choose the model on the Dashboard and press **Load selected**, then upload T1, T1ce, T2 and FLAIR. The scans must be skull-stripped and co-registered.

## Install and run (Windows, Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m braintumor gui          # desktop application
.\.venv\Scripts\python.exe -m pytest                  # tests (GUI tests need a desktop session)
```
Place a trained `.pth` in `weights\` (git-ignored). Without a model the GUI can still measure and reconstruct a supplied BraTS-style label map ("annotation" mode).
The GUI has a light and a dark theme (sun/moon button in the top bar), drag-and-drop upload and radiology-style viewer tools (zoom, pan, window/level, scale bar, 1+2 layout); details in USER_GUIDE.md.

## Cloud GPU workflow (all heavy work)
Open `notebooks/cloud_gpu_pipeline.ipynb` in Colab (GPU runtime; Colab Secret `GITHUB_TOKEN`, read-only, this repo only). It runs: GPU check -> BraTS 2020 download into the VM -> dataset audit (+ legacy split check) ->
evaluation of the original checkpoint -> resumable training (persistent Drive run folder, wall-clock budget) -> baseline-vs-new comparison on the validation split -> 3D inference test.
The same stages are available as `python scripts/cloud_run.py <stage>` (Kaggle or any GPU VM). Details and provider comparison: USER_GUIDE.md section 18.

## Training the unified model (Colab)
`notebooks/colab_clean_data.ipynb` cleans the meningioma and metastasis data; `notebooks/colab_unified_cv_training.ipynb` runs the five-fold cross-validation, builds the model and evaluates the locked test once. Order of steps: USER_GUIDE.md section 19.

## BraTS 2023 SegResNet training on Colab (Drive-backed, resumable)
`notebooks/colab_seg_resnet_brats2023.ipynb` (30 documented cells) trains the existing SegResNet on BraTS 2023 with Synapse download, patient-level split, atomic verified checkpoints, automatic resume, TensorBoard, held-out test evaluation and reports, all persisted under `MyDrive/Brain_Tumor_Research/`. Supplementary code: `braintumor/colab/`. Audit, secrets setup, resume procedure, result locations and the pre-run checklist: [docs/COLAB_MIGRATION.md](docs/COLAB_MIGRATION.md). Result of the completed run (150 epochs, held-out test of 192 exams / 168 patients, evaluated once): mean Dice 0.910 (TC 0.918, WT 0.930, ET 0.883); full table, run record and known issues in section 10 of that document. Meningioma, metastasis and external-test data: `notebooks/colab_get_tumor_data.ipynb` (plan: USER_GUIDE.md section 19).

## Commands
`python -m braintumor` `audit` | `split` | `split-combined` | `analyze` | `train` | `evaluate` | `compare` | `gui`. Datasets and their label conventions are declared in `configs/datasets.yaml`
(unverified mappings are refused); split manifests live in `splits/` (`legacy_seed42.json` is historical and never modified).

## Layout
`braintumor/` (`unified/`, `render3d`, `colab/`, `geometry`, `io`, `preprocess`, `model`, `inference`, `postprocess`, `mesh`, `measure`, `metrics`, `splits`, `datasets`, `audit`, `data`, `train`, `evaluate`, `compare`, `pipeline`, `report`, `export`, `viz`, `gui/`) -
`tests/` - `scripts/cloud_run.py` - `notebooks/` (`cloud_gpu_pipeline.ipynb`, `legacy/` original Colab notebook, unmodified) - `configs/` - `splits/`.

## Environment notes
* Import torch before any Qt binding on Windows (`WinError 1114` otherwise); `python -m braintumor` and the test config do this.
* Never commit data, checkpoints or tokens (`.gitignore` covers `*.pth`, `*.nii*`, `data/`, `runs/`, `.env`); use `.env.example` as a template.
