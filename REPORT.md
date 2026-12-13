# Technical and scientific report

Brain MRI tumour segmentation, type prediction, measurement and 3D reconstruction. Research prototype, version 0.3.0. Report date: 2026-12-14.

> **Bottom line.** One model outlines the tumour on four-sequence brain MRI (T1, T1ce, T2, FLAIR) and suggests its type (glioma, meningioma or brain metastasis). On a locked test set from the same
> research collections it was trained on, outlining is strong for glioma (Dice 0.88-0.92), good for meningioma (0.84-0.85) and **weak for metastasis (0.65-0.69)**. On another hospital's scans the
> **type prediction is unreliable**. It is **not a medical device**, has had no clinical validation and no radiologist review, and must not be used for diagnosis, grading or treatment decisions.

## 1. What the system does
* Input: four co-registered, skull-stripped 3D MRI volumes (NIfTI or MR-DICOM).
* Output: whole tumour (WT), tumour core (TC) and enhancing tumour (ET) masks; a type or **unsure**; volume, longest diameter, size and position per region; a report (HTML, JSON, CSV); NIfTI masks, STL/OBJ/PLY surfaces and a picture of the tumour inside the brain.
* Application: desktop (PyQt6 + VTK), runs on a CPU. The unified model takes about 3-4 minutes per scan on the development laptop (4 cores).

## 2. Data
| Collection | Tumour | Exams used | Notes |
|---|---|---|---|
| BraTS 2023 GLI | adult glioma | 191 in cross-validation, 192 in the test set; the earlier model's training exams stay on the training side | split made before the earlier model, never re-made |
| BraTS meningioma | meningioma | 762 cross-validation, 135 test | |
| UCSF-BMSR | brain metastases | 268 cross-validation, 46 test | T2 is synthetic; 92 cases have only an enhancing-tumour outline, so segmentation scores cover fewer cases |
| MOTUM (CC BY 4.0, DOI 10.12751/g-node.tvzqc5) | 29 glioma, 35 metastasis | 64, external test only | other hospital, thick slices; no meningioma |

No images or trained weights are stored in this repository. The collections carry their own terms (BraTS and UCSF-BMSR are for research use); check them before passing the model on or using it beyond research.

## 3. Method
* **Network:** MONAI SegResNet (3 sigmoid outputs: TC, WT, ET) with a second head that predicts the type from T1, T1ce and FLAIR. It starts from the earlier single-glioma model so that knowledge is kept.
* **Cross-validation:** five folds, grouped by patient and balanced by type, 40 epochs each. The final model is the ensemble of the five.
* **Leakage rules:** a patient is in one split or fold only; the patients the earlier model trained on are never used to validate or test; the split file is hashed and cannot change silently.
* **Cleaning:** unreadable, duplicated and inconsistent cases are removed before the folds are made.
* **Abstention:** probabilities are temperature-scaled on out-of-fold predictions; below a probability of 0.79 the answer is **unsure**.
* **Locked test:** run once (2026-12-13). Settings were not changed afterwards. Using it again would be a repeat use.

## 4. Results
Dice measures overlap with the expert outline (1 = identical). Brackets are 95 % intervals. Boundary distance (HD95) was **not measured** for this model.

### 4.1 Locked test, 373 exams
| Tumour | Exams with outlines | Whole tumour | Tumour core | Enhancing |
|---|---|---|---|---|
| Glioma | 192 | 0.914 [0.90-0.93] | 0.921 [0.90-0.94] | 0.876 [0.85-0.90] |
| Meningioma | 135 | 0.841 [0.80-0.88] | 0.852 [0.81-0.89] | 0.854 [0.81-0.89] |
| Metastasis | 33 | 0.686 [0.57-0.79] | 0.668 [0.55-0.77] | 0.647 [0.54-0.75] |
| Average of the three types | | 0.814 | 0.814 | 0.792 |

The average gives each type the same weight; averaged over exams it is higher (about 0.87 / 0.87 / 0.85) because metastasis is rare.

### 4.2 Tumour type, locked test
| Type | Exams | Found (recall) | Correct when named (precision) |
|---|---|---|---|
| Glioma | 192 | 0.80 | 0.93 |
| Meningioma | 135 | 0.97 | 0.86 |
| Metastasis | 46 | 0.74 | 0.61 |

Accuracy 0.855, balanced accuracy 0.837 [0.79-0.88]. The model gave an answer for 77 % of exams and 95 % of those answers were right.

**Collection shortcut:** with the tumour hidden, balanced accuracy is still 0.62 (chance 0.33). Each type comes from its own collection, so part of the type accuracy comes from how a collection looks, not from the tumour.

### 4.3 Cross-validation (1221 out-of-fold exams)
Mean Dice: glioma 0.903, meningioma 0.830, metastasis 0.665. Type balanced accuracy 0.857 [0.83-0.88], AUC 0.96; with the tumour hidden 0.58.

### 4.4 External scans (MOTUM, 64 exams)
| Tumour | Exams | Whole tumour Dice | Enhancing Dice | Type recall (forced choice) |
|---|---|---|---|---|
| Glioma | 29 | 0.80 | 0.55 | 0.45 |
| Metastasis | 35 | 0.74 | 0.55 | 0.49 |

The model answered **unsure for 47 of 64**; of the 17 answers it gave, **9 were correct**, and 6 said "meningioma", which does not occur in this collection. Tumour core was not scored. There is no external result for meningioma.

### 4.5 Against the earlier glioma-only model
On the same 168 glioma test patients (192 exams) the earlier model had mean Dice 0.910 (TC 0.918, WT 0.930, ET 0.883) and the unified model has 0.903: a small loss in exchange for two more tumour types. In cross-validation the average glioma Dice moved from 0.909 to 0.902; one fold lost 0.014.

## 5. Limitations
* **Not for clinical use.** No prospective study, no radiologist review, no regulatory assessment.
* **It assumes there is a tumour of one of the three types.** It has never seen a healthy brain, other tumour types, children or post-operative scans; its output on them is meaningless.
* **Metastasis** outlining is weak and small lesions can be missed.
* **Type prediction** must not be relied on for scans from a new source. The application and report say so.
* Scans must be skull-stripped and co-registered; the application does not do either.
* Probabilities are not certainty, and a good test score says nothing about one particular scan.
* The thick-slice fix (accepting scans by size in millimetres) was applied for the external test; thick-slice scans remain less accurate than 1 mm scans.
* DICOM reading is verified on synthetic series only.

## 6. Verification of the software
* **Automated tests:** `python -m pytest tests` -> 253 passed, 2 skipped (Windows 10, Python 3.12, CPU). The fixtures are synthetic: they check the code, not the accuracy of any model.
* **Measurements** on analytic ellipsoids (five orientations, anisotropic voxels): volume within 3 %, longest diameter within 1.6 mm, centroid within 0.5 mm, mesh volume within 4 %, watertight meshes. These errors come on top of the segmentation errors above.
* **Application with the final model:** loaded, analysed, reported, drew the 3D view and exported without errors on an artificial scan, and analysed one real BraTS scan from the command line (that case may have been used in training, so it is not evidence of accuracy).

## 7. Earlier work
* **Original notebook** (`notebooks/legacy/`, BraTS 2020): under-trained; its evaluation skipped missed tumours, voxel size was fixed at 1 mm and its test split had already been used to compare models, so its figures cannot support claims. `splits/legacy_seed42.json` is kept unchanged and marked as used.
* **Glioma-only model** (`notebooks/colab_seg_resnet_brats2023.ipynb`, 150 epochs): test Dice TC 0.918, WT 0.930, ET 0.883 on 168 patients. It is kept unchanged and was the starting point of the unified model.

## 8. Requirements
Python 3.12 and `requirements.txt` (torch 2.9.1, MONAI 1.6.2, nibabel, PyQt6, pyvista/VTK). Running the model needs no GPU; 16 GB RAM recommended. Training needs a CUDA GPU (Colab notebook `notebooks/colab_unified_cv_training.ipynb`) and is refused on a CPU. On Windows, torch must be imported before Qt (the launcher does this).
