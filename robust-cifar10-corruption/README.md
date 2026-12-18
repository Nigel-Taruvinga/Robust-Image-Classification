# Enhancing the Robustness of Deep Neural Networks Against Image Corruptions

**Repository:** https://github.com/Nigel-Taruvinga/Robust-Image-Classification  
**Author:** Nigel Taruvinga · Neural Networks and Deep Learning, final project (December 2026)

## Project development and AI assistance

Claude (Anthropic) was used as a technical and research assistant during development. It provided guidance on model selection and evaluation techniques, and assisted with the design and implementation of the baseline Convolutional Neural Network (CNN) and pretrained ResNet-18. It also supported discussion of transfer learning, augmentation strategies, experimental design, and implementation choices.

The author defined the research objective and project scope, directed the development through iterative prompts and decisions, ran the experiments, reviewed model outputs and diagnostic results, investigated observed performance failures, conducted and interpreted the augmentation ablation, and prepared the final analysis. AI assistance was used as guidance and implementation support; suggestions were reviewed against the project requirements and experimental evidence.

`PROMPTS.md` records representative development prompts, decisions, and the division of responsibilities. Its prompts are summaries of the development process, not claimed verbatim transcripts.

---

## What this project does

Image classifiers that score above 90% on clean images often fail when the same images are noisy, blurred, foggy or compressed. This project trains four CIFAR-10 classifiers that each change one factor (depth, ImageNet pretraining, corruption-aware augmentation) and tests them on all 15 corruptions × 5 severities of **CIFAR-10-C** (750,000 images per model). It uses 3 seeds per model and paired statistical tests, plus an ablation of the augmentation.

| Model | Clean accuracy | Corrupted accuracy (mCA) | Accuracy lost | Relative mCE (CNN = 100) |
|---|---|---|---|---|
| Baseline CNN | 90.3% | 68.1% | 22.2 pp | 100 |
| ResNet-18 (scratch) | 93.6% | 72.1% | 21.5 pp | 94.7 |
| ResNet-18 (pretrained) | **96.0%** | 73.6% | 22.4 pp | 93.7 |
| **Robust ResNet-18** (AugMix + noise + blur) | 95.5% | **88.5%** | **7.0 pp** | **36.4** |

Mean of 3 seeds. Key findings:
- Depth and pretraining raise clean accuracy but not robustness.
- Corruption-aware augmentation cuts the accuracy lost from 22 to 7 points, including on corruption families never seen in training (+4.4 points).
- Under heavy noise, the pretrained model collapses to predicting "cat".

**Ablation (seed 0): which part of the augmentation matters?**

| Model | AugMix | Noise + blur | Clean | mCA | Seen | Unseen | Train time |
|---|---|---|---|---|---|---|---|
| ResNet-18 (pretrained) | – | – | 95.9% | 74.4% | 63.1% | 84.2% | 6.6 min |
| + AugMix only | ✓ | – | 95.8% | 83.2% | 78.6% | 87.1% | 13.5 min |
| + noise/blur only | – | ✓ | 95.5% | 86.5% | 86.0% | 87.0% | 7.3 min |
| Robust ResNet-18 | ✓ | ✓ | 95.5% | **88.4%** | **88.4%** | **88.4%** | 12.6 min |

- Both components help, and they overlap. Noise/blur gives most of the gain at half of AugMix's training cost.
- On unseen families, either component gives the same gain.
- Only the combination is best on every family. It matters most for impulse noise (76% with either component alone, 87% with both).

## Repository map

| Path | What it is |
|---|---|
| `robust_cifar10_final.ipynb` | **The project notebook**, executed on Colab (15 Dec 2026) with all outputs: data, models, training, evaluation, results, hypothesis tests, ablation, demos |
| `results/executed_run_2026-12-14.ipynb` | Earlier executed run of the notebook (main results, demo figures) |
| `results/runs/*.json` | One file per (model, seed) run, saved by the notebook: hyperparameters, per-epoch loss and train/validation accuracy, best epoch, and accuracy on every corruption and severity. The 12 main runs were trained over several Colab sessions (the notebook resumes from these files), so their per-epoch logs are kept here and plotted in fig 6. The ablation runs' per-epoch logs are printed in the main notebook (section 5). |
| `results/*.csv` | Result tables: summary, per run, per family, per corruption, per severity, per class, hypothesis tests, ablation |
| `results/run_config.json` | Hyperparameters and hardware |
| `results/figures/` | All figures, including training curves (validation accuracy per epoch), the ablation (fig 9), demo examples and confusion matrices |
| `report/` | Final report in the course LaTeX template (IEEEtran): PDF, LaTeX source, BibTeX references and figures |
| `slides/` | Final presentation (PowerPoint) with speaker notes |
| `demo/robustness_demo.html` | Offline demo: download it and open it in any browser |
| `PROMPTS.md` | Representative development prompts, decisions, and AI-assistance disclosure |
| `requirements.txt` | Python packages |

## How to run

1. Open `robust_cifar10_final.ipynb` in Google Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. Allow Google Drive access: results are saved to `MyDrive/robust_cifar10/`.
2. **Full study:** about 2–3 hours on a T4. The notebook downloads CIFAR-10 (torchvision) and CIFAR-10-C (Zenodo, 2.9 GB) and caches both on Drive.
3. **Quick check:** set `QUICK = True` in section 1 for a ~10-minute smoke test.
4. Runs are resumable: each (model, seed) result is saved as JSON, and *Run all* after a disconnect skips finished runs.

You do not need to re-run anything to verify the results: the executed notebooks, CSV tables, run files and figures are the outputs of the runs reported above. Model weights (`*.pt`, 43 MB each) are not stored here; the notebook saves them to Google Drive, and the demo section re-trains any that are missing.

## Methods in one paragraph

All models see the same 45k/5k stratified train/validation split of CIFAR-10. Model selection uses the clean validation split only, and CIFAR-10-C is used only for the final test.

Training uses SGD (Nesterov, one-cycle schedule), mixed precision, and GPU-side crop/flip/noise/blur augmentation. Scratch models train for 30 epochs; pretrained models fine-tune for 8 epochs at 224×224.

The robust model adds AugMix (`all_ops=False`, so no operations overlap with test corruptions), Gaussian noise (p = 0.3) and Gaussian blur (p = 0.3). Noise and blur are therefore "seen" corruption families, while weather and digital are "unseen".

Metrics are mCA, degradation, normalized and relative mCE, seen/unseen accuracy, per-class drops and macro F1. Hypotheses are tested with Wilcoxon signed-rank tests across paired corruption types.

## Demo

- **Offline:** `demo/robustness_demo.html` works in any browser, with no internet connection. It contains 30 real test images × 15 corruptions × 5 severities and the four models' top-3 predictions.
- **Live:** section 12 of the notebook launches a Gradio app with a public link. One tab browses CIFAR-10-C test images; the other lets you upload your own photo and apply corruptions.

## References

- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019; CIFAR-10-C on Zenodo (record 2535967).
- Hendrycks et al., *AugMix*, ICLR 2020.
- He et al., *Deep Residual Learning*, CVPR 2016.
- Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
- The full list is in the report.

Compute: Google Colab, NVIDIA Tesla T4.
