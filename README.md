# FieldEye: precision weeding from drone images

CS495 Deep Learning final project (Fall 2026), Theme 6: Computer Vision.

A hybrid CNN-Transformer, trained from scratch, that segments drone images of a sugar beet field into **soil, crop and weed**, so that herbicide can be applied only where weeds are present.

**Team:** Noura Haddaoui, Aziz Benzarti, Oumayma Abdelkefi, Mahdi Kassab

## Dataset
[PhenoBench](https://www.phenobench.org/dataset.html): 2,872 drone images (1024 x 1024) with pixel-level labels. The data is not stored in this repository (academic use, about 7 GB).

In Colab:
```python
!wget -O PhenoBench-v110.zip "https://www.phenobench.org/data/PhenoBench-v110.zip"
!unzip -q PhenoBench-v110.zip -d /content
```
The folder must contain `train/`, `val/` and `test/`. Set `PHENOBENCH_ROOT` if it is not at `/content/PhenoBench`. The test labels are hidden, so all scores are computed on the official validation split.

## Repository content
| Path | Content |
| --- | --- |
| `01_dataset_preprocessing_baseline.ipynb` | Data checks, label mapping, preprocessing, U-Net baseline |
| `CS495_Hybrid_CNN_Transformer_FieldEye.ipynb` | Core model: hybrid CNN-Transformer, training, comparison with the baseline, attention maps |
| `04_ablations.ipynb` | Ablation study: retrains the hybrid model with one component removed (Dice term, class weights, augmentation, Transformer) |
| `outputs/` | Results of the ablation runs: metrics (`*_results.json`), curves, confusion matrices, ablation table and figures |
| `FieldEye_Deliverable2_Report.pdf` | Deliverable 2 report: problem, dataset, preprocessing, baseline |

Model checkpoints (`*.pt`) are not stored in the repository.

## Results (validation split, trained from scratch, same settings)
| Model | Parameters | mIoU | Soil IoU | Crop IoU | Weed IoU |
| --- | --- | --- | --- | --- | --- |
| U-Net | 7.76 M | 0.834 | 0.993 | 0.942 | 0.566 |
| Hybrid CNN-Transformer | 21.7 M | 0.860 | 0.994 | 0.950 | 0.636 |

Scores are those of the best checkpoint by validation mIoU. Settings: 20 epochs, 512 x 512 crops, batch 8, AdamW, class-weighted cross-entropy + Dice, seed 42. The hybrid model also uses a 100-step warm-up and gradient clipping.

## Ablations
Each run retrains the hybrid model with the settings above and changes one thing (`04_ablations.ipynb`).

| Run | mIoU | Soil IoU | Crop IoU | Weed IoU | Status |
| --- | --- | --- | --- | --- | --- |
| Hybrid (reference) | 0.860 | 0.994 | 0.950 | 0.636 | done |
| Without Dice term | 0.738 | 0.992 | 0.913 | 0.308 | done, see note |
| Without class weights | | | | | not run yet |
| Without augmentation | | | | | not run yet |

**Note on the run without Dice.** Training diverged at epoch 15 (non-finite training loss; validation mIoU fell to 0.300). The row is the best checkpoint, reached at epoch 14. At epoch 14 the reference hybrid had mIoU 0.835 and weed IoU 0.567, which is the fair comparison. Without the Dice term the model learned the weed class much more slowly and training was unstable in this run (one seed). See `outputs/ablation_table.md`, `outputs/ablation_summary.png` and `outputs/ablation_weed_iou_curves.png`.

The CNN-only ablation, the SegFormer-B0 reference and the Gradio demo are in progress.

## Run
```bash
pip install -r requirements.txt
export PHENOBENCH_ROOT=/path/to/PhenoBench
jupyter notebook CS495_Hybrid_CNN_Transformer_FieldEye.ipynb
```
Use a GPU (about 1 hour per 20-epoch run on a T4). Outputs are written to `outputs/`.

- **Hybrid notebook:** set `USE_TRANSFORMER=0` for the CNN-only ablation and `TAG` to name the run.
- **Ablation notebook:** choose the runs in the `RUNS` list of the first code cell, then run all. A run whose results already exist in `outputs/` is skipped; a run that diverges is stopped and flagged in the table.
