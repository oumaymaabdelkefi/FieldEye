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
The folder must contain `train/`, `val/` and `test/`. Set `PHENOBENCH_ROOT` if it is not at `/content/PhenoBench`.

## Repository content
| Path | Content |
| --- | --- |
| `notebooks/01_dataset_preprocessing_baseline.ipynb` | Data checks, label mapping, preprocessing, U-Net baseline |
| `notebooks/02_hybrid_cnn_transformer.ipynb` | Core model: hybrid CNN-Transformer, training, comparison, attention maps |
| `docs/FieldEye_Deliverable2_Report.pdf` | Report: problem, dataset, preprocessing, baseline |
| `outputs/` | Results, figures and checkpoints |

## Results (validation split, trained from scratch, same settings)
| Model | Parameters | mIoU | Soil IoU | Crop IoU | Weed IoU |
| --- | --- | --- | --- | --- | --- |
| U-Net | 7.76 M | 0.834 | 0.993 | 0.942 | 0.566 |
| Hybrid CNN-Transformer | 21.7 M | 0.859 | 0.994 | 0.949 | 0.633 |

Settings: 20 epochs, 512 x 512 crops, batch 8, AdamW, class-weighted cross-entropy + Dice, seed 42. The hybrid model also uses a 100-step warm-up and gradient clipping. Ablations (CNN-only, loss, augmentation) and a SegFormer reference are in progress.

## Run
```bash
pip install -r requirements.txt
export PHENOBENCH_ROOT=/path/to/PhenoBench
jupyter notebook notebooks/02_hybrid_cnn_transformer.ipynb
```
Use a GPU. Set `USE_TRANSFORMER=0` for the CNN-only ablation and `TAG` to name each run. Outputs are written to `outputs/`.
