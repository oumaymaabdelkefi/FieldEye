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
| `03_segformer_reference.ipynb` | Pretrained reference: SegFormer-B0 fine-tuned on the same data |
| `04_ablations.ipynb` | Ablation study: retrains the hybrid model with one component removed (Dice term, class weights, augmentation, Transformer) |
| `model.py` | Definition of the hybrid model, used by the demo |
| `app.py` | Gradio demo: upload a field image, get the mask and the weed coverage |
| `examples/` | Three PhenoBench validation images (early, mid and late growth stage) offered as examples in the demo |
| `outputs/` | Results of the runs: metrics (`*_results.json`), curves, confusion matrices, comparison and ablation tables and figures |
| `FieldEye_Deliverable2_Report.pdf` | Deliverable 2 report: problem, dataset, preprocessing, baseline |

Model checkpoints (`*.pt`) are not stored in the repository.

## Results (validation split, best checkpoint by validation mIoU)
| Model | Parameters | Epochs | mIoU | Soil IoU | Crop IoU | Weed IoU |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net (from scratch) | 7.76 M | 20 | 0.834 | 0.993 | 0.942 | 0.566 |
| Hybrid CNN-Transformer (from scratch) | 21.7 M | 20 | 0.860 | 0.994 | 0.950 | 0.636 |
| SegFormer-B0 (ImageNet-pretrained, fine-tuned) † | 3.71 M | about 34 † | 0.884 | 0.994 | 0.953 | 0.706 |

Settings: 512 x 512 crops, batch 8, AdamW, class-weighted cross-entropy + Dice, seed 42. The hybrid model and SegFormer also use a 100-step warm-up and gradient clipping; SegFormer uses a learning rate of 6e-5 instead of 1e-3 because its encoder is pretrained.

† **Note on the SegFormer run.** The training cell was executed twice in the same session without re-creating the model, so the 20 logged epochs continue from weights that were already fine-tuned (about 14 unlogged epochs, estimated from the session timing). The score corresponds to about 34 epochs, not to the 20-epoch budget of the other two models. SegFormer is a pretrained reference, not the core model: it shows what ImageNet pretraining brings on this dataset. See `outputs/model_comparison.md` and `outputs/model_comparison.png`.

## Ablations
Each run retrains the hybrid model with the settings above and changes one thing (`04_ablations.ipynb`).

| Run | mIoU | Soil IoU | Crop IoU | Weed IoU | Status |
| --- | --- | --- | --- | --- | --- |
| Hybrid (reference) | 0.860 | 0.994 | 0.950 | 0.636 | done |
| Without Dice term | 0.738 | 0.992 | 0.913 | 0.308 | done, see note |
| Without class weights | | | | | not run yet |
| Without augmentation | | | | | not run yet |

**Note on the run without Dice.** Training diverged at epoch 15 (non-finite training loss; validation mIoU fell to 0.300). The row is the best checkpoint, reached at epoch 14. At epoch 14 the reference hybrid had mIoU 0.835 and weed IoU 0.567, which is the fair comparison. Without the Dice term the model learned the weed class much more slowly and training was unstable in this run (one seed). See `outputs/ablation_table.md`, `outputs/ablation_summary.png` and `outputs/ablation_weed_iou_curves.png`.

The results of the CNN-only ablation are not in the repository yet.

## Run
```bash
pip install -r requirements.txt
export PHENOBENCH_ROOT=/path/to/PhenoBench
jupyter notebook CS495_Hybrid_CNN_Transformer_FieldEye.ipynb
```
Use a GPU (about 1 hour per 20-epoch run on a T4). Outputs are written to `outputs/`.

- **Hybrid notebook:** set `USE_TRANSFORMER=0` for the CNN-only ablation and `TAG` to name the run.
- **SegFormer notebook:** run all cells once, from a fresh session.
- **Ablation notebook:** choose the runs in the `RUNS` list of the first code cell, then run all. A run whose results already exist in `outputs/` is skipped; a run that diverges is stopped and flagged in the table.

## Demo
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch gradio pillow numpy
CKPT=outputs/hybrid_best.pt python app.py
```
On an Intel Mac, install PyTorch with `pip install "torch==2.2.2" "numpy<2" gradio pillow` (newer PyTorch versions have no Intel macOS build).

The demo needs the trained checkpoint `hybrid_best.pt` (not in the repository) in `outputs/`. Open the local address printed by Gradio (http://127.0.0.1:7860), upload a top-down field image or click one of the examples, and the app returns the segmentation mask, an overlay and the share of soil, crop and weed pixels. It runs on CPU (a few seconds per 1024 x 1024 image). Set `SHARE=1` to get a temporary public link, for example when running from Colab.

The example images come from the PhenoBench validation split (Weyler et al., IEEE T-PAMI 2024) and are included for academic demonstration only.
