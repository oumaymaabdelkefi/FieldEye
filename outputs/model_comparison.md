| Model | Params (M) | Epochs | mIoU | Soil IoU | Crop IoU | Weed IoU |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net (from scratch) | 7.76 | 20 | 0.834 | 0.993 | 0.942 | 0.566 |
| Hybrid CNN-Transformer (from scratch) | 21.69 | 20 | 0.860 | 0.994 | 0.950 | 0.636 |
| SegFormer-B0 (ImageNet-pretrained, fine-tuned) † | 3.71 | about 34 † | 0.884 | 0.994 | 0.953 | 0.706 |

† The training cell was executed twice in the same Colab session without re-creating the model, so the 20 logged epochs continue from weights that had already been fine-tuned (first logged epoch: loss 0.181, val mIoU 0.864). The first pass was not logged; from the session timing it lasted about 30 minutes, roughly 14 epochs. This result therefore corresponds to about 34 epochs with the warm-up and cosine schedule applied twice, not to the 20-epoch budget of the other models.

Validation split, best checkpoint by validation mIoU. SegFormer-B0 is a pretrained reference; the U-Net and the hybrid model are trained from scratch.
