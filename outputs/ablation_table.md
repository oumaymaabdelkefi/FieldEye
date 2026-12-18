| Model | Params (M) | mIoU | Soil IoU | Crop IoU | Weed IoU | delta mIoU | delta weed IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net baseline | 7.76 | 0.834 | 0.993 | 0.942 | 0.566 | -0.026 | -0.070 |
| Hybrid CNN-Transformer (reference) | 21.69 | 0.860 | 0.994 | 0.950 | 0.636 | ref | ref |
| Hybrid without Transformer (CNN-only) | 10.65 | 0.859 | 0.994 | 0.949 | 0.635 | -0.001 | -0.001 |
| Hybrid without Dice term * | 21.69 | 0.738 | 0.992 | 0.913 | 0.308 | -0.122 | -0.328 |

* Hybrid without Dice term: training diverged at epoch 15 (non-finite training loss). The row is the best checkpoint, reached at epoch 14, so it is not a converged 20-epoch result. At epoch 14 the reference hybrid had mIoU 0.835 and weed IoU 0.567: compare with these values, not with the final reference score.
