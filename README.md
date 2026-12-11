# YOLOv8 object detection on PASCAL VOC
Fine-tuning COCO-pretrained YOLOv8 models to detect the 20 PASCAL VOC object classes, with a live webcam demo.

![Predictions of the YOLOv8l model on validation images](val10/val_batch1_pred.jpg)

## Problem
Object detection: find every object of 20 everyday classes (person, car, dog, chair, bottle, …) in an image and draw a box around it. The goal was to build the full pipeline myself, from raw VOC annotations to a trained detector, and to compare a small and a large model.

## Data
- **PASCAL VOC 2007 + 2012**, official `train` and `val` splits.
- Train: VOC2007 train (2,501) + VOC2012 train (5,717) = **8,218 images**.
- Validation: VOC2007 val (2,510) + VOC2012 val (5,823) = **8,333 images, 23,605 objects**.
- I wrote a converter from VOC XML annotations to YOLO labels (class id plus box centre, width and height normalised to [0, 1]) and generated the `voc.yaml` dataset file.
- The dataset is not in this repo. Download the VOC2007 and VOC2012 trainval archives from the [PASCAL VOC site](http://host.robots.ox.ac.uk/pascal/VOC/).

## Approach
- [Ultralytics YOLOv8](https://docs.ultralytics.com/), starting from **COCO-pretrained weights** (fine-tuning, not training from scratch), image size 640.
- Two model sizes: **YOLOv8n** (3.0 M parameters) and **YOLOv8l** (43.6 M parameters). The small model trains fast and gives a baseline; the large one tests how much capacity helps on the same data.
- Runs:
  - `train1`: YOLOv8n, batch 16, 50 epochs.
  - `train2`: continued from `train1`'s best weights with a cosine learning-rate schedule. Planned 80 epochs, stopped after 58.
  - `train10`: YOLOv8l, batch 8, cosine schedule, early-stopping patience 10. Planned 60 epochs, stopped after 21 (resumed once at epoch 8).
- Optimizer set to `auto`: Ultralytics picked AdamW for `train1` and `train10` and SGD for `train2`.
- Trained on an NVIDIA GeForce RTX 3060 Laptop GPU.

## Results
On the validation set described above (8,333 images). These are VOC **val** numbers, not the VOC2007 **test** benchmark, so they are not directly comparable with published results.

| Run | Model | Epochs done | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| train1 | YOLOv8n | 50 | 0.797 | 0.669 | 0.745 | 0.542 |
| train2 | YOLOv8n (continued) | 58 of 80 | 0.782 | 0.641 | 0.722 | 0.519 |
| train10 | YOLOv8l | 21 of 60 | 0.782 | 0.664 | 0.743 | **0.552** |

Each row is the last recorded epoch of that run. Continuing the small model (`train2`) had not caught up with `train1` when it stopped. The large model reached the best mAP@0.5:0.95 after only 21 epochs and was still improving.

![mAP@0.5:0.95 per epoch for the three runs](images/train-epoch-1-2-10.png)

Curves, confusion matrices and example predictions for `train10` are in [`val10/`](val10/). Training settings and per-epoch metrics are in [`train10/`](train10/).

**Webcam demo.** The `train10` model ran live on a laptop webcam with OpenCV (last cell of the notebook). The saved log covers 1,043 frames at 480×640 with a median inference time of **31 ms per frame** on the GPU. Most detections were `person`, `bottle` and `chair`. There are no ground-truth labels for these frames, so this is a qualitative check, not a measured accuracy.

## Running it
```bash
pip install -r requirements.txt
jupyter notebook yolo_voc.ipynb
```
1. Extract the VOC2007 and VOC2012 trainval archives into `data/` (or change `VOC_ROOT` in the first cells).
2. Run the conversion cells. They build `data/VOC_YOLO/` and `voc.yaml`.
3. Run the training cells (`train1`, then optionally the YOLOv8l run), then the validation cells.
4. The last cell opens the webcam; press `Esc` to stop. It needs trained weights at `runs/detect/train10/weights/best.pt`. Weights are not included in this repo.

## What I'd do differently
I would evaluate on the VOC2007 test set so the numbers are comparable with published results, and let the YOLOv8l run finish instead of stopping at 21 of 60 epochs. I would also move the pipeline from one notebook into scripts with a config file per run, so that every result can be traced to its exact settings.
