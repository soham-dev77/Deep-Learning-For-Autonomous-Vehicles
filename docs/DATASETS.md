# Dataset Notes

## TuSimple

Used for lane semantic segmentation. TuSimple labels are line-delimited JSON records where each record points to the 20th frame of a clip and stores lane x-coordinates aligned to `h_samples`. The adapter converts those polylines into binary lane masks for U-Net training.

Expected root: `data/raw/tusimple`

## GTSRB

Used for traffic sign recognition. The adapter supports the common `Train.csv` layout and class-folder layout. The classifier predicts one of 43 GTSRB classes, then `utils/labels.py` maps selected classes to driving actions such as `STOP`.

Expected root: `data/raw/gtsrb`

## COCO

Used for object and pedestrian detection. `data/coco_detection.py` reads the instance JSON directly and can filter classes such as person, car, truck, bus, bicycle, motorcycle, and stop sign.

Expected root: `data/raw/coco`

## KITTI

Used for autonomous-driving object detection. `data/kitti_detection.py` parses `label_2/*.txt` files into Faster R-CNN targets. `scripts/create_yolo_kitti_yaml.py` can convert KITTI boxes to YOLO format for YOLO fine-tuning.

Expected root: `data/raw/kitti`

