from __future__ import annotations


DATASET_GUIDE = """
Dataset placement guide
=======================

TuSimple lane detection:
  data/raw/tusimple/
    clips/
    label_data_0313.json
    label_data_0531.json
    label_data_0601.json

GTSRB traffic signs:
  data/raw/gtsrb/
    Train.csv
    Train/<class_id>/*.png
  or the official class folders with GT-xxxxx.csv files.

COCO 2017 detection:
  data/raw/coco/
    train2017/
    val2017/
    annotations/instances_train2017.json
    annotations/instances_val2017.json

KITTI object detection:
  data/raw/kitti/
    training/image_2/*.png
    training/label_2/*.txt
  or torchvision's Kitti/raw/training/image_2 + label_2 structure.

Large public datasets often require accepting licenses or using Kaggle/official download portals,
so this project documents expected folders instead of hiding downloads behind a brittle script.
"""


def main() -> None:
    print(DATASET_GUIDE.strip())


if __name__ == "__main__":
    main()

