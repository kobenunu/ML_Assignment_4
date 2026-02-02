# Project Instructions

## VGG-19 Training
* For VGG_19 training: run `train_vgg.py`

```bash
python train_vgg.py
```

## YOLOv5 Setup and Training
* Run git clone to get the yolo code:

```bash
git clone https://github.com/ultralytics/yolov5
```

* For yolo training, download the dataset (https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz) and run `prepare_data_yolo.py` for the data preparation:

```bash
python prepare_data_yolo.py
```

* When it's done, run `yolo.py`:

```bash
python yolo.py
```
