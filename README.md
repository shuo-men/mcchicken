# McChicken
Generating summary statistics from broiler video feed for automated chicken welfare monitoring

*Brief breakdown of report:*
1) Chicken detection
   - Local thresholding
   - Mask R-CNN
   - YOLOv5
2) Metrics
   - Occupancy changes
   - Feeder utilization
   - Occupancy heatmaps
   - Network statistics

[Final report link](https://github.com/metalpole/mcchicken/blob/main/AudioT_V2_FinalReport.pdf)

## Training and detection with YOLOv5

`Code/yolov5/` is a copy of [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
at commit `886f1c03`, together with the training dataset (`yolov5-3/`, exported from
Roboflow) and the training runs of the original authors (`runs/train/`).
It replaces `yolov5.ipynb`, which only ran these commands on Google Colab.

YOLOv5 has its own (old) requirements, so use a separate environment:

```bash
cd Code/yolov5
uv venv .venv-yolov5
uv pip install --python .venv-yolov5 -r requirements.txt
```

Train (options as recorded in `runs/train/yolov5s_results/opt.yaml`):

```bash
python train.py --img 1952 --batch 8 --epochs 200 --data yolov5-3/data.yaml \
    --cfg ./models/custom_yolov5s.yaml --weights '' --name yolov5s_results --cache
```

Detect chickens in a video and save one label file per frame
(the input of `mcchicken.counting` and `mcchicken.network`):

```bash
python detect.py --weights runs/train/yolov5s_results/weights/best.pt \
    --img 1952 --conf 0.5 --source <video>.avi --save-txt
```

Labels are written to `runs/detect/exp*/labels/`.