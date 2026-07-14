import torch
import torch.nn as nn
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
pytorch_model = model.model

for name, module in pytorch_model.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        parts = name.split('.')
        if len(parts) >= 2 and parts[0] == 'model' and parts[1].isdigit():
            layer_idx = int(parts[1])
            print(f"Index {layer_idx:3d} → {name:45s}  shape={module.weight.shape}")