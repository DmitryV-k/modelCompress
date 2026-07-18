import torch
from ultralytics import YOLO

# Load original
original = YOLO('yolov8n.pt')
orig_params = sum(p.numel() for p in original.model.parameters())
print(f"Original: {orig_params:,} params")

# Load compressed
compressed = YOLO('yolov8n.pt')
state_dict = torch.load('yolov8n_compressed_state_dict.pth', map_location='cpu', weights_only=True)
compressed.model.load_state_dict(state_dict, strict=False)
comp_params = sum(p.numel() for p in compressed.model.parameters())
print(f"Compressed: {comp_params:,} params")
print(f"Reduction: {(1 - comp_params / orig_params) * 100:.2f}%")
print(f"Ratio: {orig_params / comp_params:.2f}x")

# Test inference
dummy = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    orig_out = original.model(dummy)
    comp_out = compressed.model(dummy)

if isinstance(orig_out, (list, tuple)):
    orig_out = orig_out[0]
if isinstance(comp_out, (list, tuple)):
    comp_out = comp_out[0]

print(f"Original output shape: {orig_out.shape}")
print(f"Compressed output shape: {comp_out.shape}")
print(f"Shapes match: {orig_out.shape == comp_out.shape}")