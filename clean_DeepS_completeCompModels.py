import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.data import build_dataloader
from ultralytics.data.dataset import YOLODataset
from pathlib import Path
import yaml
import numpy as np
from PIL import Image
from ultralytics.data.augment import LetterBox
from tqdm import tqdm


def disable_fuse_for_compressed(model):
    def no_fuse(verbose=False):
        return model
    model.fuse = no_fuse
    return model


def create_coco128_yaml():
    yaml_path = Path('datasets/coco128/coco128.yaml')
    if not yaml_path.exists():
        yaml_content = {
            'path': str(Path('datasets/coco128').absolute()),
            'train': 'images/train2017',
            'val': 'images/train2017',
            'test': '',
            'names': {
                0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
                5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
                10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
                14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
                20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
                25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
                30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
                34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard',
                37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass',
                41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
                46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
                51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
                56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
                60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
                65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
                69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
                74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
                78: 'hair drier', 79: 'toothbrush'
            }
        }
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
        print(f"✅ Created {yaml_path}")
    return str(yaml_path)


def load_dataset_config(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    base_path = Path(data.get('path', Path(yaml_path).parent))
    for key in ['train', 'val', 'test']:
        if key in data and data[key]:
            data[key] = str(base_path / data[key])
    data['path'] = str(base_path)
    if 'names' in data:
        data['nc'] = len(data['names'])
    return data


def fine_tune_compressed_model_distill(
    compressed_model, original_model, data_yaml, epochs=5, lr=0.001, device='cpu'
):
    data_dict = load_dataset_config(data_yaml)
    dataset = YOLODataset(
        img_path=data_dict['train'],
        data=data_dict,
        task='detect',
        augment=False,
        rect=False,
        imgsz=640
    )
    dataloader = build_dataloader(dataset, batch=1, workers=4, shuffle=True)  # batch=1

    optimizer = torch.optim.AdamW(compressed_model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    original_model.eval()
    compressed_model.eval()  # ← Use eval mode to freeze BatchNorm
    compressed_model.to(device)
    original_model.to(device)

    loss_fn = nn.MSELoss()

    def extract_preds(output):
        if isinstance(output, dict):
            for key in ['det', 'one2one', 'preds', 'output']:
                if key in output:
                    return output[key]
            for v in output.values():
                if isinstance(v, torch.Tensor):
                    return v
        elif isinstance(output, (list, tuple)):
            return output[0]
        return output

    print(f"Distillation fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0

            with torch.no_grad():
                teacher_out = original_model(imgs)
            student_out = compressed_model(imgs)

            teacher_tensor = extract_preds(teacher_out)
            student_tensor = extract_preds(student_out)

            if teacher_tensor.shape != student_tensor.shape:
                print(f"Skip batch: teacher {teacher_tensor.shape}, student {student_tensor.shape}")
                continue

            loss = loss_fn(student_tensor, teacher_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    print("Distillation fine-tuning complete.\n")
    return compressed_model

def compare_models():
    yaml_path = create_coco128_yaml()

    print("=" * 60)
    print("ORIGINAL MODEL EVALUATION")
    print("=" * 60)
    original = YOLO('yolov8n.pt')
    orig_params = sum(p.numel() for p in original.model.parameters())
    print(f"Original model parameters: {orig_params:,}")
    orig_results = original.val(data=yaml_path)

    print("\n" + "=" * 60)
    print("COMPRESSED MODEL EVALUATION")
    print("=" * 60)

    try:
        print("Loading compressed model...")
        compressed_model = torch.load('yolov8n_compressed_full_model.pth', weights_only=False)
        compressed_model.eval()

        # Verify loaded model shape
        dummy = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            out = compressed_model(dummy)
        print(f"Loaded compressed model output shape: {out[0].shape}")

        compressed_model = disable_fuse_for_compressed(compressed_model)

        # Copy metadata (NOT yaml)
        compressed_model.stride = original.model.stride
        compressed_model.names = original.model.names
        compressed_model.nc = original.model.nc
        compressed_model.task = 'detect'

        compressed = YOLO('yolov8n.pt')
        compressed.model = compressed_model
        comp_params = sum(p.numel() for p in compressed.model.parameters())
        print(f"Compressed model parameters: {comp_params:,}")

        # Forward pass test
        with torch.no_grad():
            _ = compressed.model(dummy)
        print("✅ Forward pass successful")

        # Diagnostic on sample image
        print("\n🔬 Inspecting raw output...")
        img_path = list(Path('datasets/coco128/images/train2017').glob('*.jpg'))[0]
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
        transform = LetterBox(new_shape=(640, 640), auto=False, stride=32)
        img_pp = transform(image=img_np)
        im = torch.from_numpy(img_pp).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        with torch.no_grad():
            orig_out = original.model(im)
            comp_out = compressed.model(im)

        if isinstance(orig_out, (list, tuple)):
            o = orig_out[0]
            print(f"Original output: shape={o.shape}, min={o.min().item():.4f}, max={o.max().item():.4f}")
            if o.shape[1] == 84:
                scores = o[0, 4:, :].max(dim=0)[0]
                print(f"Anchors with score>0.25: {(scores>0.25).sum().item()} / {scores.numel()}")

        if isinstance(comp_out, (list, tuple)):
            c = comp_out[0]
            print(f"Compressed output: shape={c.shape}, min={c.min().item():.4f}, max={c.max().item():.4f}")
            if c.shape[1] == 84:
                scores_c = c[0, 4:, :].max(dim=0)[0]
                print(f"Anchors with score>0.25: {(scores_c>0.25).sum().item()} / {scores_c.numel()}")

        # Fine-tune
        print("\n🔧 Fine‑tuning for 5 epochs...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        fine_tune_compressed_model_distill(
            compressed_model, original.model, yaml_path, epochs=5, lr=0.001, device=device
        )
        # ✅ INSERT THE QUICK TEST HERE - after fine-tuning, before saving
        print("\n🧪 Quick test: checking if model detects objects...")
        compressed.model = compressed_model  # Use the in-memory fine-tuned model
        compressed.model = disable_fuse_for_compressed(compressed.model)

        test_img = 'datasets/coco128/images/train2017/000000000009.jpg'
        results = compressed(test_img)
        num_detections = len(results[0].boxes) if results[0].boxes else 0
        print(f"Detections on test image: {num_detections}")

        if num_detections > 0:
            print("✅ Model is detecting objects! Proceeding to save and evaluate...")
        else:
            print("⚠️ No detections yet - may need more fine-tuning epochs")
            return

        # ✅ Quick test passed, now evaluate
        print("\n📊 Evaluating fine‑tuned model...")

        # Use the in-memory model (already fine-tuned and working)
        compressed.model = compressed_model
        compressed.model = disable_fuse_for_compressed(compressed.model)
        compressed.model.stride = original.model.stride
        compressed.model.names = original.model.names
        compressed.model.nc = original.model.nc
        compressed.model.task = 'detect'
        compressed.model.eval()

        comp_results = compressed.val(data=yaml_path)

        # Save after successful evaluation
        #torch.save(compressed_model.state_dict(), 'yolov8n_compressed_finetuned.pth')
        #print("💾 Fine‑tuned model saved as yolov8n_compressed_finetuned.pth")

        # Remove local function before saving
        if hasattr(compressed_model, 'fuse'):
            delattr(compressed_model, 'fuse')

        # Save the fine-tuned model
        torch.save(compressed_model.state_dict(), 'yolov8n_compressed_finetuned.pth')
        print("💾 Fine‑tuned model saved as yolov8n_compressed_finetuned.pth")

        # # Re-apply fuse override for evaluation
        # compressed_model = disable_fuse_for_compressed(compressed_model)
        # compressed.model = compressed_model
        #
        # print("\n📊 Evaluating fine‑tuned model...")
        # comp_results = compressed.val(data=yaml_path)


    except FileNotFoundError:
        print("❌ Compressed model file not found!")
        return
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return

    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\n📊 mAP50-95: Original={orig_results.box.map:.4f}, Compressed={comp_results.box.map:.4f}")
    print(f"   Retention: {(comp_results.box.map/orig_results.box.map)*100:.1f}%")
    print(f"\n💾 Params: Original={orig_params:,}, Compressed={comp_params:,}")
    print(f"   Ratio: {orig_params/comp_params:.2f}x")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    compare_models()