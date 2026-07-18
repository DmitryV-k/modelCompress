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
import warnings

warnings.filterwarnings("ignore")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def setup_dataset():
    """Setup COCO128 dataset properly"""
    data_yaml = Path('datasets/coco128/coco128.yaml')

    if not data_yaml.exists():
        print("📦 Downloading COCO128 dataset...")
        from ultralytics.utils.downloads import download
        download('https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip',
                 dir='datasets/')

        dataset_path = Path('datasets/coco128')
        yaml_content = {
            'path': str(dataset_path.absolute()),
            'train': 'images/train2017',
            'val': 'images/train2017',
            'test': '',
            'nc': 80,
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
        with open(data_yaml, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
        print(f"✅ Created {data_yaml}")

    return str(data_yaml)


def load_compressed_model():
    """Load the compressed model"""

    if Path('yolov8n_compressed_full_model.pth').exists():
        try:
            print("📂 Loading full compressed model...")

            # Load the entire model object
            compressed_model = torch.load('yolov8n_compressed_full_model.pth',
                                          map_location='cpu', weights_only=False)

            # Create YOLO wrapper
            model = YOLO('yolov8n.pt')

            # Replace the model with our compressed version
            model.model = compressed_model

            # Override fuse method to prevent fusing
            def no_fuse(verbose=False):
                return model.model

            model.model.fuse = no_fuse

            # Verify parameter count
            comp_params = sum(p.numel() for p in model.model.parameters())
            print(f"✅ Loaded compressed model from full_model")
            print(f"   Parameters: {comp_params:,}")

            if comp_params < 3157200:
                print(f"   ✅ Compression confirmed! Reduction: {(1 - comp_params / 3157200) * 100:.2f}%")
            else:
                print(f"   ⚠️ WARNING: Model doesn't appear to be compressed!")

            return model
        except Exception as e:
            print(f"❌ Could not load full model: {e}")
            import traceback
            traceback.print_exc()

    raise FileNotFoundError("❌ No compressed model found!")


def extract_preds(output):
    """Extract predictions from YOLO output"""
    if isinstance(output, (list, tuple)):
        if len(output) > 0 and hasattr(output[0], 'shape'):
            return output[0]
    elif isinstance(output, dict):
        for key in ['det', 'one2one', 'preds', 'output']:
            if key in output:
                return output[key]
        for v in output.values():
            if isinstance(v, torch.Tensor):
                return v
    return output


def fine_tune_compressed_model(
        compressed_model,
        original_model,
        data_yaml,
        epochs=10,
        lr=0.0001,
        batch_size=8,
        device='cpu'
):
    """
    Fine-tune the compressed model to recover performance
    Uses distillation from the original model
    """

    print("\n" + "=" * 60)
    print("FINE-TUNING COMPRESSED MODEL")
    print("=" * 60)

    # Load dataset
    data_dict = yaml.safe_load(open(data_yaml, 'r'))
    base_path = Path(data_dict.get('path', Path(data_yaml).parent))
    data_dict['train'] = str(base_path / data_dict['train'])

    # Create dataset with augmentation
    dataset = YOLODataset(
        img_path=data_dict['train'],
        data=data_dict,
        task='detect',
        augment=True,
        rect=False,
        imgsz=640
    )

    dataloader = build_dataloader(
        dataset,
        batch=batch_size,
        workers=4,
        shuffle=True
    )

    # Optimizer with lower learning rate for fine-tuning
    optimizer = torch.optim.AdamW(compressed_model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Move models to device
    original_model.eval()
    compressed_model.train()
    compressed_model.to(device)
    original_model.to(device)

    # Loss functions
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()

    print(f"Fine-tuning on {len(dataset)} images for {epochs} epochs...")
    print(f"Batch size: {batch_size}, Learning rate: {lr}")

    best_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0

            # Teacher forward pass (no grad)
            with torch.no_grad():
                teacher_out = original_model(imgs)
                teacher_tensor = extract_preds(teacher_out)

            # Student forward pass
            student_out = compressed_model(imgs)
            student_tensor = extract_preds(student_out)

            # Skip if shapes don't match
            if teacher_tensor.shape != student_tensor.shape:
                print(f"Shape mismatch: teacher {teacher_tensor.shape}, student {student_tensor.shape}")
                continue

            # Combined loss: Distillation + L1
            temp = 2.0
            loss_distill = mse_loss(student_tensor / temp, teacher_tensor / temp) * (temp ** 2)
            loss_l1 = l1_loss(student_tensor, teacher_tensor)

            # Weighted combination
            alpha = 0.7  # Distillation weight
            loss = alpha * loss_distill + (1 - alpha) * loss_l1

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping to prevent instability
            torch.nn.utils.clip_grad_norm_(compressed_model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(compressed_model.state_dict(), 'yolov8n_compressed_best.pth')
            print(f"   💾 Best model saved (loss: {best_loss:.4f})")

        # Save checkpoint every 2 epochs
        if (epoch + 1) % 2 == 0:
            torch.save(compressed_model.state_dict(), f'yolov8n_compressed_epoch_{epoch + 1}.pth')

    print("\n✅ Fine-tuning complete!")
    print(f"   Best loss: {best_loss:.4f}")

    return compressed_model


def manual_inference(model, image_path, device='cpu', imgsz=640):
    """Run manual inference on a single image"""
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)

    # Resize with LetterBox
    transform = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=32)
    img_pp = transform(image=img_np)

    # Convert to tensor
    img_tensor = torch.from_numpy(img_pp).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    img_tensor = img_tensor.to(device)

    # Run inference
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)

    return output, img_tensor


def decode_detections(output, conf_threshold=0.25, iou_threshold=0.45):
    """Decode YOLO output to boxes"""
    if isinstance(output, (list, tuple)):
        output = output[0]

    # Get predictions
    preds = output.squeeze(0)  # [84, 8400]

    # Split into boxes and class scores
    boxes = preds[:4, :]  # [4, 8400]
    scores = preds[4:, :]  # [80, 8400]

    # Get max class scores
    max_scores, class_ids = scores.max(dim=0)  # [8400]

    # Filter by confidence threshold
    keep = max_scores > conf_threshold
    if not keep.any():
        return torch.zeros((0, 6))

    boxes = boxes[:, keep]
    max_scores = max_scores[keep]
    class_ids = class_ids[keep]

    # Convert boxes from center format to xyxy
    x_center = boxes[0]
    y_center = boxes[1]
    width = boxes[2]
    height = boxes[3]

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    # Stack results
    detections = torch.stack([x1, y1, x2, y2, max_scores, class_ids.float()], dim=1)

    # Apply NMS
    if len(detections) > 0:
        from torchvision.ops import nms
        keep = nms(detections[:, :4], detections[:, 4], iou_threshold)
        detections = detections[keep]

    return detections


# ============================================================================
# MAIN COMPARISON FUNCTION
# ============================================================================

def compare_models():
    """Compare original and compressed models"""
    data_yaml = setup_dataset()

    print("=" * 60)
    print("ORIGINAL MODEL EVALUATION")
    print("=" * 60)
    original = YOLO('yolov8n.pt')
    orig_params = sum(p.numel() for p in original.model.parameters())
    print(f"Original model parameters: {orig_params:,}")
    orig_results = original.val(data=data_yaml)

    print("\n" + "=" * 60)
    print("COMPRESSED MODEL LOADING AND EVALUATION")
    print("=" * 60)

    try:
        # Load compressed model
        compressed = load_compressed_model()

        # Get parameters
        comp_params = sum(p.numel() for p in compressed.model.parameters())
        print(f"\n📊 Parameter Comparison:")
        print(f"   Original: {orig_params:,}")
        print(f"   Compressed: {comp_params:,}")
        print(f"   Compression Ratio: {orig_params / comp_params:.2f}x")
        print(f"   Reduction: {(1 - comp_params / orig_params) * 100:.2f}%")

        # Check if compression actually worked
        if comp_params >= orig_params * 0.99:
            print("\n❌ ERROR: Model is NOT compressed!")
            return

        # Device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cpu':
            print("\n⚠️ Running on CPU - will be slower")

        compressed.to(device)
        compressed.model.to(device)

        # Test forward pass
        dummy = torch.randn(1, 3, 640, 640).to(device)
        with torch.no_grad():
            out = compressed.model(dummy)
        print("✅ Forward pass successful")

        # Evaluate before fine-tuning
        print("\n📊 Evaluating compressed model BEFORE fine-tuning...")
        try:
            # Override fuse
            def no_fuse(verbose=False):
                return compressed.model

            compressed.model.fuse = no_fuse

            pre_comp_results = compressed.val(data=data_yaml)
            print(f"   mAP50-95: {pre_comp_results.box.map:.4f}")
        except Exception as e:
            print(f"   ⚠️ Validation failed: {e}")
            pre_comp_results = None

        # Check if fine-tuning is needed
        if pre_comp_results and pre_comp_results.box.map < 0.1:
            print(f"\n⚠️ Compressed model mAP ({pre_comp_results.box.map:.4f}) is very low!")
            print("   This is expected - SVD compression destroys accuracy without fine-tuning.")
            print("   Starting fine-tuning to recover performance...")

            # Fine-tune the compressed model
            fine_tuned_model = fine_tune_compressed_model(
                compressed.model,
                original.model,
                data_yaml,
                epochs=10,  # More epochs for better recovery
                lr=0.0001,
                batch_size=8,
                device=device
            )

            # Update compressed model with fine-tuned weights
            compressed.model = fine_tuned_model

            # Save fine-tuned model
            torch.save(compressed.model.state_dict(), 'yolov8n_compressed_finetuned.pth')
            print("💾 Fine-tuned model saved as yolov8n_compressed_finetuned.pth")

            # Evaluate after fine-tuning
            print("\n📊 Evaluating FINE-TUNED model...")

            def no_fuse(verbose=False):
                return compressed.model

            compressed.model.fuse = no_fuse

            comp_results = compressed.val(data=data_yaml)
            print(f"   mAP50-95: {comp_results.box.map:.4f}")

            # Quick test on sample image
            print("\n🧪 Testing fine-tuned model on sample image...")
            test_img = 'datasets/coco128/images/train2017/000000000009.jpg'
            if Path(test_img).exists():
                try:
                    output, _ = manual_inference(compressed.model, test_img, device)
                    detections = decode_detections(output, conf_threshold=0.25)
                    num_detections = len(detections)
                    print(f"   Detections: {num_detections}")
                    if num_detections > 0:
                        print("   ✅ Model is detecting objects after fine-tuning!")
                        for i in range(min(3, num_detections)):
                            cls_id = int(detections[i, 5].item())
                            conf = detections[i, 4].item()
                            if hasattr(compressed.model, 'names'):
                                cls_name = compressed.model.names.get(cls_id, f"class_{cls_id}")
                            else:
                                cls_name = f"class_{cls_id}"
                            print(f"      - {cls_name}: {conf:.3f}")
                except Exception as e:
                    print(f"   ⚠️ Test failed: {e}")
        else:
            comp_results = pre_comp_results
            print("\n✅ Compressed model performance is acceptable!")

        # Final summary
        print("\n" + "=" * 60)
        print("FINAL COMPARISON SUMMARY")
        print("=" * 60)
        print(f"\n📊 mAP50-95:")
        print(f"   Original: {orig_results.box.map:.4f}")
        if pre_comp_results:
            print(f"   Compressed (before fine-tune): {pre_comp_results.box.map:.4f}")
        if comp_results:
            print(f"   Compressed (after fine-tune): {comp_results.box.map:.4f}")
            retention = (comp_results.box.map / orig_results.box.map) * 100
            print(f"   Performance Retention: {retention:.1f}%")

        print(f"\n💾 Model Parameters:")
        print(f"   Original: {orig_params:,}")
        print(f"   Compressed: {comp_params:,}")
        print(f"   Ratio: {orig_params / comp_params:.2f}x")
        print(f"   Reduction: {(1 - comp_params / orig_params) * 100:.2f}%")

        # Quality assessment
        if comp_results and orig_results.box.map > 0:
            retention = (comp_results.box.map / orig_results.box.map) * 100
            reduction = (1 - comp_params / orig_params) * 100

            print(f"\n🎯 Quality Assessment:")
            if reduction > 20:
                if retention > 85:
                    print("   ✅ Excellent! Great compression with minimal performance loss.")
                elif retention > 70:
                    print("   ✅ Good compression with acceptable performance loss.")
                elif retention > 50:
                    print("   ⚠️ Moderate performance loss. Consider more fine-tuning epochs.")
                else:
                    print("   ❌ Significant performance loss. Try lower compression or more fine-tuning.")
            else:
                print(f"   ℹ️ Low compression ratio ({reduction:.1f}%). Consider lower energy_threshold.")

        print("\n" + "=" * 60)

        # Save compression summary
        info = {
            'original_params': orig_params,
            'compressed_params': comp_params,
            'compression_ratio': orig_params / comp_params,
            'reduction_percent': (1 - comp_params / orig_params) * 100,
            'original_map': orig_results.box.map if hasattr(orig_results, 'box') else None,
        }
        if pre_comp_results:
            info['pre_finetune_map'] = pre_comp_results.box.map
        if comp_results:
            info['post_finetune_map'] = comp_results.box.map
            info['retention'] = (comp_results.box.map / orig_results.box.map) * 100

        with open('compression_summary.yaml', 'w') as f:
            yaml.dump(info, f, default_flow_style=False)
        print("💾 Compression summary saved to compression_summary.yaml")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    compare_models()