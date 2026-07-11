import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.data import build_dataloader
from ultralytics.data.dataset import YOLODataset

from ultralytics.utils.loss import v8DetectionLoss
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
    dataset_dir = Path(Path.cwd()) / Path('datasets/coco128')
    yaml_path = dataset_dir / 'coco128.yaml'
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


# ---------- Helper to load dataset config ----------
def load_dataset_config(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    base_path = Path(data.get('path', Path(yaml_path).parent))
    # Convert relative paths to absolute
    for key in ['train', 'val', 'test']:
        if key in data and data[key]:
            # The YAML stores e.g. 'images/train2017' – combine with base_path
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
        rect=False,  # ← disable rectangular training
        imgsz=640  # ← force 640×640
    )
    dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    optimizer = torch.optim.AdamW(compressed_model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    original_model.eval()
    compressed_model.train()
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
            raise ValueError(f"Could not find tensor in dict: {output.keys()}")
        elif isinstance(output, (list, tuple)):
            return output[0]
        else:
            return output

    print(f"Distillation fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0

            with torch.no_grad():
                teacher_out = original_model(imgs)
            student_out = compressed_model(imgs)

            teacher_tensor = extract_preds(teacher_out)
            student_tensor = extract_preds(student_out)

            # Debug: print shapes for the first batch
            if epoch == 0 and total_loss == 0:
                print(f"Teacher shape: {teacher_tensor.shape}, Student shape: {student_tensor.shape}")

            loss = loss_fn(student_tensor, teacher_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")

    print("Distillation fine-tuning complete.\n")
    return compressed_model
def fine_tune_compressed_model_distill_wo_fix(
    compressed_model, original_model, data_yaml, epochs=5, lr=0.001, device='cpu'
):
    data_dict = load_dataset_config(data_yaml)
    dataset = YOLODataset(img_path=data_dict['train'], data=data_dict, task='detect', augment=False)
    dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    optimizer = torch.optim.AdamW(compressed_model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    original_model.eval()
    compressed_model.train()
    compressed_model.to(device)
    original_model.to(device)

    loss_fn = nn.MSELoss()

    # Helper to extract prediction tensor from model output
    def extract_preds(output):
        if isinstance(output, dict):
            # YOLO sometimes returns a dict with keys like 'det', 'one2one'
            # Take the first available detection tensor
            for key in ['det', 'one2one', 'preds', 'output']:
                if key in output:
                    return output[key]
            # Fallback: just take the first value that is a tensor
            for v in output.values():
                if isinstance(v, torch.Tensor):
                    return v
            raise ValueError(f"Could not find tensor in dict: {output.keys()}")
        elif isinstance(output, (list, tuple)):
            return output[0]   # usual case
        else:
            return output

    print(f"Distillation fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0

            with torch.no_grad():
                teacher_out = original_model(imgs)
            student_out = compressed_model(imgs)

            teacher_tensor = extract_preds(teacher_out)
            student_tensor = extract_preds(student_out)

            loss = loss_fn(student_tensor, teacher_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    print("Distillation fine-tuning complete.\n")
    return compressed_model
def fine_tune_compressed_model_distill_old(
    compressed_model, original_model, data_yaml, epochs=5, lr=0.001, device='cpu'
):
    """
    Fine-tune the compressed model by matching the original model's output (distillation).
    No detection loss or hyp needed – works directly on raw logits.
    """
    data_dict = load_dataset_config(data_yaml)
    dataset = YOLODataset(
        img_path=data_dict['train'], data=data_dict, task='detect', augment=False
    )
    dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    optimizer = torch.optim.AdamW(compressed_model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    original_model.eval()
    compressed_model.train()
    compressed_model.to(device)
    original_model.to(device)

    # Loss: mean squared error between raw logits
    loss_fn = nn.MSELoss()

    print(f"Distillation fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0

            # Get original model's predictions (teacher)
            with torch.no_grad():
                teacher_out = original_model(imgs)
            if isinstance(teacher_out, (list, tuple)):
                teacher_out = teacher_out[0]

            # Get compressed model's predictions (student)
            student_out = compressed_model(imgs)
            if isinstance(student_out, (list, tuple)):
                student_out = student_out[0]

            loss = loss_fn(student_out, teacher_out)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    print("Distillation fine-tuning complete.\n")
    return compressed_model

def fine_tune_compressed_model(model, data_yaml, epochs=5, lr=0.001, device='cpu'):
    data_dict = load_dataset_config(data_yaml)
    dataset = YOLODataset(img_path=data_dict['train'], data=data_dict, task='detect', augment=True)
    dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    import types
    from ultralytics.utils.loss import v8DetectionLoss

    default_hyp = types.SimpleNamespace(
        box=7.5, cls=0.5, dfl=1.5, cls_pw=1.0, kobj=1.0, label_smoothing=0.0
    )

    loss_fn = v8DetectionLoss(model)

    # ---- Monkey-patch: ensure loss_fn (and its assigner) always use the namespace ----
    def _patched_loss_call(self, preds, batch):
        # Force hyp to be the namespace right before computing loss
        if not isinstance(self.hyp, types.SimpleNamespace):
            self.hyp = types.SimpleNamespace(**self.hyp) if isinstance(self.hyp, dict) else self.hyp
        # Also fix the assigner if it has a separate hyp
        if hasattr(self, 'assigner') and hasattr(self.assigner, 'hyp'):
            if not isinstance(self.assigner.hyp, types.SimpleNamespace):
                self.assigner.hyp = types.SimpleNamespace(**self.assigner.hyp) if isinstance(self.assigner.hyp, dict) else self.assigner.hyp
        return self._original_call(preds, batch)

    loss_fn._original_call = loss_fn.__call__
    loss_fn.__call__ = _patched_loss_call.__get__(loss_fn, v8DetectionLoss)
    # ---------------------------------------------------------------------------------

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    model.to(device)

    print(f"Fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0
            targets = {
                'batch_idx': batch['batch_idx'].to(device),
                'cls': batch['cls'].to(device),
                'bboxes': batch['bboxes'].to(device),
            }

            preds = model(imgs)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]

            loss, loss_items = loss_fn(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    print("Fine-tuning complete.\n")
    return model
def fine_tune_compressed_model_old(model, data_yaml, epochs=5, lr=0.001, device='cpu'):
    # Load dataset configuration
    data_dict = load_dataset_config(data_yaml)
    if data_dict is None:
        raise FileNotFoundError(f"Could not load dataset from {data_yaml}")

    # Build training dataset: first argument must be img_path (the train images folder)
    dataset = YOLODataset(
        img_path=data_dict['train'],        # ← this was missing!
        data=data_dict,
        task='detect',
        augment=True
    )
    dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)

    # Loss function
    loss_fn = v8DetectionLoss(model)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    model.to(device)

    print(f"Fine-tuning on {len(dataset)} images for {epochs} epochs...\n")
    for epoch in range(epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            imgs = batch['img'].to(device).float() / 255.0
            targets = {
                'batch_idx': batch['batch_idx'].to(device),
                'cls': batch['cls'].to(device),
                'bboxes': batch['bboxes'].to(device),
            }

            preds = model(imgs)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]

            loss, loss_items = loss_fn(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    print("Fine-tuning complete.\n")
    return model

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
        # Debug: verify the loaded model's output shape
        dummy = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            out = compressed_model(dummy)
        print(f"Loaded compressed model output shape: {out[0].shape}")  # must be [1, 84, 8400]


        compressed_model.eval()

        compressed_model = disable_fuse_for_compressed(compressed_model)

        compressed_model.stride = original.model.stride
        compressed_model.names = original.model.names
        compressed_model.nc = original.model.nc
        compressed_model.yaml = original.model.yaml
        compressed_model.task = 'detect'

        # # Copy hyperparameters from the YOLO wrapper's args
        # import types
        # hyp_dict = {}
        # if hasattr(original, 'args') and original.args is not None:
        #     # Extract all public attributes safely
        #     for attr in dir(original.args):
        #         if not attr.startswith('_'):
        #             hyp_dict[attr] = getattr(original.args, attr)
        # # Fallback defaults (YOLOv8 defaults)
        # if not hyp_dict:
        #     hyp_dict = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}
        # compressed_model.hyp = types.SimpleNamespace(**hyp_dict)

        # Hyperparameters for v8DetectionLoss (YOLOv8 defaults)
        import types
        default_hyp = {
            'box': 7.5,  # box loss gain
            'cls': 0.5,  # cls loss gain
            'dfl': 1.5,  # dfl loss gain
            'cls_pw': 1.0,  # class positive weight
            'kobj': 1.0,  # objectness gain
            'label_smoothing': 0.0,
        }
        compressed_model.hyp = types.SimpleNamespace(**default_hyp)

        compressed = YOLO('yolov8n.pt')
        compressed.model = compressed_model
        comp_params = sum(p.numel() for p in compressed.model.parameters())
        print(f"Compressed model parameters: {comp_params:,}")

        dummy = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            _ = compressed.model(dummy)
        print("✅ Forward pass successful")

        # Diagnostic
        print("\n🔬 Inspecting raw output on a sample image...")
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
            print(f"Original output shape: {o.shape}, min/max: {o.min().item():.4f}/{o.max().item():.4f}")
            if o.shape[1] == 84:
                scores = o[0, 4:, :].max(dim=0)[0]
                print(f"Original anchors with score>0.25: {(scores>0.25).sum().item()} / {scores.numel()}")

        if isinstance(comp_out, (list, tuple)):
            c = comp_out[0]
            print(f"Compressed output shape: {c.shape}, min/max: {c.min().item():.4f}/{c.max().item():.4f}")
            if c.shape[1] == 84:
                scores_c = c[0, 4:, :].max(dim=0)[0]
                print(f"Compressed anchors with score>0.25: {(scores_c>0.25).sum().item()} / {scores_c.numel()}")
        else:
            print("Compressed output type:", type(comp_out))

        # Fine-tune the compressed model
        print("\n🔧 Fine‑tuning compressed model for 5 epochs (custom loop)...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        #fine_tune_compressed_model(compressed_model, yaml_path, epochs=5, lr=0.001, device=device)

        fine_tune_compressed_model_distill(
            compressed_model, original.model, yaml_path, epochs=5, lr=0.001, device=device
        )

        torch.save(compressed_model, 'yolov8n_compressed_finetuned.pth')
        print("💾 Fine‑tuned model saved as yolov8n_compressed_finetuned.pth")

        print("\n📊 Evaluating fine‑tuned model...")
        comp_results = compressed.val(data=yaml_path)

    except FileNotFoundError:
        print("❌ Compressed model file not found!")
        return
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    print(f"\n📊 Detection Accuracy (mAP):")
    print(f"   Original mAP50-95:  {orig_results.box.map:.4f}")
    print(f"   Compressed mAP50-95: {comp_results.box.map:.4f}")
    print(f"   Absolute difference:  {orig_results.box.map - comp_results.box.map:.4f}")
    print(f"   Retention rate:      {(comp_results.box.map / orig_results.box.map) * 100:.1f}%")

    print(f"\n   Original mAP50:     {orig_results.box.map50:.4f}")
    print(f"   Compressed mAP50:    {comp_results.box.map50:.4f}")
    print(f"   Absolute difference:  {orig_results.box.map50 - comp_results.box.map50:.4f}")

    print(f"\n🎯 Precision/Recall:")
    print(f"   Original:   P={orig_results.box.mp:.4f}, R={orig_results.box.mr:.4f}")
    print(f"   Compressed: P={comp_results.box.mp:.4f}, R={comp_results.box.mr:.4f}")

    print(f"\n💾 Model Size:")
    print(f"   Original parameters:   {orig_params:,}")
    print(f"   Compressed parameters: {comp_params:,}")
    print(f"   Compression ratio:     {orig_params / comp_params:.2f}x")
    print(f"   Size reduction:        {(1 - comp_params / orig_params) * 100:.1f}%")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    compare_models()