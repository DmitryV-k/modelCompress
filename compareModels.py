from ultralytics import YOLO
import torch


def compare_models():
    """
    Compare original and compressed models on COCO128
    """
    # 1. Original model
    print("=" * 50)
    print("ORIGINAL MODEL")
    print("=" * 50)
    original = YOLO('yolov8n.pt')
    orig_results = original.val(data='datasets/coco128/coco128.yaml')

    # 2. Compressed model
    print("\n" + "=" * 50)
    print("COMPRESSED MODEL")
    print("=" * 50)

    # Load compressed model
    compressed_model = torch.load('yolov8n_compressed_full_model.pth',  weights_only=False)
    compressed_model.eval()

    compressed = YOLO('yolov8n.pt')
    #compressed.model.load_state_dict(
    #    torch.load('yolov8n_compressed_backbone.pth'))
    compressed.model = compressed_model  # Replace with compressed model

    #Now     evaluate
    results = compressed.val(data='datasets/coco128/coco128.yaml')


    comp_results = compressed.val(data='datasets/coco128/coco128.yaml')

    # 3. Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    print(f"\n📊 Detection Accuracy:")
    print(f"   Original mAP50-95:  {orig_results.box.map:.4f}")
    print(f"   Compressed mAP50-95: {comp_results.box.map:.4f}")
    print(f"   mAP Drop:           {orig_results.box.map - comp_results.box.map:.4f}")
    print(f"   Retention:          {(comp_results.box.map / orig_results.box.map) * 100:.1f}%")

    print(f"\n🎯 Precision/Recall:")
    print(f"   Original - P: {orig_results.box.p[0]:.4f}, R: {orig_results.box.r[0]:.4f}")
    print(f"   Compressed - P: {comp_results.box.p[0]:.4f}, R: {comp_results.box.r[0]:.4f}")

    # Model size
    orig_params = sum(p.numel() for p in original.model.parameters())
    comp_params = sum(p.numel() for p in compressed.model.parameters())
    print(f"\n💾 Model Size:")
    print(f"   Original:   {orig_params:,} params")
    print(f"   Compressed: {comp_params:,} params")
    print(f"   Ratio:      {orig_params / comp_params:.2f}x")


compare_models()