import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import time


class YOLOEvaluator:
    """
    Comprehensive evaluator for comparing original and compressed YOLO models
    """

    def __init__(self, original_model_path='yolov8n.pt',
                 compressed_model_path='yolov8n_compressed_backbone.pth',
                 energy_threshold=0.95):
        """
        Initialize evaluator with both models
        """
        # Load original model
        self.original_model = YOLO(original_model_path)

        # Load compressed model (need to load architecture then weights)
        self.compressed_model = YOLO(original_model_path)  # Start with same architecture
        self.compressed_model.model.load_state_dict(
            torch.load(compressed_model_path)
        )

        self.energy_threshold = energy_threshold

    def evaluate_on_test_images(self, test_images_dir: str,
                                conf_threshold: float = 0.25,
                                iou_threshold: float = 0.45) -> Dict:
        """
        Evaluate both models on a directory of test images

        Args:
            test_images_dir: Path to directory containing test images
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS

        Returns:
            Dictionary with evaluation metrics
        """
        test_images = list(Path(test_images_dir).glob('*.jpg')) + \
                      list(Path(test_images_dir).glob('*.png')) + \
                      list(Path(test_images_dir).glob('*.jpeg'))

        if not test_images:
            print(f"No images found in {test_images_dir}")
            return {}

        print(f"Found {len(test_images)} test images")

        results = {
            'original': {'detections': [], 'times': [], 'confidences': []},
            'compressed': {'detections': [], 'times': [], 'confidences': []}
        }

        # Test each image
        for img_path in tqdm(test_images, desc="Evaluating"):
            img_path = str(img_path)

            # Test original model
            t_start = time.time()
            orig_result = self.original_model(img_path,
                                              conf=conf_threshold,
                                              iou=iou_threshold,
                                              verbose=False)
            t_orig = time.time() - t_start

            # Test compressed model
            t_start = time.time()
            comp_result = self.compressed_model(img_path,
                                                conf=conf_threshold,
                                                iou=iou_threshold,
                                                verbose=False)
            t_comp = time.time() - t_start

            # Store results
            results['original']['detections'].append(
                len(orig_result[0].boxes) if orig_result[0].boxes else 0
            )
            results['original']['times'].append(t_orig)

            if orig_result[0].boxes:
                results['original']['confidences'].extend(
                    orig_result[0].boxes.conf.cpu().numpy().tolist()
                )

            results['compressed']['detections'].append(
                len(comp_result[0].boxes) if comp_result[0].boxes else 0
            )
            results['compressed']['times'].append(t_comp)

            if comp_result[0].boxes:
                results['compressed']['confidences'].extend(
                    comp_result[0].boxes.conf.cpu().numpy().tolist()
                )

        return results

    def evaluate_on_coco_val(self, data_yaml='coco128.yaml') -> Dict:
        """
        Evaluate on COCO validation set (if available)

        Args:
            data_yaml: Path to dataset YAML file

        Returns:
            Dictionary with mAP and other metrics
        """
        print("Evaluating original model...")
        orig_metrics = self.original_model.val(data=data_yaml, verbose=False)

        print("Evaluating compressed model...")
        comp_metrics = self.compressed_model.val(data=data_yaml, verbose=False)

        return {
            'original': orig_metrics,
            'compressed': comp_metrics
        }

    def analyze_results(self, results: Dict) -> Dict:
        """
        Analyze and compare evaluation results

        Args:
            results: Results from evaluate_on_test_images()

        Returns:
            Dictionary with analysis metrics
        """
        analysis = {}

        # Detection count comparison
        orig_dets = np.mean(results['original']['detections'])
        comp_dets = np.mean(results['compressed']['detections'])
        analysis['avg_detections_original'] = orig_dets
        analysis['avg_detections_compressed'] = comp_dets
        analysis['detection_retention'] = (comp_dets / orig_dets * 100) if orig_dets > 0 else 0

        # Speed comparison
        orig_time = np.mean(results['original']['times'])
        comp_time = np.mean(results['compressed']['times'])
        analysis['avg_time_original'] = orig_time * 1000  # Convert to ms
        analysis['avg_time_compressed'] = comp_time * 1000
        analysis['speedup'] = orig_time / comp_time if comp_time > 0 else 0

        # Confidence score analysis
        if results['original']['confidences']:
            orig_conf = np.mean(results['original']['confidences'])
            comp_conf = np.mean(results['compressed']['confidences'])
            analysis['avg_confidence_original'] = orig_conf
            analysis['avg_confidence_compressed'] = comp_conf
            analysis['confidence_drop'] = orig_conf - comp_conf

        # Detection agreement (how often both detect same number)
        same_count = sum(1 for o, c in zip(results['original']['detections'],
                                           results['compressed']['detections'])
                         if o == c)
        analysis['detection_agreement'] = (same_count / len(results['original']['detections']) * 100)

        return analysis

    def visualize_comparison(self, test_image_path: str,
                             save_path: str = 'comparison.png'):
        """
        Visualize detections from both models on a single image

        Args:
            test_image_path: Path to test image
            save_path: Path to save comparison image
        """
        # Get predictions
        orig_result = self.original_model(test_image_path, verbose=False)
        comp_result = self.compressed_model(test_image_path, verbose=False)

        # Create side-by-side comparison
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))

        # Plot original model results
        orig_img = orig_result[0].plot()
        axes[0].imshow(orig_img)
        axes[0].set_title('Original YOLOv8n', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # Plot compressed model results
        comp_img = comp_result[0].plot()
        axes[1].imshow(comp_img)
        axes[1].set_title(f'Compressed (threshold={self.energy_threshold})',
                          fontsize=14, fontweight='bold')
        axes[1].axis('off')

        plt.suptitle('Model Comparison: Original vs Compressed', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"Comparison saved to {save_path}")

    def print_report(self, analysis: Dict, results: Dict):
        """
        Print comprehensive evaluation report
        """
        print("\n" + "=" * 60)
        print("YOLO MODEL COMPRESSION EVALUATION REPORT")
        print("=" * 60)

        print(f"\nCompression Settings:")
        print(f"  Energy threshold: {self.energy_threshold}")
        print(f"  Test images: {len(results['original']['detections'])}")

        print(f"\n📊 Detection Performance:")
        print(f"  Original avg detections:  {analysis['avg_detections_original']:.2f}")
        print(f"  Compressed avg detections: {analysis['avg_detections_compressed']:.2f}")
        print(f"  Detection retention:      {analysis['detection_retention']:.1f}%")
        print(f"  Detection agreement:      {analysis['detection_agreement']:.1f}%")

        print(f"\n⚡ Speed Performance:")
        print(f"  Original avg time:   {analysis['avg_time_original']:.1f} ms")
        print(f"  Compressed avg time: {analysis['avg_time_compressed']:.1f} ms")
        print(f"  Speedup:             {analysis['speedup']:.2f}x")

        if 'avg_confidence_original' in analysis:
            print(f"\n🎯 Confidence Scores:")
            print(f"  Original avg:   {analysis['avg_confidence_original']:.3f}")
            print(f"  Compressed avg: {analysis['avg_confidence_compressed']:.3f}")
            print(f"  Confidence drop: {analysis['confidence_drop']:.3f}")

        # Model size comparison
        orig_params = sum(p.numel() for p in self.original_model.model.parameters())
        comp_params = sum(p.numel() for p in self.compressed_model.model.parameters())

        print(f"\n💾 Model Size:")
        print(f"  Original parameters:   {orig_params:,}")
        print(f"  Compressed parameters: {comp_params:,}")
        print(f"  Compression ratio:     {orig_params / comp_params:.2f}x")
        print(f"  Size reduction:        {(1 - comp_params / orig_params) * 100:.1f}%")

        print("\n" + "=" * 60)


# ========== MAIN EVALUATION SCRIPT ==========

def run_comprehensive_evaluation(test_images_dir: str = 'test_images'):
    """
    Run comprehensive evaluation comparing original and compressed models

    Args:
        test_images_dir: Directory containing test images
    """
    # Create evaluator
    evaluator = YOLOEvaluator(
        original_model_path='yolov8n.pt',
        compressed_model_path='yolov8n_compressed_backbone.pth',
        energy_threshold=0.95  # Adjust based on your compression
    )

    # 1. Evaluate on test images
    print("\n🔍 Running inference on test images...")
    results = evaluator.evaluate_on_test_images(test_images_dir)

    if results:
        # 2. Analyze results
        analysis = evaluator.analyze_results(results)

        # 3. Print comprehensive report
        evaluator.print_report(analysis, results)

        # 4. Visualize one example (if images exist)
        test_images = list(Path(test_images_dir).glob('*.jpg'))
        if test_images:
            print("\n📸 Generating visual comparison...")
            evaluator.visualize_comparison(str(test_images[0]))

        return results, analysis
    else:
        print("No test images found. Please provide a directory with test images.")
        return None, None


# ========== QUICK TEST ON SINGLE IMAGE ==========

def quick_test_single_image(image_path: str,
                            original_model_path='yolov8n.pt',
                            compressed_model_path='yolov8n_compressed_backbone.pth'):
    """
    Quick test on a single image
    """
    print(f"Testing on: {image_path}\n")

    # Load models
    original = YOLO(original_model_path)
    compressed = YOLO(original_model_path)
    compressed.model.load_state_dict(torch.load(compressed_model_path))

    # Run inference
    print("Original model inference:")
    t1 = time.time()
    result_orig = original(image_path, verbose=True)
    t_orig = time.time() - t1

    print(f"\nCompressed model inference:")
    t1 = time.time()
    result_comp = compressed(image_path, verbose=True)
    t_comp = time.time() - t1

    # Compare results
    orig_boxes = len(result_orig[0].boxes) if result_orig[0].boxes else 0
    comp_boxes = len(result_comp[0].boxes) if result_comp[0].boxes else 0

    print("\n" + "=" * 50)
    print("COMPARISON RESULTS")
    print("=" * 50)
    print(f"Detections - Original: {orig_boxes}, Compressed: {comp_boxes}")
    print(f"Inference time - Original: {t_orig * 1000:.1f}ms, Compressed: {t_comp * 1000:.1f}ms")
    print(f"Speedup: {t_orig / t_comp:.2f}x")

    # Compare confidence scores
    if result_orig[0].boxes and result_comp[0].boxes:
        orig_conf = result_orig[0].boxes.conf.cpu().numpy()
        comp_conf = result_comp[0].boxes.conf.cpu().numpy()
        print(f"Avg confidence - Original: {orig_conf.mean():.3f}, Compressed: {comp_conf.mean():.3f}")

    return result_orig, result_comp


if __name__ == "__main__":
    # Option 1: Comprehensive evaluation on a directory of images
    # Put your test images in a folder called 'test_images'
    run_comprehensive_evaluation('test_images')

    # Option 2: Quick test on single image (uncomment to use)
    # quick_test_single_image('path/to/your/test/image.jpg')