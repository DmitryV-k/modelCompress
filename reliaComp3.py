import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


def debug_model_structure(model, target_name):
    """Debug function to check if module exists"""
    parts = target_name.split('.')
    parent = model
    print(f"\n🔍 Debugging: {target_name}")
    print(f"Parts: {parts}")

    for i, part in enumerate(parts[:-1]):
        print(f"  Step {i}: looking for '{part}' in {type(parent).__name__}")
        if hasattr(parent, part):
            parent = getattr(parent, part)
            print(f"    Found as attribute")
        elif isinstance(parent, (nn.Sequential, nn.ModuleList)):
            try:
                parent = parent[int(part)]
                print(f"    Found as index {part}")
            except (ValueError, IndexError):
                print(f"    ❌ Failed to access index {part}")
                return None
        else:
            print(f"    ❌ Cannot access {part}")
            return None

    leaf = parts[-1]
    print(f"  Leaf: {leaf}")
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        try:
            module = parent[int(leaf)]
            print(f"    Found at index {leaf}: {type(module).__name__}")
            return module
        except (ValueError, IndexError):
            print(f"    ❌ Failed to access index {leaf}")
            return None
    elif hasattr(parent, leaf):
        module = getattr(parent, leaf)
        print(f"    Found as attribute: {type(module).__name__}")
        return module
    else:
        print(f"    ❌ Cannot access {leaf}")
        return None


def replace_module_in_model(model, target_name, new_module):
    """Safe replacement with better error handling"""
    parts = target_name.split('.')
    parent = model

    # Navigate to parent
    for i, part in enumerate(parts[:-1]):
        if hasattr(parent, part):
            parent = getattr(parent, part)
        elif isinstance(parent, (nn.Sequential, nn.ModuleList)):
            try:
                parent = parent[int(part)]
            except (ValueError, IndexError) as e:
                print(f"❌ Failed to access index {part}: {e}")
                return False
        else:
            print(f"❌ Cannot access {part} in {type(parent).__name__}")
            return False

    leaf = parts[-1]

    # Replace the module
    try:
        if isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent[int(leaf)] = new_module
        elif isinstance(parent, nn.ModuleDict):
            parent[leaf] = new_module
        else:
            setattr(parent, leaf, new_module)
        return True
    except Exception as e:
        print(f"❌ Failed to replace {leaf}: {e}")
        return False


# ---------- SVD Compressor ----------
class SVDCompressor:
    def __init__(self, model, energy_threshold=0.95):
        self.model = model
        self.energy_threshold = energy_threshold
        self.compression_info = {}

    def compute_svd_rank(self, weight_matrix, max_rank=None):
        W = weight_matrix.detach().cpu().numpy()
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        total_energy = np.sum(S ** 2)
        cumulative_energy = np.cumsum(S ** 2) / total_energy
        rank = np.searchsorted(cumulative_energy, self.energy_threshold) + 1
        if max_rank is not None:
            rank = min(rank, max_rank)
        return max(1, min(rank, min(W.shape)))

    def decompose_conv_layer(self, layer):
        out_channels = layer.out_channels
        in_channels = layer.in_channels
        kernel_size = layer.kernel_size
        stride = layer.stride
        padding = layer.padding
        bias = layer.bias is not None

        weight = layer.weight.data
        weight_2d = weight.view(out_channels, -1)
        W = weight_2d.cpu().numpy()
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        rank = self.compute_svd_rank(weight_2d)

        print(f"    Rank: {rank} (out_channels={out_channels}, in_channels={in_channels})")

        U_k = U[:, :rank]
        S_k = np.diag(S[:rank])
        Vt_k = Vt[:rank, :]

        # First conv: spatial, reduces to rank
        layer1 = nn.Conv2d(in_channels, rank, kernel_size, stride, padding, bias=False)
        layer1.weight.data = torch.from_numpy(Vt_k.reshape(rank, in_channels, *kernel_size)).float()

        # Second conv: 1x1 pointwise
        layer2 = nn.Conv2d(rank, out_channels, (1, 1), bias=bias)
        layer2.weight.data = torch.from_numpy((U_k @ S_k).reshape(out_channels, rank, 1, 1)).float()
        if bias:
            layer2.bias.data = layer.bias.data.clone()

        return layer1, layer2

    def compress_model(self, layers_to_compress):
        compressed_model = self.model
        successful = 0
        failed = 0

        for name, layer in tqdm(layers_to_compress, desc="Compressing"):
            print(f"\n📝 Compressing: {name}")
            try:
                # Debug: Check original layer
                print(f"  Original: {type(layer).__name__}, weight shape: {layer.weight.shape}")

                # Check if module exists before replacement
                check = debug_model_structure(compressed_model, name)
                if check is None:
                    print(f"  ❌ Module not found in model!")
                    failed += 1
                    continue

                # Decompose
                layer1, layer2 = self.decompose_conv_layer(layer)
                decomposed = nn.Sequential(layer1, layer2)

                # Replace
                if replace_module_in_model(compressed_model, name, decomposed):
                    successful += 1
                    print(f"  ✅ Successfully replaced")

                    orig_params = sum(p.numel() for p in layer.parameters())
                    comp_params = sum(p.numel() for p in decomposed.parameters())
                    self.compression_info[name] = {
                        'original_params': orig_params,
                        'compressed_params': comp_params,
                        'compression_ratio': orig_params / comp_params if comp_params > 0 else 1.0,
                        'rank': layer1.out_channels,
                    }
                    print(f"  ✅ Params: {orig_params:,} -> {comp_params:,} (ratio: {orig_params / comp_params:.2f}x)")
                else:
                    failed += 1
                    print(f"  ❌ Failed to replace")
            except Exception as e:
                failed += 1
                print(f"  ❌ Error: {e}")

        print(f"\n📊 Compression summary: {successful} successful, {failed} failed")
        return compressed_model

    def get_stats(self):
        total_orig = sum(d['original_params'] for d in self.compression_info.values())
        total_comp = sum(d['compressed_params'] for d in self.compression_info.values())
        return {
            'total_original': total_orig,
            'total_compressed': total_comp,
            'ratio': total_orig / total_comp if total_comp > 0 else 1.0,
            'details': self.compression_info,
        }


# ---------- Main compression ----------
def compress_yolov8n(energy_threshold=0.95):
    print("=" * 60)
    print("STARTING SVD COMPRESSION OF YOLOv8n")
    print("=" * 60)

    # Load model
    model = YOLO('yolov8n.pt')
    pytorch_model = model.model
    pytorch_model.eval()

    # Calculate original parameters
    orig_total_params = sum(p.numel() for p in pytorch_model.parameters())
    print(f"Original total parameters: {orig_total_params:,}")

    # Print model structure for debugging
    print("\n📋 Model structure (first few layers):")
    for name, module in list(pytorch_model.named_modules())[:10]:
        if isinstance(module, nn.Conv2d):
            print(f"  {name}: {type(module).__name__}, {module.weight.shape}")

    # Collect Conv2d layers (backbone + neck only)
    layers_to_compress = []
    for name, module in pytorch_model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Skip the head
            if 'model.22' in name or 'detect' in name.lower():
                continue
            layers_to_compress.append((name, module))

    print(f"\nFound {len(layers_to_compress)} Conv2d layers to compress")
    print("First few layers:")
    for name, _ in layers_to_compress[:10]:
        print(f"  - {name}")
    if len(layers_to_compress) > 10:
        print(f"  ... and {len(layers_to_compress) - 10} more")

    # Compress
    compressor = SVDCompressor(pytorch_model, energy_threshold)
    compressed_model = compressor.compress_model(layers_to_compress)

    # Get statistics
    stats = compressor.get_stats()
    print("\n" + "=" * 50)
    print("COMPRESSION RESULTS")
    print("=" * 50)
    print(f"Total original params (compressed layers): {stats['total_original']:>12,}")
    print(f"Total compressed params (compressed layers): {stats['total_compressed']:>12,}")
    print(f"Layer compression ratio: {stats['ratio']:.2f}x")

    # Calculate total parameters after compression
    comp_total_params = sum(p.numel() for p in compressed_model.parameters())
    print(f"Model total params (all layers): {comp_total_params:,}")
    print(f"Overall compression ratio: {orig_total_params / comp_total_params:.2f}x")
    print("=" * 50)

    # Test forward pass
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        orig_out = pytorch_model(dummy)
        comp_out = compressed_model(dummy)

    # Check output shapes
    if isinstance(orig_out, (list, tuple)):
        orig_out = orig_out[0]
    if isinstance(comp_out, (list, tuple)):
        comp_out = comp_out[0]

    print(f"\nOriginal output shape: {orig_out.shape}")
    print(f"Compressed output shape: {comp_out.shape}")

    if orig_out.shape != comp_out.shape:
        print("❌ SHAPE MISMATCH! Check compression.")
        return None, None

    print("✅ Output shapes match!")

    # Save properly
    print("\n" + "=" * 50)
    print("SAVING COMPRESSED MODEL")
    print("=" * 50)

    # Save state_dict only
    torch.save(compressed_model.state_dict(), 'yolov8n_compressed_state_dict.pth')
    print("✅ Saved state_dict to yolov8n_compressed_state_dict.pth")

    # Also save full model for debugging
    torch.save(compressed_model, 'yolov8n_compressed_full_model.pth')
    print("✅ Saved full model for debugging")

    # Verify
    print("\nVerifying saved model...")
    test_state_dict = torch.load('yolov8n_compressed_state_dict.pth', map_location='cpu', weights_only=True)
    test_model = YOLO('yolov8n.pt')
    test_model.model.load_state_dict(test_state_dict, strict=False)

    with torch.no_grad():
        test_out = test_model.model(dummy)
        if isinstance(test_out, (list, tuple)):
            test_out = test_out[0]

    if test_out.shape == comp_out.shape:
        print("✅ Verified: Saved model loads correctly!")
    else:
        print("⚠️ Warning: Loaded model output shape mismatch")

    print("\n" + "=" * 60)
    print("COMPRESSION COMPLETE!")
    print("=" * 60)

    return compressed_model, stats


if __name__ == "__main__":
    compress_yolov8n(energy_threshold=0.85)
    # Try different energy thresholds
    # for threshold in [0.95, 0.90, 0.85, 0.80]:
    #     print(f"\n{'=' * 60}")
    #     print(f"Testing with energy threshold: {threshold}")
    #     print('=' * 60)
    #     compress_yolov8n(energy_threshold=threshold)