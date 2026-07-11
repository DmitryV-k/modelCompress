import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm


# In your compression script, before saving:
def make_model_saveable(compressed_model):
    """Prepare compressed model for saving and loading"""

    # Remove any fusion-related hooks
    if hasattr(compressed_model, 'fuse'):
        compressed_model.fuse = lambda: compressed_model

    # Ensure model is on CPU for portability
    compressed_model = compressed_model.cpu()

    return compressed_model


# ---------- Safe module replacement ----------
def replace_module_in_model(model, target_name, new_module):
    parts = target_name.split('.')
    parent = model
    for i, part in enumerate(parts[:-1]):
        if hasattr(parent, part):
            parent = getattr(parent, part)
        elif isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent = parent[int(part)]
        else:
            raise AttributeError(f"Cannot access {part} in {parent}")
    leaf = parts[-1]
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(leaf)] = new_module
    elif isinstance(parent, nn.ModuleDict):
        parent[leaf] = new_module
    else:
        setattr(parent, leaf, new_module)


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
        return min(rank, min(W.shape))

    def decompose_conv_layer(self, layer):
        out_channels = layer.out_channels
        in_channels = layer.in_channels
        kernel_size = layer.kernel_size
        stride = layer.stride
        padding = layer.padding
        groups = layer.groups
        bias = layer.bias is not None

        weight = layer.weight.data
        weight_2d = weight.view(out_channels, -1)
        W = weight_2d.cpu().numpy()
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        rank = self.compute_svd_rank(weight_2d)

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

    def compress_model(self, layers_to_compress):  # Expects list of (name, module) tuples
        compressed_model = self.model
        for name, layer in tqdm(layers_to_compress, desc="Compressing"):
            try:
                layer1, layer2 = self.decompose_conv_layer(layer)
                decomposed = nn.Sequential(layer1, nn.ReLU(inplace=False), layer2)
                replace_module_in_model(compressed_model, name, decomposed)

                orig_params = sum(p.numel() for p in layer.parameters())
                comp_params = sum(p.numel() for p in decomposed.parameters())
                self.compression_info[name] = {
                    'original_params': orig_params,
                    'compressed_params': comp_params,
                    'compression_ratio': orig_params / comp_params if comp_params > 0 else 1.0,
                    'rank': layer1.out_channels,
                }
            except Exception as e:
                print(f"Failed to compress {name}: {e}")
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
    model = YOLO('yolov8n.pt')
    pytorch_model = model.model
    pytorch_model.eval()

    # Collect (name, module) tuples for backbone+neck layers only
    # layers_to_compress = []
    # for name, module in pytorch_model.named_modules():
    #     if isinstance(module, nn.Conv2d):
    #         parts = name.split('.')
    #         if len(parts) >= 2 and parts[0] == 'model' and parts[1].isdigit():
    #             layer_idx = int(parts[1])
    #             if layer_idx < 22:  # backbone + neck
    #                 layers_to_compress.append((name, module))

    # Collect (name, module) tuples for backbone+neck layers only
    # layers_to_compress = []
    # for name, module in pytorch_model.named_modules():
    #     if isinstance(module, nn.Conv2d):
    #         # Skip the entire Detect head (model.22.*)
    #         if name.startswith('model.22.'):
    #             continue
    #         parts = name.split('.')
    #         if len(parts) >= 2 and parts[0] == 'model' and parts[1].isdigit():
    #             layer_idx = int(parts[1])
    #             if layer_idx < 22:  # backbone + neck
    #                 layers_to_compress.append((name, module))
    # foolproof filter using
    layers_to_compress = []
    for name, module in pytorch_model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Extract the very first numeric index (e.g., 0, 1, ..., 22)
            parts = name.split('.')
            top_idx = None
            for p in parts:
                if p.isdigit():
                    top_idx = int(p)
                    break
            if top_idx is None or top_idx >= 22:
                continue   # skip head or unknown
            layers_to_compress.append((name, module))

    print(f"Found {len(layers_to_compress)} Conv2d layers to compress")

    # Show which layers will be compressed
    for name, _ in layers_to_compress:
        print(f"  - {name}")

    compressor = SVDCompressor(pytorch_model, energy_threshold)

    # Pass tuples directly (not just names)
    compressed_model = compressor.compress_model(layers_to_compress)

    stats = compressor.get_stats()
    print("\n" + "=" * 50)
    print("Compression results")
    print(f"Total original params : {stats['total_original']:>12,}")
    print(f"Total compressed params: {stats['total_compressed']:>12,}")
    print(f"Overall compression     : {stats['ratio']:.2f}x")
    print("=" * 50)

    # Test forward pass
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = compressed_model(dummy)
    print("✅ Forward pass successful!")

    # After compress_model() call:
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        orig = pytorch_model(dummy)
        comp = compressed_model(dummy)
    print(f"After compression - Before Saving")
    print(f"Original output shape: {orig[0].shape}")
    print(f"Compressed output shape: {comp[0].shape}")
    assert orig[0].shape == comp[0].shape, "Shape mismatch – do NOT save this model!"

    # Save compressed model
    # After compression:
    #compressed_model = make_model_saveable(compressed_model)
    #  torch.save(compressed_model.state_dict(), 'yolov8n_compressed_backbone.pth')
    torch.save(compressed_model, 'yolov8n_compressed_full_model.pth')
    print("Model saved as yolov8n_compressed_full_model.pth")

    # Verify output shapes match original
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        orig_out = model.model(dummy)
        comp_out = compressed_model(dummy)

    if isinstance(orig_out, (list, tuple)):
        orig_out = orig_out[0]
    if isinstance(comp_out, (list, tuple)):
        comp_out = comp_out[0]

    print(f"\nOriginal output shape: {orig_out.shape}")
    print(f"Compressed output shape: {comp_out.shape}")

    if orig_out.shape != comp_out.shape:
        print("❌ SHAPE MISMATCH! Something is still wrong.")
    else:
        print("✅ Output shapes match!")
    return compressed_model, stats


if __name__ == "__main__":
    compress_yolov8n(energy_threshold=0.95)