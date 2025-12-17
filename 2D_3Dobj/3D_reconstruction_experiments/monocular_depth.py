
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Monocular Depth Estimation (Deep Learning)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")

def depth_anything_estimate(image_path: str, save_name: str = "monocular_depth"):
    """
    Estimate depth from a single image using Depth Anything model.
    
    Args:
        image_path: Path to input image
        save_name: Name for output files
        
    Returns:
        depth: Estimated depth map (relative, not metric)
    """
    from transformers import pipeline
    from PIL import Image
    
    print("Loading Depth Anything model (first run downloads ~400MB)...")
    
    # Load the depth estimation pipeline
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    
    # Load image
    image = Image.open(image_path)
    print(f"Processing image: {image_path} ({image.size[0]}x{image.size[1]})")
    
    # Run inference
    result = pipe(image)
    depth = np.array(result["depth"])
    
    # Normalize depth to 0-1 range
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    
    # Save results
    np.save(RESULTS_DIR / f"{save_name}.npy", depth)
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    im = axes[1].imshow(depth, cmap="turbo")
    axes[1].set_title("Depth Anything Estimation")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Relative Depth")
    
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{save_name}_comparison.png", dpi=150)
    plt.show()
    
    print(f"Saved: {save_name}.npy and {save_name}_comparison.png")
    return depth


def midas_estimate(image_path: str, save_name: str = "midas_depth"):
    """
    Alternative,  Using MiDaS model via torch.hub (no transformers needed).
    
    Args:
        image_path: Path to input image
        save_name: Name for output files
        
    Returns:
        depth: Estimated depth map
    """
    import torch
    
    print("Loading MiDaS model...")
    
    # Load MiDaS model
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.eval()
    
    # Load transforms
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    
    # Load and transform image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    input_batch = transform(img)
    
    # Run inference
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    
    depth = prediction.numpy()
    
    # Normalize
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    
    # Save
    np.save(RESULTS_DIR / f"{save_name}.npy", depth)
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(img)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    im = axes[1].imshow(depth, cmap="turbo")
    axes[1].set_title("MiDaS Depth Estimation")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{save_name}_comparison.png", dpi=150)
    plt.show()
    
    print(f"Saved: {save_name}.npy and {save_name}_comparison.png")
    return depth


if __name__ == "__main__":
    # Path to image
    terracotta_path = DATA_DIR / "face-left.png" #"face-left.png"
    
    print("=" * 60)
    print("Monocular Depth Estimation for Terracotta Warrior")
    print("=" * 60)

    # Depth Anything (requires pip install transformers torch)
    print("\n" + "=" * 60)
    print("Depth Anything (Monocular Depth Deep Learning)")
    print("=" * 60)
    try:
        dl_depth = depth_anything_estimate(terracotta_path, save_name="hindu_relief_depth_anything")
    except ImportError:
        print("\nTo use Depth Anything, install:")
        print("  pip install transformers torch torchvision")
        print("\nSkipping deep learning method...")