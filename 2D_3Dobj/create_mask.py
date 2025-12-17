"""
Create mask for images - separates foreground (relief) from background.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def create_mask_threshold(image_path, output_path, threshold=50, 
                          blur_size=5, morph_size=15, invert=False):
    """
    Create a mask using simple thresholding.
    Good for images with clear foreground/background contrast.
    
    Args:
        image_path: Path to input image
        output_path: Path to save mask
        threshold: Brightness threshold (0-255)
        blur_size: Gaussian blur kernel size
        morph_size: Morphological operation kernel size
        invert: If True, invert the mask
    """
    print(f"Creating mask for: {image_path}")
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load: {image_path}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"  Image size: {gray.shape[1]} x {gray.shape[0]}")
    print(f"  Intensity range: {gray.min()} - {gray.max()}")
    
    # Apply Gaussian blur to reduce noise
    if blur_size > 0:
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    
    # Threshold
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    if invert:
        mask = 255 - mask
    
    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    
    # Close small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Remove small noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Fill holes
    mask = fill_holes(mask)
    
    # Save
    cv2.imwrite(output_path, mask)
    print(f"  ✓ Saved: {output_path}")
    
    return mask, img


def create_mask_adaptive(image_path, output_path, block_size=51, C=10):
    """
    Create mask using adaptive thresholding.
    Better for uneven lighting.
    """
    print(f"Creating adaptive mask for: {image_path}")
    
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Adaptive threshold
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, block_size, C
    )
    
    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    cv2.imwrite(output_path, mask)
    print(f"  ✓ Saved: {output_path}")
    
    return mask, img


def create_mask_otsu(image_path, output_path):
    """
    Create mask using Otsu's automatic thresholding.
    """
    print(f"Creating Otsu mask for: {image_path}")
    
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otsu's thresholding
    thresh_val, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"  Otsu threshold: {thresh_val}")
    
    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = fill_holes(mask)
    
    cv2.imwrite(output_path, mask)
    print(f"  ✓ Saved: {output_path}")
    
    return mask, img


def create_mask_edges(image_path, output_path, low_threshold=50, high_threshold=150):
    """
    Create mask using edge detection + flood fill.
    """
    print(f"Creating edge-based mask for: {image_path}")
    
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny edge detection
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    
    # Dilate edges to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create mask from largest contours
    mask = np.zeros_like(gray)
    if contours:
        # Sort by area, keep largest
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        cv2.drawContours(mask, contours[:3], -1, 255, -1)
    
    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    cv2.imwrite(output_path, mask)
    print(f"  ✓ Saved: {output_path}")
    
    return mask, img


def fill_holes(mask):
    """Fill holes in binary mask using flood fill."""
    # Copy mask
    filled = mask.copy()
    h, w = mask.shape[:2]
    
    # Create slightly larger mask for flood fill
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    
    # Flood fill from corner (assumes corner is background)
    cv2.floodFill(filled, flood_mask, (0, 0), 255)
    
    # Invert flood filled image
    filled_inv = cv2.bitwise_not(filled)
    
    # Combine with original mask
    result = mask | filled_inv
    
    return result


def visualize_mask(img, mask, output_path):
    """Visualize mask overlay on image."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Mask
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title("Generated Mask")
    axes[1].axis("off")
    
    # Overlay
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = img_rgb.copy()
    overlay[mask == 0] = [255, 0, 0]  # Red for background
    blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)
    axes[2].imshow(blended)
    axes[2].set_title("Mask Overlay (red=removed)")
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Preview: {output_path}")


def main():
    """Create masks for Assyrian relief images."""
    print("=" * 60)
    print("CREATING MASKS FOR ASSYRIAN RELIEF")
    print("=" * 60)
    
    # Check if files exist
    left_path = "data/face-left.png"
    right_path = "data/face-right.png"
    
    if not os.path.exists(left_path):
        print(f"Error: {left_path} not found")
        return
    
    # Create masks using Otsu (automatic threshold selection)
    print("\n[1/2] Creating mask for LEFT image...")
    mask_left, img_left = create_mask_otsu(
        left_path,
        "data/assyrian-left-mask.png"
    )
    visualize_mask(img_left, mask_left, "results/assyrian_left_mask_preview.png")
    
    if os.path.exists(right_path):
        print("\n[2/2] Creating mask for RIGHT image...")
        mask_right, img_right = create_mask_otsu(
            right_path,
            "data/assyrian-right-mask.png"
        )
        visualize_mask(img_right, mask_right, "results/assyrian_right_mask_preview.png")
    
    # Also try threshold method for comparison
    print("\n[Bonus] Creating threshold-based mask...")
    mask_thresh, _ = create_mask_threshold(
        left_path,
        "data/assyrian-left-mask-thresh.png",
        threshold=40,  # Low threshold since relief is gray on dark background
        blur_size=5,
        morph_size=10
    )
    visualize_mask(img_left, mask_thresh, "results/assyrian_left_mask_thresh_preview.png")
    
    print("\n" + "=" * 60)
    print("✓ MASKS CREATED!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - data/assyrian-left-mask.png (Otsu)")
    print("  - data/assyrian-right-mask.png (Otsu)")
    print("  - data/assyrian-left-mask-thresh.png (threshold)")
    print("  - results/assyrian_*_preview.png (visualizations)")
    print("\nChoose the mask that best separates the relief from background!")


if __name__ == "__main__":
    main()





