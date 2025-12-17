

import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# For saving results
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")

"""
sfs.py
This is the main executable for our shape from shading algorithm, and is also the main method 
used in the end for 3d reconstruction.

3D files are stored in /results. To view them in terminal, run python view_pointcloud.py and 
follow the instructions.
"""


def estimate_light_direction(image_gray: np.ndarray) -> np.ndarray:
    """
    Estimate light direction from image gradients.
    Assumes the brightest region faces the light source.
    
    Returns:
        light_dir: 3D unit vector [lx, ly, lz] pointing toward light
    """
    # Find the brightest region
    blurred = cv2.GaussianBlur(image_gray, (51, 51), 0)
    max_loc = np.unravel_index(np.argmax(blurred), blurred.shape)
    
    # Estimate light direction from brightest point position
    h, w = image_gray.shape
    cy, cx = h // 2, w // 2
    
    # Direction from center to brightest point (in image coords)
    dx = (max_loc[1] - cx) / w
    dy = (max_loc[0] - cy) / h
    
    # Assume light comes from above and in front
    lx = dx * 0.5
    ly = -dy * 0.5  # Flip y (image y is down)
    lz = 0.8  # Light mostly from front
    
    # Normalize
    light_dir = np.array([lx, ly, lz])
    light_dir = light_dir / np.linalg.norm(light_dir)
    
    print(f"Estimated light direction: [{light_dir[0]:.2f}, {light_dir[1]:.2f}, {light_dir[2]:.2f}]")
    return light_dir


def compute_normals_from_shading(image_gray: np.ndarray, light_dir: np.ndarray, 
                                  albedo: float = 0.8) -> np.ndarray:
    """
    Compute surface normals from shading using Lambertian assumption.
    
    I = albedo * (N · L)
    
    We estimate Nx, Ny from image gradients and compute Nz from the constraint |N| = 1.
    
    Args:
        image_gray: Grayscale image (0-1 range)
        light_dir: Light direction vector
        albedo: Surface albedo (reflectance)
        
    Returns:
        normals: HxWx3 array of surface normals
    """
    h, w = image_gray.shape
    
    # Compute image gradients
    grad_x = cv2.Sobel(image_gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(image_gray, cv2.CV_64F, 0, 1, ksize=5)
    
    # Normalize gradients
    grad_mag = np.sqrt(grad_x**2 + grad_y**2) + 1e-8
    
    # Surface normals: p = dz/dx, q = dz/dy
    # N = (-p, -q, 1) / sqrt(p^2 + q^2 + 1)
    scale = 2.0  # Adjust this to control depth scale
    p = -grad_x * scale
    q = -grad_y * scale
    
    # Compute normal vectors
    denom = np.sqrt(p**2 + q**2 + 1)
    
    normals = np.zeros((h, w, 3))
    normals[:, :, 0] = -p / denom  # Nx
    normals[:, :, 1] = -q / denom  # Ny
    normals[:, :, 2] = 1.0 / denom  # Nz
    
    return normals


def integrate_normals_to_depth(normals: np.ndarray) -> np.ndarray:
    """
    Integrate surface normals to get depth using Poisson solver.
    
    Given normals N = (Nx, Ny, Nz), we have:
    p = -Nx/Nz = dz/dx
    q = -Ny/Nz = dz/dy
    
    We solve the Poisson equation: ∇²z = dp/dx + dq/dy
    
    Args:
        normals: HxWx3 array of surface normals
        
    Returns:
        depth: HxW depth map
    """
    h, w = normals.shape[:2]
    
    # Extract gradient estimates from normals
    Nz = normals[:, :, 2] + 1e-8  # Avoid division by zero
    p = -normals[:, :, 0] / Nz  # dz/dx
    q = -normals[:, :, 1] / Nz  # dz/dy
    
    # Compute divergence (RHS of Poisson equation)
    dp_dx = np.gradient(p, axis=1)
    dq_dy = np.gradient(q, axis=0)
    divergence = dp_dx + dq_dy
    
    # Poisson equation using FFT
    # diff^2*z = f  =>  z = F^{-1}[ F[f] / (kx^2 + ky^2) ]
    
    # Create frequency grids
    fx = np.fft.fftfreq(w)
    fy = np.fft.fftfreq(h)
    Fx, Fy = np.meshgrid(fx, fy)
    
    # Laplacian in frequency domain
    denom = (2 * np.pi)**2 * (Fx**2 + Fy**2)
    denom[0, 0] = 1  # Avoid division by zero at DC
    
    # Solve in frequency domain
    F_div = np.fft.fft2(divergence)
    F_depth = F_div / denom
    F_depth[0, 0] = 0  # Set DC to zero (arbitrary offset)
    
    depth = np.real(np.fft.ifft2(F_depth))
    
    return depth


def shape_from_shading(image_path: str, save_name: str = "sfs_depth", 
                       light_dir: np.ndarray = None) -> np.ndarray:
    """
    Complete Shape from Shading pipeline.
    
    Estimates depth from a single image by:
    1. Estimating light direction (or use provided)
    2. Computing surface normals from shading
    3. Integrating normals to get depth
    
    Args:
        image_path: Path to input image
        save_name: Name for output files
        light_dir: Optional light direction [lx, ly, lz]. If None, estimated from image.
        
    Returns:
        depth: Estimated depth map
    """
    print(f"\n=== Shape from Shading ===")
    print(f"Processing: {image_path}")
    
    # Load image
    img_color = cv2.imread(str(image_path))
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    
    print(f"Image size: {img_gray.shape[1]}x{img_gray.shape[0]}")
    
    # Step 1: Estimate light direction
    if light_dir is None:
        light_dir = estimate_light_direction(img_gray)
    else:
        light_dir = np.array(light_dir)
        light_dir = light_dir / np.linalg.norm(light_dir)
    
    # Step 2: Compute normals from shading
    print("Computing surface normals...")
    normals = compute_normals_from_shading(img_gray, light_dir)
    
    # Step 3: Integrate normals to depth
    print("Integrating normals to depth...")
    depth = integrate_normals_to_depth(normals)
    
    # Normalize depth
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    # Save results
    np.save(RESULTS_DIR / f"{save_name}.npy", depth)
    np.save(RESULTS_DIR / f"{save_name}_normals.npy", normals)
    
    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original image
    axes[0, 0].imshow(img_color)
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")
    
    # Normal map (convert to RGB visualization)
    normal_vis = (normals + 1) / 2  # Map from [-1,1] to [0,1]
    axes[0, 1].imshow(normal_vis)
    axes[0, 1].set_title("Surface Normals (RGB = XYZ)")
    axes[0, 1].axis("off")
    
    # Depth map
    im = axes[1, 0].imshow(depth, cmap="turbo")
    axes[1, 0].set_title("Estimated Depth (Shape from Shading)")
    axes[1, 0].axis("off")
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # Depth as 3D surface plot
    from mpl_toolkits.mplot3d import Axes3D
    ax3d = fig.add_subplot(2, 2, 4, projection='3d')
    
    # Downsample for visualization
    step = max(1, min(img_gray.shape) // 100)
    Y, X = np.mgrid[0:img_gray.shape[0]:step, 0:img_gray.shape[1]:step]
    Z = depth[::step, ::step]
    colors = img_color[::step, ::step].reshape(-1, 3) / 255.0
    
    ax3d.scatter(X.flatten(), Y.flatten(), Z.flatten(), c=colors, s=1)
    ax3d.set_title("3D Point Cloud")
    ax3d.view_init(elev=-60, azim=-90)
    
    # Remove the empty subplot
    axes[1, 1].remove()
    
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{save_name}_comparison.png", dpi=150)
    plt.show()
    
    print(f"\nSaved: {save_name}.npy, {save_name}_normals.npy, {save_name}_comparison.png")
    return depth


if __name__ == "__main__":
    # Path to Terracotta Warrior image
    terracotta_path = DATA_DIR / "winged_genie.png" #"face-left.png"
    
    
    # Shape from Shading
    print("\n" + "=" * 60)
    print("Method 2: Shape from Shading")
    print("=" * 60)
    sfs_depth = shape_from_shading(
        terracotta_path, 
        save_name="queen_night_sfs",
        light_dir=[0.2, -0.3, 0.9]  # Light from upper-front-right
    )
    
    print("\n" + "=" * 60)
    print("Check the 'results' folder for outputs.")
    print("=" * 60)

