"""
Interactive 3D Point Cloud Viewer, mostly for viewing 3d files on terminal

Multiple options for rotating/viewing your depth maps as 3D point clouds.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")


def view_interactive_matplotlib(depth_path: str, image_path: str, downsample: int = 4):
    """
    View point cloud with matplotlib's interactive 3D plot.  
    Args:
        depth_path: Path to .npy depth file
        image_path: Path to corresponding image for colors
        downsample: Factor to reduce points (1 = all points, 4 = every 4th pixel)
    """
    # Load depth and image
    depth = np.load(depth_path)
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Could not load image: {image_path}")
        return
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    print(f"Depth shape: {depth.shape}, Image shape: {img.shape[:2]}")
    
    # Resize image to match depth if needed
    if img.shape[:2] != depth.shape:
        img = cv2.resize(img, (depth.shape[1], depth.shape[0]))
    
    # Normalize depth for better visualization
    valid_depth = depth[np.isfinite(depth)]
    if len(valid_depth) == 0:
        print(" No valid depth values!")
        return
    depth_min, depth_max = valid_depth.min(), valid_depth.max()
    print(f"Depth range: {depth_min:.4f} to {depth_max:.4f}")
    depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    
    # Create point cloud
    h, w = depth.shape
    Y, X = np.mgrid[0:h:downsample, 0:w:downsample]
    Z = depth[::downsample, ::downsample] * h * 0.3  # Scale Z relative to height
    colors = img[::downsample, ::downsample].reshape(-1, 3) / 255.0
    
    # Filter out invalid points
    valid = np.isfinite(Z.flatten())
    X_flat = X.flatten()[valid]
    Y_flat = Y.flatten()[valid]
    Z_flat = Z.flatten()[valid]
    colors = colors[valid]
    
    print(f"Displaying {len(X_flat)} points (downsampled by {downsample}x)")
    print(" Click and drag to rotate!")
    print("Use scroll to zoom")
    
    # Create interactive figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(X_flat, Y_flat, Z_flat, c=colors, s=2)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Depth')
    ax.set_title('Interactive 3D Point Cloud\n(drag to rotate, scroll to zoom)')
    
    # Set initial view
    ax.view_init(elev=-60, azim=-90)
    
    plt.tight_layout()
    plt.show()  # This will be interactive!


def view_with_open3d(depth_path: str, image_path: str, downsample: int = 2):
    """
    View point cloud with Open3D.
    
    Needs installation, pip install open3d
    
    Controls:
    - Left click + drag: Rotate
    - Scroll: Zoom
    - Middle click + drag: Pan
    - R: Reset view
    - Q: Quit
    """
    import open3d as o3d
    
    # Load depth and image
    depth = np.load(depth_path)
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize if needed
    if img.shape[:2] != depth.shape:
        img = cv2.resize(img, (depth.shape[1], depth.shape[0]))
    
    h, w = depth.shape
    
    # Create point cloud
    points = []
    colors = []
    
    for y in range(0, h, downsample):
        for x in range(0, w, downsample):
            z = depth[y, x]
            if np.isfinite(z):
                # Scale coordinates for better visualization
                points.append([x, -y, z * 100])  # Flip Y, scale Z
                colors.append(img[y, x] / 255.0)
    
    points = np.array(points)
    colors = np.array(colors)
    
    print(f"Created point cloud with {len(points)} points")
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Visualize
    o3d.visualization.draw_geometries([pcd], 
                                        window_name="3D Point Cloud Viewer",
                                        width=1200, height=800)


def export_to_ply(depth_path: str, image_path: str, output_path: str = None, downsample: int = 2):
    """
    Export point cloud to PLY format for viewing in external software.
    
    Can open .ply files with:
    - MeshLab
    - CloudCompare 
    - Blender 
    - Windows 3D Viewer
    """
    # Load depth and image
    depth = np.load(depth_path)
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if img.shape[:2] != depth.shape:
        img = cv2.resize(img, (depth.shape[1], depth.shape[0]))
    
    h, w = depth.shape
    
    # Collect points
    points = []
    for y in range(0, h, downsample):
        for x in range(0, w, downsample):
            z = depth[y, x]
            if np.isfinite(z):
                r, g, b = img[y, x]
                points.append((x, -y, z * 100, r, g, b))
    
    # Set output path
    if output_path is None:
        output_path = str(depth_path).replace('.npy', '.ply')
    
    # Write PLY file
    with open(output_path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        for x, y, z, r, g, b in points:
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
    
    print(f" Exported to: {output_path}")
    print("\nOpen with: MeshLab, CloudCompare, Blender, or Windows 3D Viewer")


def view_with_plotly(depth_path: str, image_path: str, downsample: int = 4):
    """
    View point cloud in browser with Plotly.
    
    Install: pip install plotly
    """
    import plotly.graph_objects as go
    
    # Load depth and image
    depth = np.load(depth_path)
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Could not load image: {image_path}")
        return
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    print(f"Depth shape: {depth.shape}, Image shape: {img.shape[:2]}")
    
    if img.shape[:2] != depth.shape:
        img = cv2.resize(img, (depth.shape[1], depth.shape[0]))
    
    # Normalize depth to reasonable range for visualization
    valid_depth = depth[np.isfinite(depth)]
    if len(valid_depth) == 0:
        print("No valid depth values!")
        return
    
    depth_min, depth_max = valid_depth.min(), valid_depth.max()
    print(f"Depth range: {depth_min:.4f} to {depth_max:.4f}")
    
    # Normalize depth to 0-1 then scale for good visualization
    depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    
    h, w = depth.shape
    
    # Create points
    X, Y, Z, colors = [], [], [], []
    for y in range(0, h, downsample):
        for x in range(0, w, downsample):
            z = depth_normalized[y, x]
            if np.isfinite(z):
                X.append(x)
                Y.append(-y)
                Z.append(z * h * 0.3)  # Scale Z relative to image height
                r, g, b = img[y, x]
                colors.append(f'rgb({r},{g},{b})')
    
    print(f"Opening in browser with {len(X)} points...")
    
    # Create 3D scatter
    fig = go.Figure(data=[go.Scatter3d(
        x=X, y=Y, z=Z,
        mode='markers',
        marker=dict(
            size=2,
            color=colors,
        )
    )])
    
    fig.update_layout(
        title='Interactive 3D Point Cloud (drag to rotate)',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Depth'
        )
    )
    
    fig.show()

if __name__ == "__main__":
    # Paths to your results
    sfs_depth = RESULTS_DIR / "winged_genie_sfs.npy"#"terracotta_sfs.npy"
    dl_depth = RESULTS_DIR / "terracotta_depth_anything.npy"#"winged_genie_depth_anything.npy"#"terracotta_depth_anything.npy"
    terracotta_img = DATA_DIR / "winged_genie.png"#"face-left.png"
    
    print("=" * 60)
    print("3D Point Cloud Viewer")
    print("=" * 60)
    
    # Check which depth files exist
    if sfs_depth.exists():
        print(f"\nFound: {sfs_depth}")
    if dl_depth.exists():
        print(f"Found: {dl_depth}")
    
    print("\n" + "=" * 60)
    print("Choose a viewing method:")
    print("=" * 60)
    print("1. Matplotlib")
    print("2. Open3D (requires pip install open3d)")
    print("3. Plotly (in browser, requires pip install plotly)")
    print("4. Export to PLY (view in MeshLab/Blender)")
    print("=" * 60)
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    # Choose depth source
    if sfs_depth.exists() and dl_depth.exists():
        source = input("Use (s)hape-from-shading or (d)epth-anything? [s/d]: ").strip().lower()
        depth_file = dl_depth if source == 'd' else sfs_depth
    elif dl_depth.exists():
        depth_file = dl_depth
    else:
        depth_file = sfs_depth
    
    print(f"\nUsing: {depth_file}")
    
    if choice == "1":
        view_interactive_matplotlib(str(depth_file), str(terracotta_img), downsample=3)
    elif choice == "2":
        try:
            view_with_open3d(str(depth_file), str(terracotta_img), downsample=2)
        except ImportError:
            print("Open3D not installed. Run: pip install open3d")
    elif choice == "3":
        try:
            view_with_plotly(str(depth_file), str(terracotta_img), downsample=4)
        except ImportError:
            print("Plotly not installed. Run: pip install plotly")
    elif choice == "4":
        export_to_ply(str(depth_file), str(terracotta_img), downsample=2)
    else:
        print("Invalid choice. Using matplotlib...")
        view_interactive_matplotlib(str(depth_file), str(terracotta_img), downsample=3)

