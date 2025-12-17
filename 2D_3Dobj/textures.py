"""
Texture mapping utilities for pointclouds.
- Map new textures onto existing 3D pointcloud geometry
- Generate meshes from pointclouds
- Export to OBJ/PLY formats for 3D software
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import Delaunay
import utils
import os

#texture on mesh
def texture_photogrammetry_mesh(vertices: np.ndarray, faces: np.ndarray,
                                 texture_path: str, method: str = 'planar',
                                 cameras: list = None, images: list = None,
                                 export_format: str = 'both',
                                 output_prefix: str = 'results/photogrammetry_mesh'):
    """
    Apply texture to a photogrammetry mesh.
    
    Args:
        vertices: Nx3 array of 3D vertices (from bundle adjustment)
        faces: Mx3 array of triangle indices
        texture_path: Path to texture image (for projection mapping)
        method: 'planar', 'spherical', 'cylindrical', or 'camera_project'
        cameras: List of (R, t, K) tuples for camera projection (optional)
        images: List of source images for camera projection (optional)
        export_format: 'ply', 'obj', or 'both'
        output_prefix: Output filename prefix
        
    Returns:
        vertices, faces, colors
    """
    print("=" * 60)
    print("TEXTURING PHOTOGRAMMETRY MESH")
    print("=" * 60)
    
    print(f"\n[1/3] Mesh loaded: {len(vertices):,} vertices, {len(faces):,} faces")
    
    # Load texture
    print(f"\n[2/3] Applying {method} texture mapping...")
    texture = cv2.imread(texture_path)
    texture = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)
    texture = texture.astype(np.float32) / 255.0
    
    if method == 'planar':
        colors = planar_texture_mapping(vertices, texture)
    elif method == 'spherical':
        colors = spherical_texture_mapping(vertices, texture)
    elif method == 'cylindrical':
        colors = cylindrical_texture_mapping(vertices, texture)
    elif method == 'camera_project' and cameras and images:
        # Project from original camera views
        colors = camera_projection_texture(vertices, cameras, images)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"  ✓ Texture applied")
    
    # Export
    print("\n[3/3] Exporting mesh...")
    os.makedirs(os.path.dirname(output_prefix) or '.', exist_ok=True)
    
    if export_format in ['ply', 'both']:
        export_ply(f"{output_prefix}.ply", vertices, colors, faces)
    
    if export_format in ['obj', 'both']:
        export_colored_obj(f"{output_prefix}.obj", vertices, colors, faces)
    
    visualize_mesh(vertices, faces, colors, f"{output_prefix}_preview.png",
                   title="Photogrammetry Mesh")
    
    print("\n✓ Complete!")
    return vertices, faces, colors


def camera_projection_texture(vertices: np.ndarray, cameras: list, 
                               images: list) -> np.ndarray:
    """
    Texture vertices by projecting back to original camera views.
    This gives the most accurate texturing for photogrammetry.
    
    Args:
        vertices: Nx3 3D points
        cameras: List of (R, t, K) tuples
        images: List of RGB images (same order as cameras)
        
    Returns:
        colors: Nx3 RGB colors
    """
    n_vertices = len(vertices)
    colors = np.zeros((n_vertices, 3))
    counts = np.zeros(n_vertices)  # For averaging multiple views
    
    for (R, t, K), img in zip(cameras, images):
        # Build projection matrix
        P = K @ np.hstack([R, t.reshape(3, 1)])
        
        # Project all vertices
        verts_h = np.hstack([vertices, np.ones((n_vertices, 1))])
        projected = (P @ verts_h.T).T  # Nx3
        
        # Convert to pixel coordinates
        u = projected[:, 0] / projected[:, 2]
        v = projected[:, 1] / projected[:, 2]
        z = projected[:, 2]
        
        h, w = img.shape[:2]
        
        # Check which vertices are visible in this view
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0)
        
        # Sample colors from image
        u_valid = u[valid].astype(int)
        v_valid = v[valid].astype(int)
        
        colors[valid] += img[v_valid, u_valid]
        counts[valid] += 1
    
    # Average colors from multiple views
    mask = counts > 0
    colors[mask] /= counts[mask, np.newaxis]
    
    # Fill missing with gray
    colors[~mask] = 0.5
    
    return colors


# =============================================================================
# POINTCLOUD LOADING
# =============================================================================



def load_pointcloud1():
    """
    Load the pointcloud from Challenge 1 (face reconstruction).
    
    Returns:
        pcd: 3D points (Nx3)
        colors: Original RGB colors (Nx3)
        K: Camera intrinsics matrix
        valid_mask: Boolean mask of valid pixels
        shape: Original depth map shape (H, W)
    """
    # Load the depth map from challenge1c
    D = np.load(utils.get_result_path("challenge1c.npz"))
    depth = D["depth"]
    
    # Load camera intrinsics
    K = np.load(utils.get_result_path("K.npy"))
    
    # Load original image for colors
    img = utils.imread(utils.get_data_path("face-left.png"), normalize=True, rgb=True)
    img = utils.gamma_correction(img, 3.0, 1.0)
    
    # Load mask
    mask = cv2.imread(utils.get_data_path("face-left-mask.png"), cv2.IMREAD_GRAYSCALE) > 128
    valid_mask = mask & np.isfinite(depth)
    
    # Convert depth map to pointcloud
    pcd, colors = utils.depthmap_to_pointcloud(
        depth, K=K, color=img, mask=valid_mask
    )
    
    return pcd, colors, K, valid_mask, depth, depth.shape


def load_pointcloud1_with_indices():
    """
    Load pointcloud with pixel indices for mesh generation.
    Returns additional data needed for creating mesh from depth map structure.
    """
    D = np.load(utils.get_result_path("challenge1c.npz"))
    depth = D["depth"]
    K = np.load(utils.get_result_path("K.npy"))
    
    img = utils.imread(utils.get_data_path("face-left.png"), normalize=True, rgb=True)
    img = utils.gamma_correction(img, 3.0, 1.0)
    
    mask = cv2.imread(utils.get_data_path("face-left-mask.png"), cv2.IMREAD_GRAYSCALE) > 128
    valid_mask = mask & np.isfinite(depth)
    
    return depth, K, img, valid_mask


# =============================================================================
# TEXTURE MAPPING
# =============================================================================

def planar_texture_mapping(pointcloud, texture_image):
    """Map texture using planar (front) projection."""
    x = pointcloud[:, 0]
    y = pointcloud[:, 1]
    
    u = (x - x.min()) / (x.max() - x.min() + 1e-8)
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    v = 1.0 - v  # Flip v
    
    h, w = texture_image.shape[:2]
    px = np.clip((u * (w - 1)).astype(int), 0, w - 1)
    py = np.clip((v * (h - 1)).astype(int), 0, h - 1)
    
    colors = texture_image[py, px]
    return colors


def spherical_texture_mapping(pointcloud, texture_image):
    """Map texture using spherical coordinates."""
    centroid = pointcloud.mean(axis=0)
    centered = pointcloud - centroid
    
    x, y, z = centered[:, 0], centered[:, 1], centered[:, 2]
    
    r = np.sqrt(x**2 + y**2 + z**2) + 1e-8
    theta = np.arctan2(x, z)
    phi = np.arccos(np.clip(y / r, -1, 1))
    
    u = (theta + np.pi) / (2 * np.pi)
    v = phi / np.pi
    
    h, w = texture_image.shape[:2]
    px = np.clip((u * (w - 1)).astype(int), 0, w - 1)
    py = np.clip((v * (h - 1)).astype(int), 0, h - 1)
    
    colors = texture_image[py, px]
    return colors


def cylindrical_texture_mapping(pointcloud, texture_image):
    """Map texture using cylindrical coordinates."""
    centroid = pointcloud.mean(axis=0)
    centered = pointcloud - centroid
    
    x, y, z = centered[:, 0], centered[:, 1], centered[:, 2]
    
    theta = np.arctan2(x, z)
    u = (theta + np.pi) / (2 * np.pi)
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    v = 1.0 - v
    
    h, w = texture_image.shape[:2]
    px = np.clip((u * (w - 1)).astype(int), 0, w - 1)
    py = np.clip((v * (h - 1)).astype(int), 0, h - 1)
    
    colors = texture_image[py, px]
    return colors


# =============================================================================
# MESH GENERATION
# =============================================================================

def generate_mesh_from_depth(depth, K, valid_mask, max_edge_ratio=0.1):
    """
    Generate a triangular mesh from a depth map using grid connectivity.
    
    Args:
        depth: Depth map (HxW)
        K: Camera intrinsics (3x3)
        valid_mask: Boolean mask of valid pixels
        max_edge_ratio: Maximum edge length relative to average depth (filters stretched faces)
        
    Returns:
        vertices: 3D vertex positions (Nx3)
        faces: Triangle indices (Mx3)
        vertex_indices: Mapping from pixel (row, col) to vertex index
    """
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    # Create vertex index map (-1 for invalid pixels)
    vertex_indices = np.full((H, W), -1, dtype=np.int32)
    
    # Generate vertices for valid pixels
    vertices = []
    vertex_count = 0
    
    for row in range(H):
        for col in range(W):
            if valid_mask[row, col]:
                z = depth[row, col]
                x = (col - cx) * z / fx
                y = (row - cy) * z / fy
                vertices.append([x, y, z])
                vertex_indices[row, col] = vertex_count
                vertex_count += 1
    
    vertices = np.array(vertices)
    
    if len(vertices) == 0:
        return vertices, np.array([]), vertex_indices
    
    # Calculate adaptive max edge length based on scene scale
    valid_depths = depth[valid_mask]
    avg_depth = np.nanmean(valid_depths)
    max_edge_length = avg_depth * max_edge_ratio
    print(f"    Avg depth: {avg_depth:.2f}m, max edge: {max_edge_length:.3f}m")
    
    # Generate faces (triangles) from grid connectivity
    faces = []
    
    for row in range(H - 1):
        for col in range(W - 1):
            # Get indices of 4 corners of this grid cell
            idx00 = vertex_indices[row, col]
            idx01 = vertex_indices[row, col + 1]
            idx10 = vertex_indices[row + 1, col]
            idx11 = vertex_indices[row + 1, col + 1]
            
            # Skip if any corner is invalid
            if idx00 < 0 or idx01 < 0 or idx10 < 0 or idx11 < 0:
                continue
            
            # Create two triangles for this quad
            v00, v01, v10, v11 = vertices[idx00], vertices[idx01], vertices[idx10], vertices[idx11]
            
            # Triangle 1: (00, 10, 01)
            e1 = np.linalg.norm(v00 - v10)
            e2 = np.linalg.norm(v10 - v01)
            e3 = np.linalg.norm(v01 - v00)
            if max(e1, e2, e3) < max_edge_length:
                faces.append([idx00, idx10, idx01])
            
            # Triangle 2: (01, 10, 11)
            e1 = np.linalg.norm(v01 - v10)
            e2 = np.linalg.norm(v10 - v11)
            e3 = np.linalg.norm(v11 - v01)
            if max(e1, e2, e3) < max_edge_length:
                faces.append([idx01, idx10, idx11])
    
    faces = np.array(faces) if len(faces) > 0 else np.array([]).reshape(0, 3)
    
    return vertices, faces, vertex_indices


def generate_mesh_delaunay(pointcloud, max_edge_ratio=0.1):
    """
    Generate mesh from pointcloud using 2D Delaunay triangulation.
    Projects points to 2D (x,y), triangulates, then uses 3D points.
    
    Args:
        pointcloud: 3D points (Nx3)
        max_edge_ratio: Maximum edge length relative to scene scale
        
    Returns:
        vertices: Same as input pointcloud
        faces: Triangle indices (Mx3)
    """
    # Project to 2D for triangulation
    points_2d = pointcloud[:, :2]  # Use x, y
    
    # Delaunay triangulation
    tri = Delaunay(points_2d)
    faces = tri.simplices
    
    # Calculate adaptive threshold based on pointcloud scale
    scene_scale = np.linalg.norm(pointcloud.max(axis=0) - pointcloud.min(axis=0))
    max_edge_length = scene_scale * max_edge_ratio
    
    # Filter triangles with long edges
    valid_faces = []
    for face in faces:
        v0, v1, v2 = pointcloud[face[0]], pointcloud[face[1]], pointcloud[face[2]]
        e1 = np.linalg.norm(v0 - v1)
        e2 = np.linalg.norm(v1 - v2)
        e3 = np.linalg.norm(v2 - v0)
        if max(e1, e2, e3) < max_edge_length:
            valid_faces.append(face)
    
    return pointcloud, np.array(valid_faces) if valid_faces else np.array([]).reshape(0, 3)


# =============================================================================
# EXPORT FUNCTIONS (OBJ / PLY)
# =============================================================================

def export_ply(filename, vertices, colors, faces=None):
    """
    Export to PLY format (supports both pointcloud and mesh).
    
    Args:
        filename: Output path (.ply)
        vertices: 3D points (Nx3)
        colors: RGB colors (Nx3), values 0-1
        faces: Optional triangle indices (Mx3) for mesh
    """
    n_vertices = len(vertices)
    n_faces = len(faces) if faces is not None else 0
    
    # Convert colors to 0-255 range
    colors_uint8 = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    
    with open(filename, 'w') as f:
        # Header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_vertices}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        
        if n_faces > 0:
            f.write(f"element face {n_faces}\n")
            f.write("property list uchar int vertex_indices\n")
        
        f.write("end_header\n")
        
        # Vertices with colors
        for i in range(n_vertices):
            v = vertices[i]
            c = colors_uint8[i]
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]} {c[1]} {c[2]}\n")
        
        # Faces
        if n_faces > 0:
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
    
    print(f"  ✓ Exported PLY: {filename}")
    print(f"    Vertices: {n_vertices:,}, Faces: {n_faces:,}")


def export_obj(filename, vertices, colors, faces=None, texture_path=None, uv_coords=None):
    """
    Export to OBJ format with optional MTL material file.
    
    Args:
        filename: Output path (.obj)
        vertices: 3D points (Nx3)
        colors: RGB colors (Nx3), values 0-1
        faces: Triangle indices (Mx3)
        texture_path: Optional path to texture image
        uv_coords: Optional UV coordinates (Nx2), values 0-1
    """
    base_name = os.path.splitext(filename)[0]
    mtl_filename = base_name + ".mtl"
    
    n_vertices = len(vertices)
    n_faces = len(faces) if faces is not None else 0
    has_texture = texture_path is not None and uv_coords is not None
    
    # Write OBJ file
    with open(filename, 'w') as f:
        f.write(f"# OBJ file exported from textures.py\n")
        f.write(f"# Vertices: {n_vertices}, Faces: {n_faces}\n")
        
        if has_texture:
            f.write(f"mtllib {os.path.basename(mtl_filename)}\n")
        
        f.write("\n# Vertices\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        # Vertex colors (as vertex normals hack for some viewers)
        if not has_texture:
            f.write("\n# Vertex colors (stored as normals for compatibility)\n")
            colors_uint8 = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
            for c in colors:
                f.write(f"vn {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
        
        # UV coordinates
        if has_texture:
            f.write("\n# Texture coordinates\n")
            for uv in uv_coords:
                f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        
        # Faces
        if n_faces > 0:
            f.write("\n# Faces\n")
            if has_texture:
                f.write("usemtl textured_material\n")
            for face in faces:
                # OBJ indices are 1-based
                if has_texture:
                    f.write(f"f {face[0]+1}/{face[0]+1} {face[1]+1}/{face[1]+1} {face[2]+1}/{face[2]+1}\n")
                else:
                    f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")
    
    # Write MTL file if texture
    if has_texture:
        with open(mtl_filename, 'w') as f:
            f.write("# MTL file\n")
            f.write("newmtl textured_material\n")
            f.write("Ka 0.1 0.1 0.1\n")  # Ambient
            f.write("Kd 1.0 1.0 1.0\n")  # Diffuse
            f.write("Ks 0.0 0.0 0.0\n")  # Specular
            f.write(f"map_Kd {os.path.basename(texture_path)}\n")
        print(f"  ✓ Exported MTL: {mtl_filename}")
    
    print(f"  ✓ Exported OBJ: {filename}")
    print(f"    Vertices: {n_vertices:,}, Faces: {n_faces:,}")


def export_colored_obj(filename, vertices, colors, faces=None):
    """
    Export OBJ with vertex colors (extended format).
    Some 3D viewers support 'v x y z r g b' format.
    """
    n_vertices = len(vertices)
    n_faces = len(faces) if faces is not None else 0
    
    with open(filename, 'w') as f:
        f.write(f"# OBJ file with vertex colors\n")
        f.write(f"# Vertices: {n_vertices}, Faces: {n_faces}\n\n")
        
        # Vertices with colors (extended OBJ format)
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
        
        # Faces
        if n_faces > 0:
            f.write("\n# Faces\n")
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    
    print(f"  ✓ Exported colored OBJ: {filename}")


# =============================================================================
# MAIN FUNCTIONS
# =============================================================================

def remap_texture(new_texture_path, method='planar', output_path=None):
    """
    Remap a new texture onto the face pointcloud.
    """
    print("=" * 60)
    print(f"Texture Remapping: {method} projection")
    print("=" * 60)
    
    # Load pointcloud
    print("\nLoading pointcloud from Challenge 1...")
    pcd, original_colors, K, valid_mask, depth, shape = load_pointcloud1()
    print(f"  ✓ Loaded {len(pcd):,} points")
    
    # Load new texture
    print(f"\nLoading texture: {new_texture_path}")
    texture = cv2.imread(new_texture_path)
    if texture is None:
        raise ValueError(f"Could not load texture: {new_texture_path}")
    texture = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)
    texture = texture.astype(np.float32) / 255.0
    print(f"  ✓ Texture size: {texture.shape[0]} x {texture.shape[1]}")
    
    # Apply texture mapping
    print(f"\nApplying {method} texture mapping...")
    if method == 'planar':
        new_colors = planar_texture_mapping(pcd, texture)
    elif method == 'spherical':
        new_colors = spherical_texture_mapping(pcd, texture)
    elif method == 'cylindrical':
        new_colors = cylindrical_texture_mapping(pcd, texture)
    else:
        raise ValueError(f"Unknown method: {method}")
    print("  ✓ Texture mapped")
    
    if output_path:
        print(f"\nSaving visualization...")
        visualize_comparison(pcd, original_colors, new_colors, method, output_path)
    
    return pcd, new_colors


def create_textured_mesh(new_texture_path=None, method='planar', 
                         export_format='both', output_prefix='results/textured_mesh',
                         mesh_method='delaunay'):
    """
    Create a textured mesh from the face reconstruction.
    
    Args:
        new_texture_path: Path to texture image (None = use original)
        method: Texture mapping method ('planar', 'spherical', 'cylindrical')
        export_format: 'ply', 'obj', or 'both'
        output_prefix: Output filename prefix
        mesh_method: 'delaunay' (better for sparse), 'grid' (dense depth maps)
        
    Returns:
        vertices, faces, colors
    """
    print("=" * 60)
    print("CREATING TEXTURED MESH")
    print("=" * 60)
    
    # Load pointcloud
    print("\n[1/4] Loading pointcloud data...")
    pcd, original_colors, K, valid_mask, depth, shape = load_pointcloud1()
    print(f"  ✓ Loaded {len(pcd):,} points")
    
    # Generate mesh
    print(f"\n[2/4] Generating mesh ({mesh_method} method)...")
    if mesh_method == 'delaunay':
        vertices, faces = generate_mesh_delaunay(pcd, max_edge_ratio=0.05)
    else:
        vertices, faces, _ = generate_mesh_from_depth(depth, K, valid_mask, max_edge_ratio=0.1)
    print(f"  ✓ Generated {len(vertices):,} vertices, {len(faces):,} faces")
    
    # Get colors for each vertex
    print("\n[3/4] Mapping colors to vertices...")
    if new_texture_path:
        # Load and apply new texture
        texture = cv2.imread(new_texture_path)
        texture = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)
        texture = texture.astype(np.float32) / 255.0
        
        if method == 'planar':
            colors = planar_texture_mapping(vertices, texture)
        elif method == 'spherical':
            colors = spherical_texture_mapping(vertices, texture)
        elif method == 'cylindrical':
            colors = cylindrical_texture_mapping(vertices, texture)
        print(f"  ✓ Applied {method} texture from: {new_texture_path}")
    else:
        # Use original colors from pointcloud
        colors = original_colors
        print("  ✓ Using original image colors")
    
    # Export
    print("\n[4/4] Exporting mesh...")
    os.makedirs(os.path.dirname(output_prefix) or '.', exist_ok=True)
    
    if export_format in ['ply', 'both']:
        export_ply(f"{output_prefix}.ply", vertices, colors, faces)
    
    if export_format in ['obj', 'both']:
        export_colored_obj(f"{output_prefix}.obj", vertices, colors, faces)
    
    # Save visualization
    print("\n[5/5] Creating visualization...")
    texture_name = os.path.basename(new_texture_path) if new_texture_path else "original"
    visualize_mesh(vertices, faces, colors, f"{output_prefix}_preview.png",
                   title=f"Textured Mesh ({texture_name})")
    
    print("\n" + "=" * 60)
    print("✓ MESH CREATION COMPLETE!")
    print("=" * 60)
    print(f"\nOutput files:")
    if export_format in ['ply', 'both']:
        print(f"  - {output_prefix}.ply")
    if export_format in ['obj', 'both']:
        print(f"  - {output_prefix}.obj")
    print(f"  - {output_prefix}_preview.png")
    print(f"\nOpen in: Blender, MeshLab, CloudCompare, or any 3D viewer")
    
    return vertices, faces, colors


def visualize_comparison(pcd, original_colors, new_colors, method, output_path):
    """Visualize original vs remapped pointcloud."""
    fig = plt.figure(figsize=(14, 6))
    
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(pcd[:, 0], pcd[:, 1], pcd[:, 2], c=original_colors, s=1, alpha=0.8)
    ax1.set_title("Original Texture", fontsize=12)
    ax1.view_init(elev=-62, azim=-88)
    ax1.axis('off')
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(pcd[:, 0], pcd[:, 1], pcd[:, 2], c=new_colors, s=1, alpha=0.8)
    ax2.set_title(f"Remapped ({method})", fontsize=12)
    ax2.view_init(elev=-62, azim=-88)
    ax2.axis('off')
    
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_ylim(ax1.get_ylim())
    ax2.set_zlim(ax1.get_zlim())
    
    fig.suptitle("Texture Remapping Comparison", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_path}")


def visualize_mesh(vertices, faces, colors, output_path, title="Textured Mesh"):
    """
    Visualize mesh with triangular faces from multiple angles.
    
    Args:
        vertices: 3D vertex positions (Nx3)
        faces: Triangle indices (Mx3)
        colors: Vertex colors (Nx3)
        output_path: Path to save visualization
        title: Plot title
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    fig = plt.figure(figsize=(16, 5))
    
    views = [
        {"elev": -62, "azim": -88, "title": "Front View"},
        {"elev": -30, "azim": -45, "title": "Angled View"},
        {"elev": 0, "azim": 0, "title": "Side View"},
    ]
    
    for idx, view in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, idx, projection='3d')
        
        if len(faces) > 0:
            # Create polygon collection for mesh faces
            triangles = vertices[faces]
            
            # Get face colors (average of vertex colors)
            face_colors = colors[faces].mean(axis=1)
            
            # Create collection
            mesh = Poly3DCollection(triangles, alpha=0.9)
            mesh.set_facecolor(face_colors)
            mesh.set_edgecolor('none')  # No edges for cleaner look
            ax.add_collection3d(mesh)
            
            # Set axis limits
            ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
            ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
            ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())
        else:
            # Fallback to scatter if no faces
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                      c=colors, s=1, alpha=0.8)
        
        ax.set_title(view["title"], fontsize=11)
        ax.view_init(elev=view["elev"], azim=view["azim"])
        ax.axis('off')
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Mesh visualization saved: {output_path}")


def visualize_mesh_comparison(vertices, faces, original_colors, remapped_colors, 
                               method, output_path):
    """
    Side-by-side comparison of original and remapped mesh.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    fig = plt.figure(figsize=(14, 6))
    
    for idx, (colors, title) in enumerate([(original_colors, "Original Texture"), 
                                            (remapped_colors, f"Remapped ({method})")], 1):
        ax = fig.add_subplot(1, 2, idx, projection='3d')
        
        if len(faces) > 0:
            triangles = vertices[faces]
            face_colors = colors[faces].mean(axis=1)
            
            mesh = Poly3DCollection(triangles, alpha=0.9)
            mesh.set_facecolor(face_colors)
            mesh.set_edgecolor('none')
            ax.add_collection3d(mesh)
            
            ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
            ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
            ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())
        else:
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                      c=colors, s=1, alpha=0.8)
        
        ax.set_title(title, fontsize=12)
        ax.view_init(elev=-62, azim=-88)
        ax.axis('off')
    
    fig.suptitle("Mesh Texture Comparison", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Comparison saved: {output_path}")


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """
    Main function demonstrating mesh generation and export.
    """
    # Check if data exists
    if not os.path.exists(utils.get_result_path("challenge1c.npz")):
        print("Error: Run shape_executable.py first to generate pointcloud!")
        return
    
    print("\n" + "=" * 60)
    print("TEXTURE & MESH EXPORT DEMO")
    print("=" * 60)
    
    # 1. Export original face as mesh
    print("\n>>> Creating mesh with ORIGINAL texture...")
    create_textured_mesh(
        new_texture_path=None,  # Use original colors
        export_format='both',
        output_prefix='results/face_mesh_original'
    )
    
    # 2. Export with remapped texture
    texture_path = "data/hindu_relief.jpg"
    if os.path.exists(texture_path):
        print("\n>>> Creating mesh with REMAPPED texture (planar)...")
        create_textured_mesh(
            new_texture_path=texture_path,
            method='planar',
            export_format='both',
            output_prefix='results/face_mesh_remapped_planar'
        )
        
        print("\n>>> Creating mesh with REMAPPED texture (spherical)...")
        create_textured_mesh(
            new_texture_path=texture_path,
            method='spherical',
            export_format='both',
            output_prefix='results/face_mesh_remapped_spherical'
        )
    
    # 3. Export pointcloud only (no mesh)
    print("\n>>> Exporting pointcloud (no mesh)...")
    pcd, colors, K, mask, depth, shape = load_pointcloud1()
    export_ply("results/face_pointcloud.ply", pcd, colors, faces=None)
    
    print("\n" + "=" * 60)
    print("ALL EXPORTS COMPLETE!")
    print("=" * 60)
    print("\nGenerated files in results/:")
    print("  - face_mesh_original.ply / .obj")
    print("  - face_mesh_remapped_planar.ply / .obj")
    print("  - face_mesh_remapped_spherical.ply / .obj")
    print("  - face_pointcloud.ply")
    print("\nOpen these files in:")
    print("  - Blender (free)")
    print("  - MeshLab (free)")
    print("  - CloudCompare (free)")
    print("  - Windows 3D Viewer")


if __name__ == "__main__":
    main()
