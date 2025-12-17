"""
Render synthetic views from a 3D model for photogrammetry input.

Usage:
    python render_model_views.py path/to/model.obj --num_views 20 --output_dir data/photogrammetry_input

Supports: OBJ, PLY, STL, OFF formats
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import argparse
import os
from pathlib import Path


def load_mesh(filepath):
    """Load a 3D mesh from various formats."""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()
    
    vertices = []
    faces = []
    vertex_colors = None
    
    if ext == '.obj':
        vertices, faces, vertex_colors = load_obj(filepath)
    elif ext == '.ply':
        vertices, faces, vertex_colors = load_ply(filepath)
    elif ext == '.stl':
        vertices, faces = load_stl(filepath)
    elif ext == '.off':
        vertices, faces = load_off(filepath)
    else:
        raise ValueError(f"Unsupported format: {ext}. Use .obj, .ply, .stl, or .off")
    
    return np.array(vertices), np.array(faces) if faces else None, vertex_colors


def load_obj(filepath):
    """Load OBJ file."""
    vertices = []
    faces = []
    
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == 'v' and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                # Handle various face formats: f v1 v2 v3 or f v1/vt1/vn1 v2/vt2/vn2 ...
                face_verts = []
                for p in parts[1:]:
                    idx = int(p.split('/')[0]) - 1  # OBJ is 1-indexed
                    face_verts.append(idx)
                if len(face_verts) >= 3:
                    faces.append(face_verts[:3])  # Triangulate if needed
    
    return vertices, faces, None


def load_ply(filepath):
    """Load PLY file."""
    vertices = []
    faces = []
    colors = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    i = 0
    n_vertices = 0
    n_faces = 0
    has_color = False
    
    # Parse header
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('element vertex'):
            n_vertices = int(line.split()[-1])
        elif line.startswith('element face'):
            n_faces = int(line.split()[-1])
        elif 'red' in line or 'diffuse_red' in line:
            has_color = True
        elif line == 'end_header':
            i += 1
            break
        i += 1
    
    # Parse vertices
    for j in range(n_vertices):
        parts = lines[i + j].strip().split()
        vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
        if has_color and len(parts) >= 6:
            colors.append([int(parts[3])/255, int(parts[4])/255, int(parts[5])/255])
    
    i += n_vertices
    
    # Parse faces
    for j in range(n_faces):
        if i + j < len(lines):
            parts = lines[i + j].strip().split()
            if len(parts) >= 4:
                faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
    
    return vertices, faces, np.array(colors) if colors else None


def load_stl(filepath):
    """Load STL file (ASCII format)."""
    vertices = []
    faces = []
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Simple ASCII STL parser
    import re
    vertex_pattern = r'vertex\s+([-\d.e+]+)\s+([-\d.e+]+)\s+([-\d.e+]+)'
    matches = re.findall(vertex_pattern, content, re.IGNORECASE)
    
    for i, match in enumerate(matches):
        vertices.append([float(match[0]), float(match[1]), float(match[2])])
    
    # Every 3 vertices form a face
    for i in range(0, len(vertices), 3):
        if i + 2 < len(vertices):
            faces.append([i, i+1, i+2])
    
    return vertices, faces


def load_off(filepath):
    """Load OFF file."""
    vertices = []
    faces = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines) and lines[i].strip().upper() == 'OFF':
        i += 1
    
    # Skip empty lines
    while i < len(lines) and not lines[i].strip():
        i += 1
    
    # Read counts
    parts = lines[i].strip().split()
    n_vertices = int(parts[0])
    n_faces = int(parts[1])
    i += 1
    
    # Read vertices
    for j in range(n_vertices):
        parts = lines[i + j].strip().split()
        vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
    i += n_vertices
    
    # Read faces
    for j in range(n_faces):
        parts = lines[i + j].strip().split()
        n = int(parts[0])
        face = [int(parts[k+1]) for k in range(n)]
        if len(face) >= 3:
            faces.append(face[:3])
    
    return vertices, faces


def normalize_mesh(vertices):
    """Center and scale mesh to unit cube."""
    vertices = np.array(vertices)
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    vertices = vertices - center
    scale = np.max(np.abs(vertices))
    if scale > 0:
        vertices = vertices / scale
    return vertices


def generate_camera_positions(num_views, elevation_angles=[30], radius=3.0, max_angle_step=20):
    """
    Generate camera positions on spherical orbits around the object.
    
    Args:
        num_views: Total number of views
        elevation_angles: List of elevation angles in degrees
        radius: Distance from object center
        max_angle_step: Maximum angle between adjacent views (for good overlap)
    
    Returns:
        List of (azimuth, elevation) tuples in degrees
    """
    positions = []
    
    # Calculate views needed per ring based on max_angle_step
    views_per_ring = max(int(360 / max_angle_step), num_views // len(elevation_angles))
    
    for elev in elevation_angles:
        for i in range(views_per_ring):
            azim = (360 * i) / views_per_ring
            positions.append((azim, elev))
            if len(positions) >= num_views:
                return positions
    
    # Add any remaining views at middle elevation
    remaining = num_views - len(positions)
    mid_elev = elevation_angles[len(elevation_angles)//2]
    for i in range(remaining):
        azim = (360 * i) / max(remaining, 1) + 10  # Offset
        positions.append((azim, mid_elev))
    
    return positions[:num_views]


def render_view(vertices, faces, vertex_colors, azim, elev, 
                image_size=(800, 800), background='white', save_path=None,
                add_texture=True):
    """Render a single view of the mesh and save directly to file."""
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    fig = plt.figure(figsize=(image_size[0]/100, image_size[1]/100), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    
    # Remove axes for clean render
    ax.set_axis_off()
    
    # Set background
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    
    if faces is not None and len(faces) > 0:
        # Render as mesh
        triangles = vertices[faces]
        
        if vertex_colors is not None and len(vertex_colors) == len(vertices):
            # Use vertex colors
            face_colors = vertex_colors[faces].mean(axis=1)
        else:
            # Use position-based coloring with texture pattern for better feature matching
            face_centers = triangles.mean(axis=1)
            
            if add_texture:
                # Create textured appearance based on position for SIFT features
                # Use multiple frequency components for rich texture
                x, y, z = face_centers[:, 0], face_centers[:, 1], face_centers[:, 2]
                
                # Generate pseudo-texture using position-based patterns
                freq1, freq2, freq3 = 5.0, 11.0, 23.0  # Different frequencies
                pattern1 = np.sin(x * freq1) * np.cos(y * freq1) * 0.3
                pattern2 = np.sin(y * freq2 + z * freq2) * 0.2
                pattern3 = np.cos(z * freq3 + x * freq3) * 0.15
                
                # Combine with base height coloring
                base = (z - z.min()) / (z.max() - z.min() + 1e-8)
                texture_value = np.clip(base + pattern1 + pattern2 + pattern3, 0, 1)
                
                # Use a more distinctive colormap
                face_colors = plt.cm.terrain(texture_value)
            else:
                # Simple depth-based coloring
                depths = face_centers[:, 2]
                norm_depths = (depths - depths.min()) / (depths.max() - depths.min() + 1e-8)
                face_colors = plt.cm.coolwarm(norm_depths)
        
        mesh = Poly3DCollection(triangles, alpha=0.95)
        mesh.set_facecolor(face_colors)
        mesh.set_edgecolor('none')
        ax.add_collection3d(mesh)
    else:
        # Render as point cloud
        if vertex_colors is not None:
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                      c=vertex_colors, s=1)
        else:
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                      c=vertices[:, 2], cmap='viridis', s=1)
    
    # Set view angle
    ax.view_init(elev=elev, azim=azim)
    
    # Set limits
    max_range = np.abs(vertices).max()
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-max_range, max_range)
    
    # Equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    plt.tight_layout(pad=0)
    
    # Save directly to file
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        return None
    else:
        # For in-memory use, save to buffer
        from io import BytesIO
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        img = plt.imread(buf)
        plt.close(fig)
        return (img * 255).astype(np.uint8) if img.max() <= 1 else img


def render_all_views(model_path, output_dir, num_views=20, image_size=(800, 800),
                     elevation_angles=None):
    """
    Render multiple views of a 3D model and save as images.
    
    Args:
        model_path: Path to 3D model file
        output_dir: Directory to save rendered images
        num_views: Number of views to render
        image_size: (width, height) of output images
        elevation_angles: List of elevation angles, or None for auto
    """
    print(f"Loading model: {model_path}")
    vertices, faces, vertex_colors = load_mesh(model_path)
    vertices = normalize_mesh(vertices)
    
    print(f"  Vertices: {len(vertices)}")
    if faces is not None:
        print(f"  Faces: {len(faces)}")
    
    # Auto elevation angles based on view count
    if elevation_angles is None:
        if num_views <= 8:
            elevation_angles = [30]
        elif num_views <= 16:
            elevation_angles = [20, 45]
        else:
            elevation_angles = [15, 35, 55]
    
    # Generate camera positions
    positions = generate_camera_positions(num_views, elevation_angles)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Clear existing images in output dir (skip if permission denied)
    for f in os.listdir(output_dir):
        if f.endswith(('.png', '.jpg', '.jpeg')):
            try:
                os.remove(os.path.join(output_dir, f))
            except (PermissionError, OSError):
                pass  # Skip files we can't delete
    
    print(f"\nRendering {num_views} views...")
    
    for i, (azim, elev) in enumerate(positions):
        # Save image
        filename = f"view_{i:03d}_az{azim:.0f}_el{elev:.0f}.png"
        filepath = os.path.join(output_dir, filename)
        
        # Render and save directly
        render_view(vertices, faces, vertex_colors, azim, elev, image_size, save_path=filepath)
        
        print(f"  [{i+1}/{num_views}] Saved: {filename}")
    
    print(f"\n✓ Rendered {num_views} views to: {output_dir}")
    print(f"\nTo run photogrammetry:")
    print(f"  python shape_executable.py photogrammetry")
    
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Render synthetic views from a 3D model for photogrammetry"
    )
    parser.add_argument("model_path", type=str, 
                        help="Path to 3D model (OBJ, PLY, STL, OFF)")
    parser.add_argument("--num_views", "-n", type=int, default=20,
                        help="Number of views to render (default: 20)")
    parser.add_argument("--output_dir", "-o", type=str, 
                        default="data/photogrammetry_input",
                        help="Output directory for rendered images")
    parser.add_argument("--size", "-s", type=int, default=800,
                        help="Image size in pixels (square, default: 800)")
    parser.add_argument("--elevations", "-e", type=float, nargs='+',
                        help="Elevation angles in degrees (default: auto)")
    
    args = parser.parse_args()
    
    render_all_views(
        model_path=args.model_path,
        output_dir=args.output_dir,
        num_views=args.num_views,
        image_size=(args.size, args.size),
        elevation_angles=args.elevations
    )


if __name__ == "__main__":
    main()

