import argparse
from typing import Callable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import shape_shading_functions as solutions
import uncalibrated_stereo as us
import utils
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage.util import random_noise


def photogrammetry_main(input_folder="photogrammetry_input", use_existing_k=False):
    """
    Full photogrammetry pipeline:
    N Images → Feature Tracking → SfM → Bundle Adjustment → Surface Reconstruction → Texturing
    
    Args:
        input_folder: Folder name inside data/ containing input images
        use_existing_k: If True, use existing K.npy. If False, estimate per-image from size.
    
    Returns:
        mesh, optimized_points, optimized_cameras
    """
    import glob
    
    # Try to import open3d (optional - will fallback to Delaunay if not available)
    try:
        import open3d as o3d
        HAS_OPEN3D = True
    except ImportError:
        HAS_OPEN3D = False
        print("Open3D not installed. Will use Delaunay triangulation fallback.")
        print("  For better results: conda create -n cv python=3.11 && pip install open3d")
    
    # =========================================================================
    # 1. Load images
    # =========================================================================
    print("\nLoading images...")
    image_pattern = utils.get_data_path(f"{input_folder}/*")
    image_paths = sorted(glob.glob(image_pattern))
    
    # Filter to only image files
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_paths = [p for p in image_paths 
                   if any(p.lower().endswith(ext) for ext in valid_extensions)]
    
    if len(image_paths) < 2:
        raise ValueError(f"Need at least 2 images in {input_folder}/, found {len(image_paths)}")
    
    images = []
    image_sizes = []  # Track all image sizes
    for p in image_paths:
        img = utils.imread(p, normalize=True, rgb=True)
        images.append(img)
        image_sizes.append((img.shape[0], img.shape[1]))  # (h, w)
        print(f"  Loaded: {p.split('/')[-1]} ({img.shape[1]}x{img.shape[0]})")
    
    print(f"Loaded {len(images)} images")
    
    # Check for varying image sizes
    unique_sizes = set(image_sizes)
    if len(unique_sizes) > 1:
        print(f"Warning: {len(unique_sizes)} different image sizes detected")
        print("    Will estimate intrinsics per-image")
        use_existing_k = False  # Force per-image K estimation
    
    # =========================================================================
    # 2. Estimate camera intrinsics (per-image for varying sizes)
    # =========================================================================
    print("\nEstimating camera intrinsics...")
    
    def estimate_K_from_size(h, w, fov_degrees=50):
        """Estimate intrinsics assuming typical FOV (50-60 degrees)."""
        # f = w / (2 * tan(FOV/2))
        fov_rad = np.radians(fov_degrees)
        f = max(w, h) / (2 * np.tan(fov_rad / 2))
        return np.array([[f, 0, w/2],
                        [0, f, h/2],
                        [0, 0, 1]], dtype=np.float64)
    
    # Create K for each image
    K_list = []
    for h, w in image_sizes:
        K_i = estimate_K_from_size(h, w)
        K_list.append(K_i)
    
    # Use first image's K as reference
    K = K_list[0]
    print(f"Estimated K per-image (reference: fx={K[0,0]:.1f}, fy={K[1,1]:.1f})")
    
    # =========================================================================
    # 3. Initialize with first two images
    # =========================================================================
    print("\nInitializing from first two images...")
    img0, img1 = images[0], images[1]
    K0, K1 = K_list[0], K_list[1]
    uv1, uv2 = utils.sift_matches(img0, img1)
    print(f"  Found {len(uv1)} feature matches")
    
    if len(uv1) < 20:
        print("Too few matches, try images with more overlap.")
        # Return early with empty results
        return None, np.array([]), []
    
    # Estimate fundamental and essential matrices
    F, inliers, _ = solutions.estimate_F_RANSAC(uv1, uv2)
    
    # For E, we need to handle different K0, K1
    # E = K1.T @ F @ K0 (standard formula)
    E = K1.T @ F @ K0
    R1, t1 = utils.extract_RT(E, K0, uv1[inliers], uv2[inliers])
    print(f"Estimated pose from {len(inliers)} inliers")
    
    # First camera at origin
    R0, t0 = np.eye(3), np.zeros((3, 1))
    
    # Triangulate initial points using per-image K
    P0 = K0 @ np.hstack([R0, t0])
    P1 = K1 @ np.hstack([R1, t1])
    pts4d = cv2.triangulatePoints(P0, P1, uv1[inliers].T, uv2[inliers].T)
    points_3d = (pts4d[:3] / pts4d[3]).T

    # Filter points behind camera or too far
    valid_pts = (points_3d[:, 2] > 0) & (points_3d[:, 2] < 100)
    points_3d = points_3d[valid_pts]
    uv1_valid = uv1[inliers][valid_pts]
    uv2_valid = uv2[inliers][valid_pts]
    
    print(f"Triangulated {len(points_3d)} 3D points")
    
    if len(points_3d) < 20:
        print(" Not enough 3D points, check image quality and overlap.")
        return None, np.array([]), []
    
    # Store cameras and their K matrices
    cameras = [(R0, t0, K0), (R1, t1, K1)]
    
    # =========================================================================
    # 4. Add more cameras (if available)
    # =========================================================================
    if len(images) > 2:
        print(f"\n Registering {len(images) - 2} additional cameras...")
        
        from scipy.spatial import cKDTree
        
        for i in range(2, len(images)):
            K_i = K_list[i]  # Use this image's K
            
            # Match features with first image
            uv_curr, uv_ref = utils.sift_matches(images[i], images[0])
            
            if len(uv_curr) < 10:
                print(f"  Camera {i}: Not enough matches ({len(uv_curr)}), skipping")
                continue
            
            # Find 2D-3D correspondences
            # Simple approach: match with existing 2D points from camera 0
            tree = cKDTree(uv1_valid)
            distances, indices = tree.query(uv_ref, k=1)
            
            # Keep close matches - use larger threshold for different image sizes
            close_mask = distances < 10.0  # Increased threshold for varying sizes
            if np.sum(close_mask) < 6:
                print(f"  Camera {i}: Not enough 2D-3D correspondences ({np.sum(close_mask)}), skipping")
                continue
            
            pts_2d = uv_curr[close_mask]
            pts_3d_for_pnp = points_3d[indices[close_mask]]
            
            # Solve PnP with this camera's K
            success, rvec, tvec, pnp_inliers = solutions.solve_pnp_ransac(
                pts_3d_for_pnp, pts_2d, K_i  # Use K_i instead of K
            )
            
            if success and pnp_inliers is not None and len(pnp_inliers) >= 6:
                R_new, _ = cv2.Rodrigues(rvec)
                cameras.append((R_new, tvec, K_i))
                print(f"  Camera {i}: ✓ Registered with {len(pnp_inliers)} inliers")
                
                # Triangulate new points with this camera (for denser reconstruction)
                # Find matches between this camera and camera 0 that aren't in points_3d yet
                new_matches_mask = distances > 10.0  # Points that didn't match existing 3D
                if np.sum(new_matches_mask) >= 10:
                    new_uv_curr = uv_curr[new_matches_mask]
                    new_uv_ref = uv_ref[new_matches_mask]
                    
                    # Triangulate between camera 0 and this camera
                    P_ref = K0 @ np.hstack([R0, t0])
                    P_curr = K_i @ np.hstack([R_new, tvec])
                    pts4d_new = cv2.triangulatePoints(P_ref, P_curr, 
                                                       new_uv_ref.T, new_uv_curr.T)
                    new_pts_3d = (pts4d_new[:3] / pts4d_new[3]).T
                    
                    # Filter valid points
                    valid_new = (new_pts_3d[:, 2] > 0) & (new_pts_3d[:, 2] < 100)
                    if np.sum(valid_new) > 0:
                        points_3d = np.vstack([points_3d, new_pts_3d[valid_new]])
                        uv1_valid = np.vstack([uv1_valid, new_uv_ref[valid_new]])
                        print(f"           + Added {np.sum(valid_new)} new 3D points")
            else:
                print(f"  Camera {i}: PnP failed")
    else:
        print("Only 2 images, skipping additional camera registration")
    
    print(f"Total cameras registered: {len(cameras)}, {len(points_3d)} 3D points")
    
    # =========================================================================
    # 5. Bundle Adjustment
    # =========================================================================
    print("Running bundle adjustment")
    
    # Build camera params: [rvec(3), tvec(3), f, k1, k2] per camera
    camera_params = []
    for cam in cameras:
        R, t, K_cam = cam
        rvec, _ = cv2.Rodrigues(R)
        f = K_cam[0, 0]
        cam_param = [*rvec.flatten(), *t.flatten(), f, 0, 0]
        camera_params.append(cam_param)
    camera_params = np.array(camera_params)
    
    # Build observation arrays - only use first two cameras' observations for stability
    n_original = min(len(uv1_valid), len(uv2_valid))
    camera_indices = np.array([0]*n_original + [1]*n_original)
    point_indices = np.array(list(range(n_original)) * 2)
    points_2d = np.vstack([uv1_valid[:n_original], uv2_valid[:n_original]])
    
    # Run bundle adjustment on first 2 cameras
    opt_cameras, opt_points = solutions.run_bundle_adjustment(
        camera_params[:2],
        points_3d[:n_original], 
        camera_indices, 
        point_indices, 
        points_2d,
        verbose=True
    )
    
    # Use all points (optimized + any additional) for reconstruction
    if len(points_3d) > n_original:
        # Append non-optimized additional points
        opt_points = np.vstack([opt_points, points_3d[n_original:]])
    
    print(f"Optimized {len(opt_points)} points and {len(opt_cameras)} cameras")
    
    # =========================================================================
    # 6. Surface Reconstruction
    # =========================================================================
    print("\nSurface reconstruction...")
    
    # Try Open3D first, fallback to Delaunay
    mesh = None
    vertices = opt_points
    faces = None
    mesh_path = utils.get_result_path("reconstructed_mesh.ply")
    
    if HAS_OPEN3D:
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(opt_points)
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.1, max_nn=30
            ))
            pcd.orient_normals_consistent_tangent_plane(k=15)
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=8
            )
            densities = np.asarray(densities)
            vertices_to_remove = densities < np.quantile(densities, 0.01)
            mesh.remove_vertices_by_mask(vertices_to_remove)
            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.triangles)
            print(f"Poisson mesh: {len(vertices)} vertices, {len(faces)} faces")
            o3d.io.write_triangle_mesh(mesh_path, mesh)
            print(f"Saved: {mesh_path}")
        except Exception as e:
            print(f"Open3D Poisson failed: {e}")
            HAS_OPEN3D = False
    
    if not HAS_OPEN3D or faces is None:
        print("  Using Delaunay triangulation fallback")
        
        # Fallback: Use Delaunay triangulation (from scipy)
        from scipy.spatial import Delaunay
        
        # Project to 2D for triangulation
        points_2d_proj = opt_points[:, :2]
        tri = Delaunay(points_2d_proj)
        faces = tri.simplices
        vertices = opt_points
        
        # Filter long edges
        valid_faces = []
        max_edge = np.std(opt_points) * 0.5
        for face in faces:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            e1 = np.linalg.norm(v0 - v1)
            e2 = np.linalg.norm(v1 - v2)
            e3 = np.linalg.norm(v2 - v0)
            if max(e1, e2, e3) < max_edge:
                valid_faces.append(face)
        faces = np.array(valid_faces) if valid_faces else faces
        
        print(f"Delaunay mesh: {len(vertices)} vertices, {len(faces)} faces")
        
        # Save as PLY manually
        with open(mesh_path, 'w') as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v in vertices:
                f.write(f"{v[0]} {v[1]} {v[2]}\n")
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        print(f"  ✓ Saved: {mesh_path}")
    
    print("Applying texture")
    
    try:
        import textures
        
        # vertices and faces are already set from reconstruction step above
        
        # Use first image as texture with planar projection
        textures.texture_photogrammetry_mesh(
                vertices=vertices,
            faces=faces,
            texture_path=image_paths[0],  # Use first image
            method='planar',
            cameras=None,
            images=None,
            export_format='both',
            output_prefix=utils.get_result_path('photogrammetry_textured')
        )
    except Exception as e:
        print(f"  ⚠ Texturing skipped: {e}")
    
    print(f"  - {utils.get_result_path('reconstructed_mesh.ply')}")
    print(f"  - {utils.get_result_path('photogrammetry_textured.ply')}")

    return mesh, opt_points, opt_cameras
