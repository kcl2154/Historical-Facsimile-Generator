from typing import Tuple, List, Dict

import numpy as np
import cv2
import utils
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares

ransac_n = 500
ransac_eps = 2
window_size = 21

SIGMA_B_DEPTH = 0.02
SIGMA_S_DEPTH = 5
DIAMETER_DEPTH = 15

# =============================================================================
# added functions for photogrammetry
# N Images → Feature Tracking → SfM → Bundle Adjustment → MVS → Surface Reconstruction
# =============================================================================

def rotate(points: np.ndarray, rot_vecs: np.ndarray) -> np.ndarray:
    """
    Rotate points by given rotation vectors (Rodrigues representation).
    
    Args:
        points: Nx3 array of 3D points
        rot_vecs: Nx3 array of rotation vectors (Rodrigues)
        
    Returns:
        Nx3 array of rotated points
    """
    theta = np.linalg.norm(rot_vecs, axis=1)[:, np.newaxis]
    
    # Avoid division by zero
    with np.errstate(invalid='ignore'):
        v = rot_vecs / theta
        v = np.nan_to_num(v)
    
    # Rodrigues formula: R*p = cos(theta)*p + sin(theta)*(v x p) + (1-cos(theta))*(v.p)*v
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    
    dot = np.sum(points * v, axis=1)[:, np.newaxis]
    cross = np.cross(v, points)
    
    rotated = cos_theta * points + sin_theta * cross + (1 - cos_theta) * dot * v
    
    return rotated


def solve_pnp_ransac(X_world: np.ndarray, uv: np.ndarray, K: np.ndarray, 
                     dist_coeffs: np.ndarray = None) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve Perspective-n-Point problem with RANSAC.
    Estimates camera pose from 3D-2D point correspondences.
    
    Args:
        X_world: Nx3 array of 3D world points
        uv: Nx2 array of 2D image points
        K: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients (optional)
        
    Returns:
        success: Whether PnP succeeded
        rvec: Rotation vector (Rodrigues)
        tvec: Translation vector
        inliers: Indices of inlier points
    """
    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)
    
    # Ensure correct shapes
    X_world = X_world.astype(np.float64).reshape(-1, 1, 3)
    uv = uv.astype(np.float64).reshape(-1, 1, 2)
    
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        X_world, uv, K, dist_coeffs,
        iterationsCount=1000,
        reprojectionError=8.0,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if inliers is None:
        inliers = np.array([])
    else:
        inliers = inliers.flatten()
    
    return success, rvec, tvec, inliers


def bundle_adjustment_sparsity(n_cameras: int, n_points: int, 
                                camera_indices: np.ndarray, 
                                point_indices: np.ndarray) -> lil_matrix:
    """
    Build the sparsity structure of the Jacobian matrix for bundle adjustment.
    
    Camera params: 9 per camera (3 rotation, 3 translation, f, k1, k2)
    Point params: 3 per point (X, Y, Z)
    
    Args:
        n_cameras: Number of cameras
        n_points: Number of 3D points
        camera_indices: Which camera observes each 2D point
        point_indices: Which 3D point corresponds to each 2D point
        
    Returns:
        Sparse matrix indicating non-zero Jacobian entries
    """
    m = camera_indices.size * 2  # 2 residuals (x,y) per observation
    n = n_cameras * 9 + n_points * 3  # Total parameters
    A = lil_matrix((m, n), dtype=int)

    i = np.arange(camera_indices.size)
    
    # Camera parameter dependencies
    for s in range(9):
        A[2 * i, camera_indices * 9 + s] = 1
        A[2 * i + 1, camera_indices * 9 + s] = 1

    # 3D point dependencies
    for s in range(3):
        A[2 * i, n_cameras * 9 + point_indices * 3 + s] = 1
        A[2 * i + 1, n_cameras * 9 + point_indices * 3 + s] = 1

    return A


def project_points(points_3d: np.ndarray, camera_params: np.ndarray) -> np.ndarray:
    """
    Project 3D points to 2D using camera parameters.
    
    Args:
        points_3d: Nx3 array of 3D points
        camera_params: Nx9 array of camera params per point
                       [rvec(3), tvec(3), f, k1, k2]
    
    Returns:
        Nx2 array of projected 2D points
    """
    # Rotate points
    points_proj = rotate(points_3d, camera_params[:, :3])
    
    # Translate
    points_proj += camera_params[:, 3:6]
    
    # Project to image plane (normalized coordinates)
    points_proj = -points_proj[:, :2] / points_proj[:, 2, np.newaxis]
    
    # Apply radial distortion and focal length
    f = camera_params[:, 6]
    k1 = camera_params[:, 7]
    k2 = camera_params[:, 8]
    
    r2 = np.sum(points_proj**2, axis=1)
    radial = 1 + k1 * r2 + k2 * r2**2
    
    points_proj *= (radial * f)[:, np.newaxis]
    
    return points_proj


def bundle_adjustment_residuals(params: np.ndarray, n_cameras: int, n_points: int,
                                 camera_indices: np.ndarray, point_indices: np.ndarray,
                                 points_2d: np.ndarray) -> np.ndarray:
    """
    Compute reprojection error residuals for bundle adjustment.
    
    Args:
        params: Flattened array of [camera_params, point_coords]
        n_cameras: Number of cameras
        n_points: Number of 3D points
        camera_indices: Which camera sees each observation
        point_indices: Which point is observed
        points_2d: Observed 2D points Kx2
        
    Returns:
        Flattened residuals (2K,)
    """
    # Unpack parameters
    camera_params = params[:n_cameras * 9].reshape((n_cameras, 9))
    points_3d = params[n_cameras * 9:].reshape((n_points, 3))
    
    # Get camera params and 3D points for each observation
    cam_params_per_obs = camera_params[camera_indices]
    points_per_obs = points_3d[point_indices]
    
    # Project
    points_proj = project_points(points_per_obs, cam_params_per_obs)
    
    # Compute residuals
    residuals = (points_proj - points_2d).ravel()
    
    return residuals


def run_bundle_adjustment(camera_params: np.ndarray, points_3d: np.ndarray,
                          camera_indices: np.ndarray, point_indices: np.ndarray,
                          points_2d: np.ndarray, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run bundle adjustment optimization.
    
    Args:
        camera_params: Nx9 initial camera parameters
        points_3d: Mx3 initial 3D points
        camera_indices: K array - which camera sees each observation
        point_indices: K array - which 3D point each observation is
        points_2d: Kx2 observed 2D points
        verbose: Print optimization progress
        
    Returns:
        optimized_cameras: Nx9 optimized camera parameters
        optimized_points: Mx3 optimized 3D points
    """
    n_cameras = len(camera_params)
    n_points = len(points_3d)
    
    # Pack initial parameters
    x0 = np.hstack([camera_params.ravel(), points_3d.ravel()])
    
    # Build sparsity structure
    A = bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices)
    
    # Run optimization
    res = least_squares(
        bundle_adjustment_residuals, 
        x0, 
        jac_sparsity=A, 
        verbose=2 if verbose else 0, 
        x_scale='jac', 
        ftol=1e-4, 
        method='trf',
        args=(n_cameras, n_points, camera_indices, point_indices, points_2d)
    )
    
    # Unpack results
    optimized_cameras = res.x[:n_cameras * 9].reshape((n_cameras, 9))
    optimized_points = res.x[n_cameras * 9:].reshape((n_points, 3))
    
    if verbose:
        print(f"Bundle adjustment: {res.message}")
        print(f"Final cost: {res.cost:.4f}")
    
    return optimized_cameras, optimized_points


def triangulate_multiview(observations: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], 
                          K: np.ndarray) -> np.ndarray:
    """
    Triangulate a 3D point from multiple views using DLT.
    
    Args:
        observations: List of (uv, R, t) tuples for each view
                      uv: 2D point (2,)
                      R: Rotation matrix (3x3)
                      t: Translation vector (3,)
        K: Camera intrinsic matrix (3x3)
        
    Returns:
        X_world: 3D point (3,)
    """
    A = []
    
    for uv, R, t in observations:
        # Build projection matrix P = K @ [R | t]
        Rt = np.hstack([R, t.reshape(3, 1)])
        P = K @ Rt
        
        u, v = uv
        
        # Two equations per view: u*P3 - P1 = 0, v*P3 - P2 = 0
        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])
    
    A = np.array(A)
    
    # Solve A @ X = 0 using SVD
    _, _, Vt = np.linalg.svd(A)
    X_homog = Vt[-1, :]
    
    # Convert from homogeneous
    X_world = X_homog[:3] / X_homog[3]
    
    return X_world


def build_feature_tracks(images: List[np.ndarray], 
                         min_track_length: int = 3) -> Tuple[Dict, List]:
    """
    Build feature tracks across multiple images using SIFT.
    
    Args:
        images: List of N images
        min_track_length: Minimum number of images a feature must appear in
        
    Returns:
        tracks: Dict mapping track_id -> [(img_idx, keypoint_idx, uv), ...]
        all_keypoints: List of keypoints per image
    """
    sift = cv2.SIFT_create()
    
    # Detect features in all images
    all_keypoints = []
    all_descriptors = []
    
    for img in images:
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        gray = (gray * 255).astype(np.uint8) if gray.max() <= 1 else gray.astype(np.uint8)
        
        kp, desc = sift.detectAndCompute(gray, None)
        all_keypoints.append(kp)
        all_descriptors.append(desc)
    
    # Match features between consecutive pairs
    bf = cv2.BFMatcher()
    
    # Union-find structure for track building
    parent = {}  # (img_idx, kp_idx) -> (img_idx, kp_idx)
    
    def find(x):
        if parent.get(x, x) != x:
            parent[x] = find(parent[x])
        return parent.get(x, x)
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    n_images = len(images)
    for i in range(n_images - 1):
        if all_descriptors[i] is None or all_descriptors[i + 1] is None:
            continue
            
        matches = bf.knnMatch(all_descriptors[i], all_descriptors[i + 1], k=2)
        
        # Ratio test
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                union((i, m.queryIdx), (i + 1, m.trainIdx))
    
    # Group into tracks
    track_dict = {}
    for (img_idx, kp_idx) in parent.keys():
        root = find((img_idx, kp_idx))
        if root not in track_dict:
            track_dict[root] = []
        
        kp = all_keypoints[img_idx][kp_idx]
        uv = np.array([kp.pt[0], kp.pt[1]])
        track_dict[root].append((img_idx, kp_idx, uv))
    
    # Filter short tracks
    tracks = {i: track for i, (_, track) in enumerate(track_dict.items()) 
              if len(track) >= min_track_length}
    
    return tracks, all_keypoints



#followed a tutorial
#src: https://medium.com/data-science/5-step-guide-to-generate-3d-meshes-from-point-clouds-with-python-36bad397d8ba

def poisson_reconstruction(points: np.ndarray, normals: np.ndarray, depth: int = 9):
    """
    Poisson surface reconstruction.
    
    Args:
        points: Nx3 point cloud
        normals: Nx3 surface normals (required!)
        depth: Octree depth (higher = more detail, slower)
        
    Returns:
        mesh: Open3D triangle mesh
    """

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )

    # Remove low-density vertices (cleanup)
    vertices_to_remove = densities < np.quantile(densities, 0.01)
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    return mesh


# =============================================================================
# UNCALIBRATED STEREO FUNCTIONS, some are hw6
# =============================================================================
def estimate_P(uv: np.ndarray, X_world: np.ndarray) -> np.ndarray:
    """
    Estimate the projection matrix P from the given point correspondences.

    Args:
        uv (np.ndarray): image coordinates in pixels (Nx2)
        X_world (np.ndarray): world coordinates in emters (Nx3)

    Returns:
        np.ndarray: camera projection matrix (3x4)
    """
    assert uv.shape[0] == X_world.shape[0]
    assert uv.shape[1] == 2 and X_world.shape[1] == 3

    N = uv.shape[0]
    matrix_A = []
    
    for i in range(N):
        u, v = uv[i]
        x, y, z = X_world[i]
        
        # Construct two rows for matrix A
        # From the projection equation: u_tilde = P @ X_world_homogeneous
        row_1 = [0, 0, 0, 0, -x, -y, -z, -1, v*x, v*y, v*z, v]
        row_2 = [x, y, z, 1, 0, 0, 0, 0, -u*x, -u*y, -u*z, -u]
        matrix_A.append(row_1)
        matrix_A.append(row_2)
    
    matrix_A = np.array(matrix_A)
    
    # Perform SVD
    U, S, Vt = np.linalg.svd(matrix_A)
    p_vector = Vt[-1, :]
    p_matrix = p_vector.reshape(3, 4)

    return p_matrix


def reprojection_error(uv: np.ndarray, X_world: np.ndarray, P: np.ndarray) -> float:
    """
    Compute the root-mean-squared (RMS) reprojection error over all the points.

    Args:
        uv (np.ndarray): image points (Nx2)
        X_world (np.ndarray): world points (Nx3)
        P (np.ndarray): camera projection matrix (3x4)

    Returns:
        float: RMS reprojection error
    """
    N = uv.shape[0]
    u_i = uv

    # Convert world points to homogeneous coordinates
    world_homog = np.hstack([X_world, np.ones((N, 1))])
    
    # Project world points to image using P
    projected_homog = (P @ world_homog.T).T  # Nx3
    
    # Convert from homogeneous to Cartesian coordinates
    u_r = projected_homog[:, :2] / projected_homog[:, 2:3]
    
    # Compute Euclidean distance between actual and reprojected points
    errors = np.linalg.norm(u_i - u_r, axis=1)
    
    # Compute RMS error
    rms = np.sqrt(np.mean(errors**2))

    return rms


def estimate_F(uv1: np.ndarray, uv2: np.ndarray) -> np.ndarray:
    """
    Estimate the fundamental matrix mapping the points in uv1 and
    uv2. The fundamental matrix should map points in the first image (uv1) to
    lines in the second image (uv2).

    Since the fundamental matrix has arbitrary scale, it should
    be scaled such that ||f||_2 = 1.

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)

    Returns:
        np.ndarray: funadmental matrix (3x3)
    """

    assert uv1.shape[0] == uv2.shape[0]
    assert uv1.shape[1] == 2 and uv2.shape[1] == 2

    N = uv1.shape[0]
    
    # Build the constraint matrix
    # Each correspondence gives us one constraint: u2^T F u1 = 0
    # Where u1 = [u1, v1, 1] and u2 = [u2, v2, 1]
    A = []
    for i in range(N):
        u1, v1 = uv1[i]
        u2, v2 = uv2[i]
        # Row: [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]
        A.append([u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1])
    
    A = np.array(A)
    
    # Solve using SVD
    U, S, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    
    # Enforce rank-2 constraint on F
    U_f, S_f, Vt_f = np.linalg.svd(F)
    S_f[-1] = 0  # Set smallest singular value to 0
    F = U_f @ np.diag(S_f) @ Vt_f
    
    # Normalize so that ||F||_2 = 1
    F = F / np.linalg.norm(F)

    return F


def point_to_epiline(pts1: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Compute the epipolar line in the second image corresponding to each point
    in the first image.

    Args:
        pts1 (np.ndarray): points in the first image (Nx2)
        F (np.ndarray): fundamental matrix mapping points in the first image to
            lines in the second image (3x3)

    Returns:
        np.ndarray: lines in the second image (Nx3)
    """
    N = pts1.shape[0]
    
    # Convert points to homogeneous coordinates
    pts1_homog = np.hstack([pts1, np.ones((N, 1))])  # Nx3
    
    # Compute epipolar lines: l = F @ u1
    epilines = (F @ pts1_homog.T).T  # Nx3
    
    return epilines


def error_F(uv1: np.ndarray, uv2: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Compute the mean distance from epiline to point on the second image.

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)
        F (np.ndarray): fundamental matrix mapping points in the first image to
            lines in the second image (Nx3)

    Returns:
        np.ndarray: distances from epiline to point in the second image (Nx1).
    """
    N = uv1.shape[0]
    
    # Compute epipolar lines in the second image
    epilines = point_to_epiline(uv1, F)  # Nx3, where each line is [l1, l2, l3]
    
    # Convert points in second image to homogeneous coordinates
    uv2_homog = np.hstack([uv2, np.ones((N, 1))])  # Nx3
    
    # Compute distance from each point to its corresponding epiline
    # Distance = |u2^T @ l| / sqrt(l1^2 + l2^2)
    numerator = np.abs(np.sum(uv2_homog * epilines, axis=1))  # N
    denominator = np.sqrt(epilines[:, 0]**2 + epilines[:, 1]**2)  # N
    distances = numerator / denominator
    
    return distances


def estimate_F_RANSAC(
    uv1: np.ndarray, uv2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate the fundamental matrix for the two camera views using RANSAC.
    Return the estimate of F, the list of inlier indices, and the best error
    computed using error_F().

    Args:
        uv1 (np.ndarray): image points in the first image (in pixels, Nx2)
        uv2 (np.ndarray): image points in the second image (in pixels, Nx2)

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Fundamental matrix, inlier
            indices, and distance error over the inliers.
    """
    N = uv1.shape[0]
    best_F = None
    best_inliers = []
    best_error = None
    
    for iteration in range(ransac_n):
        # Randomly sample 8 point correspondences (without replacement)
        sample_indices = np.random.choice(N, 8, replace=False)
        uv1_sample = uv1[sample_indices]
        uv2_sample = uv2[sample_indices]
        
        # Estimate F from the sampled points
        F = estimate_F(uv1_sample, uv2_sample)
        
        # Compute errors for all points
        errors = error_F(uv1, uv2, F)
        
        # Identify inliers (errors below threshold)
        inliers = np.where(errors < ransac_eps)[0]
        
        # Update best model if this one has more inliers
        if len(inliers) > len(best_inliers):
            best_F = F
            best_inliers = inliers
            best_error = errors
    
    return best_F, best_inliers, best_error




def estimate_E(F: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Compute the essential matrix from the fundamental matrix and intrinsics.

    Args:
        F (np.ndarray): fundamental matrix (3x3)
        K (np.ndarray): camera intrinsics (3x3)

    Returns:
        np.ndarray: essential matrix (3x3)
    """
    # E = K^T @ F @ K
    E = K.T @ F @ K
    
    return E


def similarity_metric(window_left: np.ndarray, window_right: np.ndarray) -> float:
    """
    Compute the similarity measure between two image windows.

    Args:
        window_left (np.ndarray): left image window
        window_right (np.ndarray): right image window

    Returns:
        float: value of the similarity measure
    """
    assert window_left.shape == window_right.shape
    
    # Flatten the windows
    wl = window_left.flatten()
    wr = window_right.flatten()
    
    # Compute normalized cross-correlation
    # NCC = sum(wl * wr) / sqrt(sum(wl^2) * sum(wr^2))
    numerator = np.sum(wl * wr)
    denominator = np.sqrt(np.sum(wl**2) * np.sum(wr**2))
    
    if denominator == 0:
        return 0.0
    
    ncc = numerator / denominator
    
    return ncc


def dense_point_correspondences(
    img_left: np.ndarray,
    img_right: np.ndarray,
    F: np.ndarray,
    w: int,
    img_left_mask: np.ndarray,
) -> np.ndarray:
    """
    Find the coordinates of the point correspondence in img_right's frame for
    every point in img_left's frame.

    Args:
        img_left (np.ndarray): left image (HxW)
        img_right (np.ndarray): right image (HxW)
        F (np.ndarray): fundamental matrix mapping points in img_left to lines
            in img_right
        w (int): window size in pixels (odd number)
        img_left_mask (np.ndarray): boolean mask that is True in the foreground
            and False in the background. Only compute point correspondences in
            the foreground.

    Returns:
        np.ndarray: point correspondences in the right image for every point in
            the left image (HxWx2)
    """

    height, width = img_left.shape[:2]
    assert img_left.shape == img_right.shape

    # Ensure window size is an odd number
    if w % 2 == 0:
        w += 1
    
    half_w = w // 2
    
    # Initialize output array (row, column) format
    point_correspondences = np.zeros((height, width, 2))
    
    # Process every 2x2 block for denser point cloud
    step = 2
    
    for r in range(0, height, step):
        for c in range(0, width, step):
            # Skip if not in mask
            if not img_left_mask[r, c]:
                continue
            
            # Skip if too close to border in left image
            if r < half_w or r >= height - half_w or c < half_w or c >= width - half_w:
                continue
            
            # Get the template window from left image
            template = img_left[r - half_w:r + half_w + 1, c - half_w:c + half_w + 1]
            
            # Compute epipolar line in right image
            pt_left = np.array([[c, r]])  # (col, row) format
            epiline = point_to_epiline(pt_left, F).squeeze()  # [l1, l2, l3]
            
            # Get coordinates along the epipolar line
            line_coords = utils.compute_line_coordinates(epiline, width)  # Nx2 in (col, row) order
            
            # Find best match along epipolar line
            best_ncc = -1
            best_match = np.array([0, 0])
            
            for line_pt in line_coords:
                col_r, row_r = line_pt
                
                # Skip if too close to border in right image
                if row_r < half_w or row_r >= height - half_w or col_r < half_w or col_r >= width - half_w:
                    continue
                
                # Extract window from right image
                window_right = img_right[row_r - half_w:row_r + half_w + 1, col_r - half_w:col_r + half_w + 1]
                
                # Check window size
                if window_right.shape != template.shape:
                    continue
                
                # Compute similarity
                ncc = similarity_metric(template, window_right)
                
                if ncc > best_ncc:
                    best_ncc = ncc
                    best_match = np.array([row_r, col_r])  # (row, col) format
            
            # Store the best match
            point_correspondences[r, c] = best_match
    
    return point_correspondences


#bilateral filtering
def bilateral_filter(
    img: np.ndarray, diameter: int, sigma_b: float, sigma_s: float
) -> np.ndarray:
    """
    Applies a bilateral filter to a normalized float image.

    The bilateral filter is an edge-preserving smoothing filter. It is primarily used to remove unwanted noise in an
    image while still keeping the image sharp (in contrast to Gaussian smoothing).

    Args:
        img (np.ndarray): The source float image array, shape (HxW).
        diameter (int): Diameter of the kernel used during filtering.
        sigma_b (float): Gaussian filter standard deviation in the brightness space. A larger value of the parameter means that farther
            brightnesses within the pixel neighborhood (see sigma_s) will be mixed together, resulting in larger
            areas of semi-equal brightness.
        sigma_s (float): Gaussian filter standard deviation in the coordinate space. A larger value of the parameter means that
            farther pixels will influence each other as long as their brightnesses are close enough (see sigma_b).

    Returns:
        np.ndarray: The filtered image.
    """
    height, width = img.shape
    radius = diameter // 2
    
    # Pad the image to handle borders
    img_padded = np.pad(img, radius, mode='edge')
    
    # Initialize output
    output = np.zeros_like(img)
    
    # Pre-compute spatial Gaussian kernel
    # Create coordinate grid for the kernel
    m_coords, n_coords = np.meshgrid(
        np.arange(-radius, radius + 1),
        np.arange(-radius, radius + 1),
        indexing='ij'
    )
    
    # Spatial Gaussian: exp(-(m^2 + n^2) / (2 * sigma_s^2))
    spatial_gaussian = np.exp(-(m_coords**2 + n_coords**2) / (2 * sigma_s**2))
    
    # Process each pixel
    for i in range(height):
        for j in range(width):
            # Get the center pixel value
            center_val = img[i, j]
            
            # Extract the neighborhood window from padded image
            window = img_padded[i:i + diameter, j:j + diameter]
            
            # Compute brightness Gaussian
            # exp(-k^2 / (2 * sigma_b^2)) where k = f[m,n] - f[i,j]
            brightness_diff = window - center_val
            brightness_gaussian = np.exp(-(brightness_diff**2) / (2 * sigma_b**2))
            
            # Combine spatial and brightness Gaussians
            weights = spatial_gaussian * brightness_gaussian
            
            # Normalize weights
            W_sb = np.sum(weights)
            
            if W_sb > 0:
                # Compute filtered value
                output[i, j] = np.sum(weights * window) / W_sb
            else:
                output[i, j] = center_val
    
    return output
