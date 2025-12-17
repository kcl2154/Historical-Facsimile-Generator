import argparse
from typing import Callable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import shape_shading_functions as solutions
import utils
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage.util import random_noise

left_img_name = "face-left.png"
right_img_name = "face-right.png"
left_mask_name = "face-left-mask.png"


# --------------------------------------------------------------------------
# Challenge 1: Uncalibrated Stereo
# --------------------------------------------------------------------------
def challenge1a():
    # Load calibration points
    D = scipy.io.loadmat(utils.get_data_path("point_correspondences.mat"))
    X_world = D["X_world"]  # type:np.ndarray
    uv = D["uv"]  # type:np.ndarray

    # Estimate projection matrix
    P = solutions.estimate_P(uv, X_world)
    reproj_error = solutions.reprojection_error(uv, X_world, P)

    print("Reprojection Error: %.2fpx" % reproj_error)
    print()

    # Extract the intrinsics
    K = utils.extract_intrinsics(P)
    #print("Intrinsics: ")
    #print(K)

    np.save(utils.get_result_path("K"), K)


def challenge1b():
    # Load intrinsics from above
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray

    img_left = utils.imread(utils.get_data_path(left_img_name), rgb=True)
    img_right = utils.imread(utils.get_data_path(right_img_name), rgb=True)

    uv1, uv2 = utils.sift_matches(img_left, img_right)

    F, inlier_idx, residual = solutions.estimate_F_RANSAC(uv1, uv2)
    #print("Mean error on inliers: %.2fpx" % residual[inlier_idx].mean())
    #print("Number of inliers: %d" % len(inlier_idx))

    E = solutions.estimate_E(F, K)
    R, t = utils.extract_RT(E, K, uv1[inlier_idx, :], uv2[inlier_idx, :])

    np.savez(
        utils.get_result_path("challenge1b"),
        F=F,
        E=E,
        R=R,
        t=t,
        inlier_idx=inlier_idx,
        uv1=uv1,
        uv2=uv2,
    )



def challenge1c():
    """
    Compute dense point correspondences using template matching.
    """
    Z_MIN = 5.5  # Minimum depth
    Z_MAX = 9  # Maximum depth

    img_left = utils.imread(
        utils.get_data_path(left_img_name), normalize=True, rgb=True
    )
    img_right = utils.imread(
        utils.get_data_path(right_img_name), normalize=True, rgb=True
    )
    mask = utils.imread(utils.get_data_path(left_mask_name), cv2.IMREAD_GRAYSCALE) > 128

    # Resize right image to match left image dimensions if they differ
    if img_left.shape[:2] != img_right.shape[:2]:
        print(f"Resizing right image from {img_right.shape[:2]} to {img_left.shape[:2]}")
        img_right = cv2.resize(img_right, (img_left.shape[1], img_left.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Convert to gray scale
    img_left_gray = cv2.cvtColor(img_left, cv2.COLOR_RGB2GRAY)
    img_right_gray = cv2.cvtColor(img_right, cv2.COLOR_RGB2GRAY)

    D = np.load(utils.get_result_path("challenge1b.npz"))
    F = D["F"]  # type:np.ndarray

    pts_in_img_right = None

    # Uncomment to load dense point correspondences
    # D = np.load(utils.get_result_path("challenge1c.npz"))
    # pts_in_img_right = D["pts_in_img_right"]

    if pts_in_img_right is None:
        pts_in_img_right = solutions.dense_point_correspondences(
            img_left_gray, img_right_gray, F, solutions.window_size, mask
        )

    # Load intrinsics
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray

    # Load pose
    pose = np.load(utils.get_result_path("challenge1b.npz"))
    R, t = pose["R"], pose["t"]

    # Compute depth
    X_world, _, _ = utils.triangulate_point_cloud(
        img_left=img_left, pts_in_img_right=pts_in_img_right, K=K, R=R, t=t
    )
    depth = X_world[2, :].reshape(img_left.shape[:2])
    valid_depth_mask = mask & (depth >= Z_MIN) & (depth <= Z_MAX) & np.isfinite(depth)

    # Filter out values beyond max disparity
    depth[~valid_depth_mask] = np.nan

    # Set up visualization
    depth = utils.interpolate_2d(depth, method="linear", target="invalid")
    depth_vis = plt.cm.turbo(
        (depth - np.nanmin(depth)) / (np.nanmax(depth) - np.nanmin(depth))
    )[
        ..., :3
    ]  # ignore alpha channel
    img_left_vis = utils.gamma_correction(img_left, 3.0, 1.0)

    depth[~valid_depth_mask] = np.nan
    
    # Apply bilateral filter to smooth depth while preserving edges
    depth_for_filter = depth.copy()
    depth_for_filter[~np.isfinite(depth_for_filter)] = 0
    depth_smoothed = cv2.bilateralFilter(depth_for_filter.astype(np.float32), d=9, sigmaColor=0.3, sigmaSpace=50)
    depth[valid_depth_mask] = depth_smoothed[valid_depth_mask]
    
    np.savez(utils.get_result_path("challenge1c"), depth=depth)


def show_pointclouds(
    pointclouds: List[np.ndarray],
    colors: List[np.ndarray],
    titles: List[str],
    saveas: str,
    init_view={"elev": 0, "azim": 0, "roll": 0},
    ax_equal: bool = True,
):
    fig = plt.figure(figsize=(12, 8))

    ax0 = None
    for i, (pcd, color, title) in enumerate(zip(pointclouds, colors, titles)):
        ax = fig.add_subplot(1, len(pointclouds), i + 1, projection="3d")
        ax.scatter(*pcd.T, s=4, c=color)  # Larger points for denser appearance
        ax.axis("off")
        if ax_equal:
            ax.axis("equal")
        ax.view_init(**init_view, vertical_axis="z")
        ax.set_title(title, fontsize=10)
        if ax0 is None:
            ax0 = ax
        else:
            plt.setp(ax, xlim=ax0.get_xlim(), ylim=ax0.get_ylim(), zlim=ax0.get_zlim())

    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"{saveas}.png"),
        dpi=192,
    )
    plt.show()


def pointcloud1():
    img_left = utils.imread(
        utils.get_data_path(left_img_name), normalize=True, rgb=True
    )
    img_left = utils.gamma_correction(img_left, 3.0, 1.0)
    mask = utils.imread(utils.get_data_path(left_mask_name), cv2.IMREAD_GRAYSCALE) > 128
    K = np.load(utils.get_result_path("K.npy"))  # type:np.ndarray
    D = np.load(utils.get_result_path("challenge1c.npz"))
    depth = D["depth"]
    valid_depth_mask = mask & np.isfinite(depth)

    pcd, color = utils.depthmap_to_pointcloud(
        depth, K=K, color=img_left, mask=valid_depth_mask
    )
    
    # Filter outliers based on distance from median depth
    median_z = np.median(pcd[:, 2])
    std_z = np.std(pcd[:, 2])
    inlier_mask = np.abs(pcd[:, 2] - median_z) < 2.5 * std_z  # Keep points within 2.5 std
    pcd = pcd[inlier_mask]
    color = color[inlier_mask]
    print(f"Kept {np.sum(inlier_mask)} / {len(inlier_mask)} points after outlier filtering")

    show_pointclouds(
        pointclouds=[pcd],
        colors=[color],
        titles=[
            "Pointcloud",
        ],
        saveas="pointcloud1",
        init_view={"elev": -62, "azim": -88, "roll": 0},
    )


def challenge2a(
    DIAMETER,
    SIGMA_S,
    SIGMA_B,
):
    """
    Apply bilateral filtering to an RGB image.
    """

    # Load image data
    img = utils.imread(
        utils.get_data_path("blocks-img.png"),
        normalize=True,
        rgb=True,
        flag=cv2.IMREAD_GRAYSCALE,
    )
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = random_noise(img, mode="poisson")

    # RGB display images
    print(
        f"running bilateral filter on grayscale image with (diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B}))"
    )
    img_filtered = solutions.bilateral_filter(
        img.astype(np.float32),
        diameter=DIAMETER,
        sigma_b=SIGMA_B,
        sigma_s=SIGMA_S,
    )
    img_blurred = cv2.GaussianBlur(
        img,
        (DIAMETER, DIAMETER),
        SIGMA_S,
    )


def challenge2b(
    DIAMETER,
    SIGMA_S,
    SIGMA_B,
    verbose=False,
    savefile="challenge2b",
):
    """
    Apply bilateral filtering to a depth map.
    """

    Z_MIN = 0.25  # Minimum depth
    Z_MAX = 0.4  # Maximum depth

    # Load image data
    depth = np.load(utils.get_data_path("blocks-depth.npy"))
    depth_gt = np.load(utils.get_data_path("blocks-depth-gt.npy"))

    # Filter
    print(
        f"running bilateral filter on depth map with (diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B}))"
    )
    depth_filtered = solutions.bilateral_filter(
        depth,
        diameter=DIAMETER,
        sigma_s=SIGMA_S,
        sigma_b=SIGMA_B,
    )
    depth_blurred = cv2.GaussianBlur(
        depth,
        (DIAMETER, DIAMETER),
        SIGMA_S,
    )

    # Compute errors
    if verbose:
        filtered_error = np.abs(depth_filtered - depth_gt)
        blurred_error = np.abs(depth_blurred - depth_gt)
        filtered_error_mae = filtered_error.mean()
        blurred_error_mae = blurred_error.mean()
        MIN_ERROR = np.nanmin((filtered_error, blurred_error))
        MAX_ERROR = np.nanmax((filtered_error, blurred_error))
        print(f"Bilateral filter depth MAE [m]: {filtered_error_mae:0.2E}")
        print(f"Gaussian filter depth MAE [m]: {blurred_error_mae:0.2E}")

    # Plotting
    img = utils.imread(
        utils.get_data_path("blocks-img.png"),
        normalize=True,
        rgb=True,
    )

    layout = [
        ["img", "img", "img"],
        ["noisy", "filtered", "blurred"],
    ]
    if verbose:
        layout.append(["clean", "filtered_error", "blurred_error"])
    fig, axes = plt.subplot_mosaic(
        layout,
        layout="tight",
        figsize=(14, 6),
    )

    axes["img"].imshow(img)
    im2 = axes["noisy"].imshow(depth, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    im3 = axes["filtered"].imshow(depth_filtered, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    im4 = axes["blurred"].imshow(depth_blurred, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
    if verbose:
        im5 = axes["clean"].imshow(depth_gt, cmap="turbo", vmin=Z_MIN, vmax=Z_MAX)
        im6 = axes["filtered_error"].imshow(
            filtered_error, cmap="turbo", vmin=MIN_ERROR, vmax=MAX_ERROR
        )
        im7 = axes["blurred_error"].imshow(
            blurred_error, cmap="turbo", vmin=MIN_ERROR, vmax=MAX_ERROR
        )

    divider2 = make_axes_locatable(axes["noisy"])
    divider3 = make_axes_locatable(axes["filtered"])
    divider4 = make_axes_locatable(axes["blurred"])
    if verbose:
        divider5 = make_axes_locatable(axes["clean"])
        divider6 = make_axes_locatable(axes["filtered_error"])
        divider7 = make_axes_locatable(axes["blurred_error"])

    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    cax4 = divider4.append_axes("right", size="5%", pad=0.05)
    if verbose:
        cax5 = divider5.append_axes("right", size="5%", pad=0.05)
        cax6 = divider6.append_axes("right", size="5%", pad=0.05)
        cax7 = divider7.append_axes("right", size="5%", pad=0.05)

    cbar2 = plt.colorbar(im2, cax=cax2)
    cbar3 = plt.colorbar(im3, cax=cax3)
    cbar4 = plt.colorbar(im4, cax=cax4)
    if verbose:
        cbar5 = plt.colorbar(im5, cax=cax5)
        cbar6 = plt.colorbar(im6, cax=cax6)
        cbar7 = plt.colorbar(im7, cax=cax7)

    cbar2.set_label("Depth [m]", rotation=270, labelpad=15)
    cbar3.set_label("Depth [m]", rotation=270, labelpad=15)
    cbar4.set_label("Depth [m]", rotation=270, labelpad=15)
    if verbose:
        cbar5.set_label("Depth [m]", rotation=270, labelpad=15)
        cbar6.set_label("Abs. Error [m]", rotation=270, labelpad=15)
        cbar7.set_label("Abs. Error [m]", rotation=270, labelpad=15)

    axes["img"].set_title("Image", fontsize=10)
    axes["noisy"].set_title("Noisy Depth", fontsize=10)
    axes["filtered"].set_title(
        f"Bilateral Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S}, sigma_b={SIGMA_B})",
        fontsize=10,
    )
    axes["blurred"].set_title(
        f"Gaussian Filter\n(diameter={DIAMETER}, sigma_s={SIGMA_S})",
        fontsize=10,
    )
    if verbose:
        axes["clean"].set_title("Clean Depth", fontsize=10)
        axes["filtered_error"].set_title(
            f"Bilateral Filter Error\n(MAE={filtered_error_mae:0.2E})",
            fontsize=10,
        )
        axes["blurred_error"].set_title(
            f"Gaussian Filter Error\n(MAE={blurred_error_mae:0.2E})",
            fontsize=10,
        )

    axes["img"].axis("off")
    axes["noisy"].axis("off")
    axes["filtered"].axis("off")
    axes["blurred"].axis("off")
    if verbose:
        axes["clean"].axis("off")
        axes["filtered_error"].axis("off")
        axes["blurred_error"].axis("off")

    fig.tight_layout()
    fig.savefig(
        utils.get_result_path(f"{savefile}.png"),
        dpi=192,
    )
    #plt.show()

    # Output data
    np.savez(
        utils.get_result_path(savefile),
        depth=depth,
        depth_filtered=depth_filtered,
        depth_blurred=depth_blurred,
    )

if __name__ == "__main__":
    import sys
    
    # Parse command line argument
    mode = sys.argv[1] if len(sys.argv) > 1 else "stereo"
    
    if mode == "stereo":
        # Original stereo pipeline (fast parts only)
        print("Running stereo pipeline...")
        challenge1a()  
        challenge1b()  
        # challenge1c()  
        # pointcloud1()  # Requires challenge1c
        
    elif mode == "uncalibrated_stereo":
        # Full stereo pipeline (includes slow dense matching)
        challenge1a()
        challenge1b()
        challenge1c()  # SLOW
        pointcloud1()
        
    elif mode == "photogrammetry":
        # Photogrammetry pipeline
        # Optional: specify input folder as second argument
        input_folder = sys.argv[2] if len(sys.argv) > 2 else "photogrammetry_input"
        
        # Run photogrammetry
        print(f"Using input folder: data/{input_folder}/")
        photogrammetry_main(input_folder=input_folder)
        
    else:
        print("Usage: python shape_executable.py [mode]")
        print("Modes:")
        print("  stereo       - Run fast stereo parts (default)")
        print("  uncalibrated_stereo  - Run uncalibrated stereo")
        print("  photogrammetry - Run photogrammetry pipeline")
