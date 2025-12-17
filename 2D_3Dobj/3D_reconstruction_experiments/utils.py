import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy
import skimage.draw
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from scipy import interpolate

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def print_banner(s: str = ""):
    """
    Print a banner to stdout.

    Args:
        s (str): Banner heading.
    """
    if s:
        print(s)
    try:
        banner_width = int(os.popen("stty size", "r").read().split()[-1])
    except IndexError:
        banner_width = 30
    print("=" * banner_width)


def get_data_path(filename: str) -> str:
    """
    Return the path to a data file.

    Args:
        filename (str): Name of the file.

    Returns:
        str: The absolute path to the file.
    """
    return str((DATA_DIR / filename).resolve())


def get_result_path(filename: str) -> str:
    """
    Return the path to a data file.

    Args:
        filename (str): Name of the file.

    Returns:
        str: The absolute path to the file.
    """
    return str((RESULTS_DIR / filename).resolve())


def imread(
    path: str, flag: int = cv2.IMREAD_COLOR, rgb: bool = False, normalize: bool = False
) -> np.ndarray:
    """
    Read an image from a file.

    Args:
        path (str): Path to the image.
        flag (int, optional): Image read flag passed to cv2.imread. Defaults to cv2.IMREAD_COLOR.
        rgb (bool, optional): Whether to read the image as BGR (rgb=False) or RGB (rgb=True).
            Defaults to False.
        normalize (bool, optional): Normalize the image to the range [0, 1]. Defaults to False.

    Raises:
        FileNotFoundError: If the filepath could not be found.

    Returns:
        np.ndarray: The image as a multidimensional array.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"File not found: {path}")
    img = cv2.imread(str(path), flag)

    if rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if normalize:
        img = img.astype(np.float32) / 255
    return img


def imread_alpha(path: str, normalize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read an image from a file.
    Use this function when the image contains an alpha channel. That channel
    is returned separately.

    Args:
        path (str): Path to the image.
        normalize (bool, optional): Normalize the image to the range [0, 1]. Defaults to False.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple of the image and alpha channel.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if normalize:
        img = img.astype(np.float32) / 255

    alpha = img[:, :, -1]
    img = img[:, :, :-1]

    return img, alpha


def imshow(img: np.ndarray, title: str = None, flag: int = cv2.COLOR_BGR2RGB):
    """
    Display an image in a windowed viewer.

    Args:
        img (np.ndarray): Input image.
        title (str, optional): Title of the window. Defaults to None.
        flag (int, optional): cv2.cvtColor flag. Defaults to cv2.COLOR_BGR2RGB.
    """
    plt.figure()
    if flag is not None:
        if img.dtype == np.float64:
            img = img.astype(np.float32)
        img = cv2.cvtColor(img, flag)
    plt.imshow(img)
    plt.axis("off")
    if title is not None:
        plt.title(title)
    plt.show()


def imwrite(path: str, img: np.ndarray, flag: Optional[int] = None):
    """
    Write an image to a file.

    Args:
        path (str): Path to save the image to.
        img (np.ndarray): The input image.
        flag (Optional[int], optional): cv2.cvtColor flag. Defaults to None.
    """
    assert type(img) == np.ndarray
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (img * 255).astype(np.uint8)
    if flag is not None:
        img = cv2.cvtColor(img, flag)
    cv2.imwrite(str(path), img)


def extract_intrinsics(P: np.ndarray) -> np.ndarray:
    """
    Extract the intrinsic matrix, K, from the projection matrix, P.

    Args:
        P (np.ndarray): projection matrix (3x4)

    Returns:
        np.ndarray: intrinsic matrix (3x3)
    """
    K = scipy.linalg.cholesky(P[:, :3].T @ P[:, :3], lower=False)
    K /= K[-1, -1]
    return K


def extract_RT(
    E: np.ndarray, K: np.ndarray, uv1: np.ndarray, uv2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract the rotation matrix and translation vector from the essential
    matrix.

    Args:
        E (np.ndarray): essential matrix (3x3)
        K (np.ndarray): intrinsic matrix (3x3)
        uv1 (np.ndarray): points in left image (Nx2)
        uv2 (np.ndarray): points in right image (Nx2)

    Returns:
        Tuple[np.ndarray, np.ndarray]: rotation matrix (3x3),
            translation vector (3x1)
    """
    _, R, t, _ = cv2.recoverPose(E, uv1, uv2, K)
    assert np.allclose(np.linalg.norm(t), 1)
    return R, t


def sift_matches(img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Obtain point correspondence using SIFT features.

    Args:
        img1 (np.ndarray): First image.
        img2 (np.ndarray): Second image.

    Returns:
        Tuple[np.ndarray, np.ndarray]: src_points (Nx2) of points in img1,
            dst_points (Nx2) correspondences in img2.
    """
    if img1.dtype == np.float64 or img1.dtype == np.float32:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype == np.float64 or img2.dtype == np.float32:
        img2 = (img2 * 255).astype(np.uint8)

    sift = cv2.SIFT_create()

    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.8 * n.distance:
            good.append([m])

    src_pts = np.asarray([kp1[good[i][0].queryIdx].pt for i in range(len(good))])
    dest_pts = np.asarray([kp2[good[i][0].trainIdx].pt for i in range(len(good))])

    return src_pts, dest_pts


def show_correspondences(
    src_img: np.ndarray,
    dest_img: np.ndarray,
    src_pts: np.ndarray,
    dest_pts: np.ndarray,
    title: Optional[str] = None,
    show_every_n: int = 1,
) -> Figure:
    """
    Visualize correspondences between two images by plotting both images
    side-by-side and drawing lines between each point correspondence.

    Since the correspondences may be dense, show_every_n controls how many
    point correspondences to show.

    Args:
        src_img (np.ndarray): Source image.
        dest_img (np.ndarray): Destination image.
        src_pts (np.ndarray): Point correspondences in the source image (Nx2).
        dest_pts (np.ndarray): Point correspondences in the destination image (Nx2).
        title (Optional[str], optional): Window title. Defaults to None.
        show_every_n (int, optional): How many points to show. Defaults to 1.

    Returns:
        Figure
    """
    assert src_pts.shape[0] == dest_pts.shape[0]
    assert src_pts.shape[1] == 2 and dest_pts.shape[1] == 2

    N = src_pts.shape[0]

    fig, ax = plt.subplots()
    plt.axis("off")

    padding = 80
    ax.imshow(
        np.hstack(
            (src_img, np.full((src_img.shape[0], padding, 3), 1, np.float32), dest_img)
        )
    )
    t = src_img.shape[1] + padding
    for i in range(0, N, show_every_n):
        # Draw line
        xs = src_pts[i, :]
        xd = dest_pts[i, :]
        ax.plot([xs[0], xd[0] + t], [xs[1], xd[1]], "r-", linewidth=0.75)

    if title is not None:
        plt.title(title)

    return fig


def draw_line(ax: Axis, line: np.ndarray, img_size: Tuple[int, int]):
    """
    Draw a line onto a plot Axis.

    Args:
        ax (Axis): Matplotlib Axis to draw the line onto.
        line (np.ndarray): Line coorindates.
        img_size (Tuple[int, int]): Shape of the image (H, W)
    """
    width = img_size[1]
    X = np.asarray(
        [[0, -line[2] / line[1]], [width, -(line[2] + line[0] * width) / line[1]]]
    )
    ax.plot(X[:, 0], X[:, 1], color="#009dff", linewidth=2)


def compute_line_coordinates(line: np.ndarray, img_width: int) -> np.ndarray:
    """
    Compute the pixel coordinates that a line passes through in the image.

    Args:
        line (np.ndarray): 3x1 vector of the line in homogeneous coordinates
        img_width (int): image width in pixels

    Returns:
        np.ndarray: Nx2 array of pixel coordinates in the image in (column, row) order
    """

    X0 = np.round(np.asarray([0, -line[2] / line[1]])).astype(int)
    X1 = np.round(
        np.asarray([img_width, -(line[2] + line[0] * img_width) / line[1]])
    ).astype(int)
    line_points = skimage.draw.line(X0[1], X0[0], X1[1], X1[0])
    line_points = np.stack(line_points).T[..., ::-1]  # N x 2
    line_points = line_points[np.all(line_points >= 0, axis=1)]
    return line_points


def triangulate_point_cloud(
    img_left: np.ndarray,
    pts_in_img_right: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a pointcloud from stereo correspondences.

    Args:
        img_left (np.ndarray): Left camera image.
        pts_in_img_right (np.ndarray): Corresponding points in the right image.
        K (np.ndarray): Camera intrinsic matrix.
        R (np.ndarray): Relative extrinsic rotation matrix (left to right).
        t (np.ndarray): Relative extrinsic translation vector (left to right).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Pointcloud, points in left image, points in right image.
    """
    r_left, c_left = np.meshgrid(
        np.arange(img_left.shape[0]), np.arange(img_left.shape[1]), indexing="ij"
    )
    pts_in_img_left = np.stack((r_left.ravel(), c_left.ravel()))  # row, column
    pts_in_img_right = np.transpose(pts_in_img_right, (2, 0, 1)).reshape(
        2, -1
    )  # row, column

    P_left = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P_right = K @ np.hstack((R, t))
    X_world = cv2.triangulatePoints(
        P_left,
        P_right,
        np.flipud(pts_in_img_left.astype(np.float32)),  # flip row, column -> x, y
        np.flipud(pts_in_img_right.astype(np.float32)),
    )
    X_world = X_world[:3] / X_world[3]

    return X_world, pts_in_img_left, pts_in_img_right


def interpolate_2d(
    a: np.ndarray, method: str = "linear", downsample: int = 1, target: str = "invalid"
) -> np.ndarray:
    """
    Resample a 2D array that includes missing values.

    Args:
        a (np.ndarray): Array to resample.
        method (str, optional): `scipy.interpolate.griddata` interpolation method to use.
            Options: {'linear', 'nearest', 'cubic'}. Defaults to "linear".
        downsample (int, optional): Downsampling factor to use for fitting the data.
            Defaults to 1.
        target (str, optional): Which pixels to resample. Options: {'invalid', 'all'}.
            Defaults to "invalid".

    Raises:
        Exception: If incorrect target parameter provided.

    Returns:
        np.ndarray: Resampled version of the input array.
    """
    x = np.arange(0, a.shape[1])
    y = np.arange(0, a.shape[0])
    x_subsample = np.arange(0, a.shape[1], downsample)
    y_subsample = np.arange(0, a.shape[0], downsample)

    # mask invalid values
    xx, yy = np.meshgrid(x, y)
    xx_subsample, yy_subsample = np.meshgrid(x_subsample, y_subsample)
    a = np.ma.masked_invalid(a)
    a_subsample = np.ma.masked_invalid(a[yy_subsample, xx_subsample])

    # get valid values
    x_valid = xx_subsample[~a_subsample.mask]
    y_valid = yy_subsample[~a_subsample.mask]
    a_valid = a_subsample[~a_subsample.mask]

    # interpolate invalid values
    if target == "invalid":
        a.data[a.mask] = interpolate.griddata(
            (x_valid, y_valid), a_valid.ravel(), (xx[a.mask], yy[a.mask]), method=method
        )
        return a.data

    elif target == "all":
        return interpolate.griddata(
            (x_valid, y_valid), a_valid.ravel(), (xx, yy), method=method
        )

    else:
        raise Exception(f"Invalid target type: {target}")


def gamma_correction(image: np.ndarray, gamma: float, max_value: float) -> np.ndarray:
    """
    Image gamma correction.

    Args:
        image (np.ndarray): Input image.
        gamma (float): Gamma value.
        max_value (float): Max brightness value.

    Returns:
        np.ndarray: Gamma corrected image.
    """
    return (image / np.nanmax(image, axis=(0, 1))) ** (1 / gamma) * max_value


def depthmap_to_pointcloud(
    depth: np.ndarray,
    K: np.ndarray,
    color: Optional[np.ndarray] = None,
    mask: np.ndarray = None,
    depth_along: str = "axis",
) -> np.ndarray:
    """
    Convert a uvd depth map to a xyz pointcloud.

    Args:
        depth (np.ndarray): uvd depth map.
        K (np.ndarray): The camera intrinsics matrix.
        color (np.ndarray): Associated color values for each depth point.
        mask (np.ndarray, optional): Points to include in the conversion -- if none includes all. Defaults to None.
        depth_along (str): Whether the depth values are along the z-axis or along a ray from the camera piercing point.
            Choices={axis, ray}.

    Returns:
        Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]: The xyz pointcloud (and color values, if they are inputted).
    """
    # Apply masking
    if mask is not None:
        if len(mask.shape) == 3:
            mask = mask.all(axis=2)
        mask = mask.astype(float)
        mask[mask == 0] = np.nan
        depth = depth.copy()
        depth *= mask

    # Get intrinsic parameters
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # Represent (h, w) depth map as (N, 3) where the 3 elements are the pixel coords and value
    v, u = (
        np.stack(
            np.meshgrid(
                np.arange(depth.shape[0]), np.arange(depth.shape[1]), indexing="xy"
            ),
            axis=-1,
        )
        .reshape(-1, 2)
        .T
    )
    d = depth[tuple([v, u])]

    # Filter valid points in depthmap
    valid_idx = (d >= 0) & np.isfinite(d)
    u, v, d = u[valid_idx], v[valid_idx], d[valid_idx]

    # Convert uvd -> xyz
    x_over_z = (u - cx) / fx
    y_over_z = (v - cy) / fy

    if depth_along == "ray":
        z = d / np.sqrt(1.0 + x_over_z**2 + y_over_z**2)
    elif depth_along == "axis":
        z = d
    else:
        raise Exception(f"Incorrect input for argument depth_along={depth_along}")

    x = x_over_z * z
    y = y_over_z * z
    xyz = np.hstack((x[..., None], y[..., None], z[..., None]))

    if color is not None:
        if len(color.shape) > 2:
            color = color[(v, u)]
        elif len(color.shape) == 2:
            color = color[(v, u)][..., None]
        else:
            raise Exception("Unknown image shape.")
        return xyz, color
    else:
        return xyz
