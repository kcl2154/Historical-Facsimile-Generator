import argparse
from pathlib import Path
from typing import Callable, List, Tuple
import glob

import cv2
import matplotlib.pyplot as plt
import numpy as np
# import stitch_methods as solutions
from stitch_methods import stitch_imgs
import stitch_methods as solutions
import utils
from utils import *
import os

"""
Executable file for image stitch
"""


def stitching_pipeline():
    imgs = []
    file_dir = "data/mfa/*.png"
    files = glob.glob(file_dir)
    for fname in files:
        img = imread(fname, normalize=True)
        imgs.append(img)
    # Stitch images
    panorama = stitch_imgs(imgs)
    panorama = np.clip(panorama, 0, 1)

    utils.imshow(panorama)
    utils.imwrite(utils.get_result_path("1e.png"), panorama)
    return panorama


def stitchpanorama():
    # Panorama on your own images.
    panorama = solutions.build_your_own_panorama()

    panorama = np.clip(panorama, 0, 1)
    utils.imshow(panorama, flag=None) #comment this out at the end
    utils.imwrite(utils.get_result_path("facsimile_POST_IMG_STITCH__.png"), panorama, flag=cv2.COLOR_RGB2BGR)

if __name__ == "__main__":
    
    #stitching_pipeline()
    stitchpanorama()
