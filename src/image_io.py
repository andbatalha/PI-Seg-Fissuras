import cv2
import numpy as np


def read_image_file(path, flags):
    """Decode an image from a Unicode path, returning None for invalid data."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, flags)
    except cv2.error:
        return None
