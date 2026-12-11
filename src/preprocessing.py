"""Image preparation operations for classical crack segmentation."""
import cv2
import numpy as np
from skimage.filters import frangi


def grayscale(image_rgb):
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError('Esperada imagem RGB HxWx3')
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def gaussian(gray, sigma=2.0):
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=float(sigma))


def clahe(gray, clip_limit=2.0, tile_grid=(8, 8)):
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid)).apply(gray)


def black_hat(gray, kernel_size=15):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)


def gabor(gray, ksize=21, sigma=4.0, lambd=10.0, gamma=0.5, orientations=8):
    responses = []
    for theta in np.linspace(0, np.pi, int(orientations), endpoint=False):
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, cv2.CV_32F)
        responses.append(np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel)))
    response = np.maximum.reduce(responses)
    return cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def frangi_response(gray, sigmas=(1, 2, 3), alpha=0.5, beta=0.5, gamma=None):
    response = frangi(gray.astype(np.float32) / 255.0,
                      sigmas=tuple(sigmas), alpha=alpha, beta=beta, gamma=gamma, black_ridges=True)
    response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
    if response.max() <= response.min():
        return np.zeros(gray.shape, dtype=np.uint8)
    return cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def m2gld(gray, adjustment_ratio=2.0, margin=0.5):
    values = gray.astype(np.float32)
    minimum, maximum = float(values.min()), float(values.max())
    threshold = minimum + float(margin) * (maximum - minimum)
    adjusted = np.where(values > threshold,
                        np.minimum(maximum, values * adjustment_ratio),
                        np.maximum(minimum, values / adjustment_ratio))
    return np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)


def otsu_dark(image):
    threshold, mask = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return mask.astype(np.uint8), float(threshold)


def otsu_bright(image):
    threshold, mask = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask.astype(np.uint8), float(threshold)


def filter_components(mask, min_area=1, min_axis_ratio=None, connectivity=8,
                      geometric_mode=None, high_area=None, low_area=None,
                      return_details=False):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    # Group foreground coordinates once instead of scanning HxW per component.
    flat_labels = labels.ravel()
    positions = np.flatnonzero(flat_labels)
    order = np.argsort(flat_labels[positions], kind='stable')
    positions = positions[order]
    sizes = np.bincount(flat_labels, minlength=count)
    boundaries = np.concatenate(([0], np.cumsum(sizes[1:])))
    accepted = np.zeros(count, dtype=np.uint8)
    kept = []
    details = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        needs_ratio = geometric_mode is not None and area >= int(low_area if geometric_mode == 'or' else min_area)
        if geometric_mode == 'or' and area >= int(high_area) and not return_details:
            needs_ratio=False
        if min_axis_ratio is not None and area >= int(min_area) and not (
                geometric_mode == 'or' and area >= int(high_area) and not return_details):
            needs_ratio = True
        ratio = None
        major_length = minor_length = None
        if needs_ratio:
            coords = positions[boundaries[label-1]:boundaries[label]]
            ys, xs = np.divmod(coords, mask.shape[1])
            if len(xs) < 2:
                ratio = float('inf')
                major_length = minor_length = 0.0
            else:
                covariance = np.cov(np.column_stack((xs, ys)), rowvar=False)
                eigenvalues = np.linalg.eigvalsh(covariance)
                # Degenerate minor axis is represented as infinity, matching B00.08.
                ratio = float(np.sqrt(max(eigenvalues[-1], 0) / max(eigenvalues[0], 1e-12)))
                major_length = float(4*np.sqrt(max(eigenvalues[-1],0)))
                minor_length = float(4*np.sqrt(max(eigenvalues[0],0)))
        area_keep = area >= int(min_area)
        ratio_keep = min_axis_ratio is None or (ratio is not None and ratio >= float(min_axis_ratio))
        reason = 'area' if area_keep else 'below_min_area'
        if geometric_mode == 'and':
            accepted_component = area_keep and ratio_keep
            reason = 'kept' if accepted_component else ('below_min_area' if not area_keep else 'axis_ratio')
        elif geometric_mode == 'or':
            high_keep = area >= int(high_area)
            low_keep = area >= int(low_area) and ratio_keep
            accepted_component = high_keep or low_keep
            reason = 'high_area' if high_keep else ('geometry' if low_keep else ('below_low_area' if area < int(low_area) else 'axis_ratio'))
        else:
            accepted_component = area_keep and ratio_keep
            reason = 'kept' if accepted_component else ('below_min_area' if not area_keep else 'axis_ratio')
        details.append({'label':label,'area':area,'axis_ratio':ratio,
                        'major_axis_length':major_length,'minor_axis_length':minor_length,
                        'kept':bool(accepted_component),'reason':reason})
        if accepted_component:
            accepted[label] = 1
            kept.append({'label': label, 'area': area, 'axis_ratio': ratio})
    return accepted[labels], (details if geometric_mode is not None and return_details else kept)
