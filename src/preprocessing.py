"""Operações binárias e em escala de cinza dos métodos finais."""
import cv2
import numpy as np


def grayscale(image_rgb):
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError('Esperada imagem RGB HxWx3')
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def gaussian(gray, sigma):
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=float(sigma))


def otsu_dark(gray):
    threshold, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return mask.astype(np.uint8), float(threshold)


def otsu_histogram(sample):
    """Mesmo Otsu inteiro usado no diferencial mediano histórico."""
    if not sample.size:
        return None
    histogram = np.bincount(sample.ravel())
    if np.count_nonzero(histogram) < 2:
        return None
    mass = np.cumsum(histogram, dtype=np.float64)
    moment = np.cumsum(histogram * np.arange(histogram.size), dtype=np.float64)
    valid = (mass > 0) & (mass < mass[-1])
    numerator = moment[valid] - mass[valid] * (moment[-1] / mass[-1])
    score = numerator**2 / (mass[valid] * (mass[-1] - mass[valid]))
    return int(np.flatnonzero(valid)[np.argmax(score)])


def filter_area(mask, minimum, connectivity):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    accepted = (stats[:, cv2.CC_STAT_AREA] >= minimum).astype(np.uint8)
    accepted[0] = 0
    return accepted[labels]


def reconstruct(marker, support, connectivity, max_steps=None):
    """Reconstrução geodésica limitada ou até a estabilidade."""
    strong = np.asarray(marker, dtype=bool)
    weak = np.asarray(support, dtype=bool) | strong
    if not strong.any():
        return strong
    if max_steps is None:
        count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=connectivity)
        selected = np.zeros(count, dtype=bool)
        selected[labels[strong]] = True
        return selected[labels]
    kernel = np.ones((3, 3), np.uint8)
    current = strong
    for steps in range(max_steps + 1):
        following = (cv2.dilate(current.astype(np.uint8), kernel) != 0) & weak
        if np.array_equal(current, following) or steps == max_steps:
            return current
        current = following
