"""Edge preserving grayscale filters for E06.4."""
import cv2
import numpy as np


def filter_gray(gray, params):
    kind = params['filter']
    if kind == 'bilateral':
        return cv2.bilateralFilter(gray, params['diameter'], params['sigma_color'],
                                   params['sigma_space'], borderType=cv2.BORDER_REFLECT_101)
    if kind == 'median':
        return cv2.medianBlur(gray, params['kernel_size'])
    if kind != 'guided':
        raise ValueError(f'Filtro desconhecido: {kind}')
    radius, epsilon = params['radius'], float(params['epsilon'])
    if not isinstance(radius, int) or radius < 0 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('O Guided Filter exige radius inteiro não negativo e epsilon positivo e finito')
    image = gray.astype(np.float64) / 255
    size = 2 * radius + 1

    def mean(values):
        return cv2.boxFilter(values, -1, (size, size), normalize=True,
                             borderType=cv2.BORDER_REFLECT_101)

    local_mean = mean(image)
    variance = np.maximum(mean(image * image) - local_mean**2, 0)
    a = variance / (variance + epsilon)
    b = (1 - a) * local_mean
    filtered = mean(a) * image + mean(b)
    return np.clip(np.rint(filtered * 255), 0, 255).astype(np.uint8)
