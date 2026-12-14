import cv2
import numpy as np

from ..image_io import read_image_file


def _load_required(path, flags, error_message):
    try:
        image = read_image_file(path, flags)
    except OSError as error:
        raise FileNotFoundError(error_message) from error
    if image is None:
        raise FileNotFoundError(error_message)
    return image


def load_image(image_path):
    image = _load_required(
        image_path, cv2.IMREAD_COLOR, f'Não foi possível abrir a imagem: {image_path}'
    )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f'Imagem fora do contrato RGB uint8 HxWx3: {image_path}')
    return image


def load_label(label_path):
    """Load a grayscale mask and map its nonzero pixels to Crack=1."""
    label = _load_required(
        label_path, cv2.IMREAD_GRAYSCALE, f'Não foi possível abrir a máscara: {label_path}'
    )
    values = np.unique(label)
    if not set(map(int, values)).issubset({0, 1, 255}):
        raise ValueError(f'Valores inesperados na máscara {label_path}: {values}')
    return (label != 0).astype(np.uint8)


def load_sample(image_path, mask_path=None, category=None):
    """Return RGB uint8 image and binary uint8 ground truth."""
    image = load_image(image_path)
    if category == 'negative':
        if mask_path:
            raise ValueError('Imagem negativa não deve ter máscara associada')
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
    elif category == 'positive':
        if not mask_path:
            raise FileNotFoundError(f'Imagem positiva sem máscara: {image_path}')
        mask = load_label(mask_path)
    else:
        raise ValueError("category deve ser 'positive' ou 'negative'")
    if mask.shape != image.shape[:2]:
        raise ValueError(f'Dimensões incompatíveis: imagem {image.shape[:2]}, máscara {mask.shape}')
    if not set(map(int, np.unique(mask))).issubset({0, 1}):
        raise ValueError('Ground truth deve conter somente 0 e 1')
    return image, mask
