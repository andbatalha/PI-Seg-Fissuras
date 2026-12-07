import numpy as np
from .classes import DamageClass


def create_binary_mask(label, damage_class=DamageClass.CRACK):
    if damage_class not in (DamageClass.BACKGROUND, DamageClass.CRACK):
        raise ValueError(f'Classe inválida: {damage_class}')
    if not set(map(int, np.unique(label))).issubset({0, 1, 255}):
        raise ValueError('Label deve conter valores binários 0/1 ou 0/255')
    return (label != 0).astype(np.uint8) if damage_class == DamageClass.CRACK else (label == 0).astype(np.uint8)
