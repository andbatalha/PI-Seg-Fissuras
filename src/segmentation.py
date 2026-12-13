"""Baseline B00.10 (E02.6-11) e método proposto E10.1-B-02."""
from copy import deepcopy

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .preprocessing import filter_area, gaussian, grayscale, otsu_dark, otsu_histogram, reconstruct

BASELINE = 'B00.10'
PROPOSED = 'E10.1-B-02'
METHODS = {BASELINE:'Baseline', PROPOSED:'Método proposto'}
_BASELINE_PARAMETERS = {'sigma':6, 'contrast_offset':35, 'min_area':4096, 'connectivity':8}
_PROPOSED_PARAMETERS = {
    'radius':4, 'group':'B',
    'hysteresis':{'strategy':'A', 'seed_method':BASELINE, 'seed_reference':'E02.6-11',
                  'seed_parameters':_BASELINE_PARAMETERS, 'threshold_delta':5, 'max_steps':32, 'connectivity':8},
    'median':{'detail_sigma':0, 'median_kernel_size':255, 'threshold_mode':'above_mean',
              'min_area':4096, 'connectivity':8},
    'selection':[256,.25],
}


def method_parameters(method):
    return deepcopy({BASELINE:_BASELINE_PARAMETERS, PROPOSED:_PROPOSED_PARAMETERS}[method])


def baseline(image):
    params = _BASELINE_PARAMETERS
    gray = grayscale(image)
    smooth = gaussian(gray, params['sigma'])
    otsu, threshold = otsu_dark(smooth)
    contrast_threshold = float(np.median(smooth)) - params['contrast_offset']
    contrast = (smooth.astype(np.int16) < contrast_threshold).astype(np.uint8)
    candidate = otsu & contrast
    seed = filter_area(candidate, params['min_area'], params['connectivity'])
    return seed, gray, smooth, otsu, contrast, candidate, threshold, contrast_threshold


def median_evidence(image, params):
    # The historical detail sigma is zero, so detail is the unblurred grayscale.
    detail = grayscale(image)
    background = cv2.medianBlur(detail, params['median_kernel_size'])
    signed = background.astype(np.int16) - detail.astype(np.int16)
    differential = np.maximum(signed, 0).astype(np.uint8)
    sample = differential[differential > float(differential.mean())]
    threshold = otsu_histogram(sample)
    candidate = np.zeros_like(detail) if threshold is None else (differential > threshold).astype(np.uint8)
    return filter_area(candidate, params['min_area'], params['connectivity']) != 0


def structural_selection(candidate, evidence, thresholds):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    skeleton = skeletonize(candidate, method='zhang')
    areas = stats[:,cv2.CC_STAT_AREA].astype(np.int64)
    lengths = np.bincount(labels[skeleton], minlength=count)
    areas[0] = lengths[0] = 0
    shared = np.bincount(labels[evidence], minlength=count)
    support = np.divide(shared, areas, out=np.zeros(len(areas)), where=areas != 0)
    structural, supported = lengths >= thresholds[0], support >= thresholds[1]
    structural[0] = supported[0] = False
    accepted = structural | supported
    return accepted[labels].astype(np.uint8), (areas,lengths,shared,support,structural,supported,accepted), labels


def segment(image, method, return_intermediates=False):
    """Segmenta RGB uint8 e entrega uma máscara uint8 com valores 0 e 1."""
    if method not in METHODS:
        raise ValueError(f'Método desconhecido: {method}')
    seed, gray, smooth, otsu, contrast, candidate, threshold, contrast_threshold = baseline(image)
    stages = [('grayscale','Escala de cinza',gray), ('gaussian','Gaussian σ=6',smooth),
              ('otsu_mask','Otsu escuro',otsu), ('contrast_mask','Contraste global',contrast),
              ('candidate_mask','Candidata antes do filtro de área',candidate)]
    diagnostics = {}
    if method == BASELINE:
        result = seed
    else:
        params = _PROPOSED_PARAMETERS
        hysteresis = params['hysteresis']
        level = min(int(threshold), int(np.ceil(contrast_threshold)) - 1)
        delta = hysteresis['threshold_delta']
        m5, m15 = [reconstruct(seed, smooth <= level+d, hysteresis['connectivity'], hysteresis['max_steps'])
                   for d in (delta, 15)]
        if np.any(m5 & ~m15):
            raise ValueError('Violação de inclusão: M5 contém pixels ausentes de M15.')
        q = m15 & ~m5
        near = np.zeros_like(q)
        distance = None
        fallback = bool(q.any() and not m5.any())
        allowed = m15 if fallback else m5
        middle = allowed
        if q.any() and not fallback:
            distance = cv2.distanceTransform((~m5).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            near = q & (distance <= params['radius'])
            allowed = m5 | near
            middle = reconstruct(m5, allowed, 8)
        median = median_evidence(image, params['median'])
        result, details, labels = structural_selection(middle, median, params['selection'])
        if return_intermediates:
            diagnostics.update(components=details, component_labels=labels, fallback=fallback)
            stages.append(('seed_mask','Sementes após o filtro de área',seed))
            stages.extend((key+'_mask', title, mask.astype(np.uint8)) for key,title,mask in (
                ('m5','Conservadora M5',m5), ('m15','Permissiva M15',m15), ('q','Acréscimos disponíveis Q',q),
                ('near','Expansão próxima',near), ('allowed','Máscara permitida',allowed),
                ('middle','Após controle espacial',middle), ('D','Evidência mediana D',median),
                ('accepted','Componentes aceitos',result), ('rejected','Componentes rejeitados',middle & (result == 0))))
            if distance is not None:
                stages.append(('distance','Distância euclidiana até M5 em pixels',distance))
    if not return_intermediates:
        return result
    stages.append(('final_mask','Máscara final',result))
    return result, {'panels':stages, **diagnostics}
