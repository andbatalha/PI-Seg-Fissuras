"""Classical binary crack segmentation methods; each returns a 0/1 uint8 mask."""
import cv2
import numpy as np
from . import preprocessing as prep

METHODS = {
 'E13': 'Deteccao direcional e adaptativa',
 'E12': 'Ressegmentacao adaptativa e contornos ativos',
 'E11': 'Otimizacao morfologica agressiva',
 'E10.3': 'Recuperacao por sementes e contraste local',
 'E10.2': 'Refinamento localizado de ramificacoes',
 'E10.1': 'Controle de crescimento lateral',
 'E08.2': 'Recuperacao de candidatos',
 'E08.1': 'Fusao por consenso e evidencia estrutural',
 'E07.2': 'Conexao condicionada de esqueletos',
 'E07.1': 'Filtragem estrutural por esqueletização',
 'E05.2': 'Refinamento adaptativo por intensidade e cor',
 'B00.01': 'Grayscale + Otsu', 'B00.02': 'CLAHE + Otsu',
 'B00.03': 'Limiarização adaptativa', 'B00.04': 'Black Hat + Otsu',
 'B00.05': 'Gabor + Otsu', 'B00.06': 'Frangi + Otsu',
 'B00.07': 'M2GLD + Otsu', 'B00.08': 'M2GLD + Otsu + filtros geométricos',
 'B00.09': 'Gaussian + Otsu + filtro de área',
 'B00.10': 'Gaussian + Otsu + contraste + filtro de área',
 'B00.11': 'Gaussian + CLAHE + Otsu',
 'B00.12': 'Gaussian + CLAHE + Otsu + filtro de área',
 'B00.13': 'Gaussian + CLAHE + Otsu + contraste + filtro de área',
 'E01.01': 'Baseline Grayscale + Otsu (equivale a B00.01)',
 'E01.02': 'Gaussian + Otsu',
 'E01.03': 'Grayscale + Otsu + contraste',
 'E01.04': 'Grayscale + Otsu + filtro de área',
 'E01.05': 'Gaussian + Otsu + contraste',
 'E01.06': 'Gaussian + Otsu + filtro de área (equivale a B00.09)',
 'E01.07': 'Grayscale + Otsu + contraste + filtro de área',
 'E01.08': 'Gaussian + Otsu + contraste + filtro de área (equivale a B00.10)',
 'E06.1': 'Imagem diferencial gaussiana + Otsu',
 'E06.2': 'Subtração de fundo mediano + Otsu',
 'E04.2': 'Histerese e reconstrução de fissuras',
 'E06.4': 'Filtragem com preservação de bordas + Otsu',
}
DEFAULTS = {
 'E13': {},
 'E12': {},
 'E11': {},
 'E10.3': {},
 'E10.2': {},
 'E10.1': {},
 'E08.2': {},
 'E08.1': {},
 'E07.2': {'sigma':6, 'contrast_offset':35, 'connectivity':8, 'preliminary_min_area':32,
           'min_group_skeleton_pixels':256, 'tangent_steps':10, 'min_tangent_steps':3,
           'corridor_radius':3, 'threshold_delta':5, 'max_gap':16, 'max_angle':30, 'min_support':0.70},
 'E07.1': {'sigma':6, 'contrast_offset':35, 'min_area':4096, 'connectivity':8, 'strategy':'A', 'preliminary_min_area':32, 'min_skeleton_pixels':128},
 'E05.2': {},
 'E06.4': {'filter':'gaussian', 'contrast_offset':35, 'min_area':4096, 'connectivity':8},
 'E04.2': {'strategy': 'A', 'seed_method': 'B00.10', 'seed_reference': 'E02.6-05',
           'seed_parameters': {'sigma':4, 'contrast_offset':35, 'min_area':4096, 'connectivity':8},
           'threshold_delta':5, 'max_steps':32, 'connectivity':8},
 'E06.2': {'detail_sigma': 0, 'median_kernel_size': 127,
           'threshold_mode': 'full', 'min_area': 0, 'connectivity': 8},
 'E06.1': {'detail_sigma': 0, 'background_sigma': 32, 'threshold_mode': 'full',
           'min_area': 0, 'closing_size': 0, 'connectivity': 8},
 'B00.01': {}, 'B00.02': {'clip_limit': 2.0, 'tile_grid': (8, 8)},
 'B00.03': {'block_size': 35, 'C': 5}, 'B00.04': {'kernel_size': 15},
 'B00.05': {'ksize': 21, 'sigma': 4.0, 'lambd': 10.0, 'gamma': 0.5, 'orientations': 8},
 'B00.06': {'sigmas': (1, 2, 3), 'alpha': 0.5, 'beta': 0.5},
 'B00.07': {'adjustment_ratio': 2.0, 'margin': 0.5},
 'B00.08': {'adjustment_ratio': 2.0, 'margin': 0.5, 'min_area': 262, 'min_axis_ratio': 3, 'connectivity': 8},
 'B00.09': {'sigma': 2.0, 'min_area': 262, 'connectivity': 8},
 'B00.10': {'sigma': 2.0, 'contrast_offset': 25, 'min_area': 262, 'connectivity': 8},
 'B00.11': {'sigma': 2.0, 'clip_limit': 2.0, 'tile_grid': (8, 8)},
 'B00.12': {'sigma': 2.0, 'clip_limit': 2.0, 'tile_grid': (8, 8), 'min_area': 262, 'connectivity': 8},
 'B00.13': {'sigma': 2.0, 'clip_limit': 2.0, 'tile_grid': (8, 8), 'contrast_offset': 25, 'min_area': 262, 'connectivity': 8},
 'E01.01': {},
 'E01.02': {'sigma': 2.0},
 'E01.03': {'contrast_offset': 25},
 'E01.04': {'min_area': 262, 'connectivity': 8},
 'E01.05': {'sigma': 2.0, 'contrast_offset': 25},
 'E01.06': {'sigma': 2.0, 'min_area': 262, 'connectivity': 8},
 'E01.07': {'contrast_offset': 25, 'min_area': 262, 'connectivity': 8},
 'E01.08': {'sigma': 2.0, 'contrast_offset': 25, 'min_area': 262, 'connectivity': 8},
}
E01_EQUIVALENTS = {'E01.01': 'B00.01', 'E01.06': 'B00.09', 'E01.08': 'B00.10'}
E01_NEW_METHODS = ('E01.02', 'E01.03', 'E01.04', 'E01.05', 'E01.07')
E01_METHODS = tuple(f'E01.{index:02d}' for index in range(1, 9))
B00_METHODS = tuple(method for method in METHODS if method.startswith('B00.'))
E01_ABLATIONS = {
    'E01.02': {'gaussian': True, 'contrast': False, 'area': False},
    'E01.03': {'gaussian': False, 'contrast': True, 'area': False},
    'E01.04': {'gaussian': False, 'contrast': False, 'area': True},
    'E01.05': {'gaussian': True, 'contrast': True, 'area': False},
    'E01.07': {'gaussian': False, 'contrast': True, 'area': True},
}
PILOT_UNAVAILABLE = {'B00.02','B00.03','B00.04','B00.05','B00.06'}


def segment(image_rgb, method_id, parameters=None, return_intermediates=False):
    if method_id not in METHODS:
        raise ValueError(f'Método desconhecido: {method_id}')
    if method_id in E01_EQUIVALENTS:
        alias_params = {**DEFAULTS[method_id], **(parameters or {})}
        return segment(image_rgb, E01_EQUIVALENTS[method_id], alias_params,
                       return_intermediates=return_intermediates)
    params = {**DEFAULTS[method_id], **(parameters or {})}
    if method_id == 'E06.4' and params['filter'] == 'gaussian':
        result = segment(image_rgb, 'B00.10', {key: params[key] for key in
                         ('sigma', 'contrast_offset', 'min_area', 'connectivity') if key in params},
                         return_intermediates)
        if not return_intermediates:
            return result
        mask, stages, used = result
        stages['diagnostic_stages']['otsu_mask'] = (stages['preprocessed'] <= stages['otsu_threshold']).astype(np.uint8)
        used = {**used, **params}
        return mask, {**stages, 'parameters': used}, used
    if method_id == 'E13':
        from .directional_segmentation import segment_directional
        return segment_directional(image_rgb, params, return_intermediates)
    if method_id == 'E12':
        from .adaptive_resegmentation import segment_resegmentation
        return segment_resegmentation(image_rgb, params, return_intermediates)
    if method_id == 'E11':
        from .aggressive_segmentation import segment_aggressive
        return segment_aggressive(image_rgb, params, return_intermediates)
    if method_id == 'E10.3':
        from .local_contrast_recovery import segment_local_contrast
        return segment_local_contrast(image_rgb, params, return_intermediates)
    if method_id == 'E10.2':
        from .branch_refinement import segment_branches
        return segment_branches(image_rgb, params, return_intermediates)
    if method_id == 'E10.1':
        from .growth_control import segment_growth
        return segment_growth(image_rgb, params, return_intermediates)
    if method_id == 'E08.2':
        from .candidate_recovery import segment_recovery
        return segment_recovery(image_rgb, params, return_intermediates)
    if method_id == 'E08.1':
        from .consensus_fusion import segment_fusion
        return segment_fusion(image_rgb, params, return_intermediates)
    if method_id == 'E07.2':
        from .skeleton_connections import segment_connections
        return segment_connections(image_rgb, params, return_intermediates)
    if method_id == 'E07.1':
        from .structural_filter import segment_structural
        return segment_structural(image_rgb, params, return_intermediates)
    if method_id == 'E05.2':
        from .adaptive_refinement import segment_refinement
        return segment_refinement(image_rgb, params, return_intermediates)
    if method_id == 'E04.2':
        from .hysteresis import segment_hysteresis
        return segment_hysteresis(image_rgb, params, return_intermediates)
    if method_id == 'E06.2':
        from .median_difference import segment_median_difference
        return segment_median_difference(image_rgb, params, return_intermediates)
    if method_id == 'E06.1':
        from .gaussian_difference import segment_difference
        return segment_difference(image_rgb, params, return_intermediates)
    gray = prep.grayscale(image_rgb)
    stage, threshold, pre_morph = gray, None, None
    diagnostic_stages, diagnostic_values = {}, {}
    if method_id in E01_ABLATIONS:
        ablation = E01_ABLATIONS[method_id]
        if ablation['gaussian']:
            stage = prep.gaussian(gray, params['sigma'])
            if return_intermediates: diagnostic_stages['gaussian'] = stage
        mask, threshold = prep.otsu_dark(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
        if ablation['contrast']:
            median_value = float(np.median(stage))
            contrast_threshold = median_value - params['contrast_offset']
            contrast_mask = (stage.astype(np.int16) < contrast_threshold).astype(np.uint8)
            if return_intermediates: diagnostic_stages['contrast_mask'] = contrast_mask
            diagnostic_values.update({'median': median_value,
                                      'contrast_threshold': float(contrast_threshold)})
            mask &= contrast_mask
        if return_intermediates: diagnostic_stages['combined_mask'] = mask.copy()
        if ablation['area']:
            pre_morph = mask.copy()
            mask, _ = prep.filter_components(mask, params['min_area'],
                                             connectivity=params['connectivity'])
    elif method_id == 'B00.01':
        mask, threshold = prep.otsu_dark(gray)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
    elif method_id == 'B00.02':
        stage = prep.clahe(gray, **params); mask, threshold = prep.otsu_dark(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
    elif method_id == 'B00.03':
        block = int(params['block_size'])
        if block < 3 or block % 2 == 0: raise ValueError('block_size deve ser ímpar e >=3')
        mask = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, float(params['C']))
    elif method_id == 'B00.04':
        stage = prep.black_hat(gray, **params); mask, threshold = prep.otsu_bright(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
    elif method_id == 'B00.05':
        stage = prep.gabor(gray, **params); mask, threshold = prep.otsu_bright(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
    elif method_id == 'B00.06':
        stage = prep.frangi_response(gray, **params); mask, threshold = prep.otsu_bright(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
    elif method_id in ('B00.07', 'B00.08'):
        stage = prep.m2gld(gray, params['adjustment_ratio'], params['margin'])
        mask, threshold = prep.otsu_dark(stage)
        if return_intermediates: diagnostic_stages['otsu_mask'] = mask
        if method_id == 'B00.08':
            pre_morph = mask.copy()
            mask, _ = prep.filter_components(mask, params['min_area'], params['min_axis_ratio'], params['connectivity'])
    elif method_id in ('B00.11', 'B00.12', 'B00.13'):
        blurred = prep.gaussian(gray, params['sigma'])
        enhanced = prep.clahe(blurred, params['clip_limit'], params['tile_grid'])
        otsu_mask, threshold = prep.otsu_dark(enhanced)
        mask = otsu_mask.copy()
        contrast_mask = None
        if method_id == 'B00.13':
            median_value = float(np.median(blurred))
            contrast_threshold = median_value - params['contrast_offset']
            contrast_mask = (blurred.astype(np.int16) < contrast_threshold).astype(np.uint8)
            mask &= contrast_mask
            diagnostic_values.update({'median': median_value,
                                      'contrast_threshold': float(contrast_threshold)})
        if return_intermediates:
            diagnostic_stages.update({'gaussian': blurred, 'clahe': enhanced,
                                      'otsu_mask': otsu_mask})
            if contrast_mask is not None:
                diagnostic_stages['contrast_mask'] = contrast_mask
            diagnostic_stages['combined_mask'] = mask.copy()
        pre_morph = mask.copy() if method_id in ('B00.12', 'B00.13') else None
        if method_id in ('B00.12', 'B00.13'):
            mask, _ = prep.filter_components(mask, params['min_area'], connectivity=params['connectivity'])
        stage = enhanced
        intermediates_extra = {'gaussian': blurred, 'clahe': enhanced, 'otsu_mask': otsu_mask,
                               'contrast_mask': contrast_mask}
    else:
        if method_id == 'E06.4':
            from .edge_preserving import filter_gray
            stage = filter_gray(gray, params)
        else:
            stage = prep.gaussian(gray, params['sigma'])
        mask, threshold = prep.otsu_dark(stage)
        if return_intermediates:
            if method_id == 'E06.4':
                diagnostic_stages['otsu_mask'] = mask.copy()
            else:
                diagnostic_stages.update({'gaussian': stage, 'otsu_mask': mask})
        if method_id in ('B00.10', 'E06.4'):
            median_value = float(np.median(stage))
            contrast_threshold = median_value - params['contrast_offset']
            contrast_mask = (stage.astype(np.int16) < contrast_threshold).astype(np.uint8)
            if return_intermediates: diagnostic_stages['contrast_mask'] = contrast_mask
            diagnostic_values.update({'median': median_value,
                                      'contrast_threshold': float(contrast_threshold)})
            mask &= contrast_mask
        if return_intermediates: diagnostic_stages['combined_mask'] = mask.copy()
        pre_morph = mask.copy()
        if params.get('geometric_mode') == 'and':
            mask, component_details = prep.filter_components(mask, params['min_area'],
                params['min_axis_ratio'], params['connectivity'], geometric_mode='and',
                return_details=return_intermediates)
            if return_intermediates: diagnostic_values['component_details'] = component_details
        elif params.get('geometric_mode') == 'or':
            mask, component_details = prep.filter_components(mask, params['low_area'],
                params['min_axis_ratio'], params['connectivity'], geometric_mode='or',
                high_area=params['high_area'], low_area=params['low_area'],
                return_details=return_intermediates)
            if return_intermediates: diagnostic_values['component_details'] = component_details
        else:
            mask, _ = prep.filter_components(mask, params['min_area'], connectivity=params['connectivity'])
    mask = (mask != 0).astype(np.uint8)
    if mask.shape != gray.shape or not np.isin(mask, (0,1)).all():
        raise RuntimeError('O método não produziu máscara binária compatível')
    intermediates = {'grayscale': gray, 'preprocessed': stage, 'pre_postprocessing_mask': pre_morph,
                     'otsu_threshold': threshold, 'diagnostic_stages': diagnostic_stages,
                     'diagnostic_values': diagnostic_values,
                     'parameters': params, 'min_area': params.get('min_area')}
    if threshold is not None:
        diagnostic_values['otsu_threshold'] = threshold
    if return_intermediates:
        diagnostic_stages['grayscale'] = gray
        diagnostic_stages['final_mask'] = mask
    if method_id in ('B00.11', 'B00.12', 'B00.13'):
        intermediates.update(intermediates_extra)
    return (mask, intermediates, params) if return_intermediates else mask


