"""E12 local masked means and Morphological Chan–Vese."""
from copy import deepcopy
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import morphological_chan_vese

from .aggressive_segmentation import aggressive_configurations, fill_holes
from .consensus_fusion import change_counts
from .growth_control import growth_configurations, hysteresis_masks
from .hysteresis import reconstruct
from .preprocessing import gaussian, grayscale

CHANGES = tuple(f'{prefix}{direction}_{kind}' for prefix in ('','resegmented_','filled_','roi_clipped_')
                for direction in ('added','removed') for kind in ('pixels','tp','fp'))
COUNTS = ('initial_area','candidate_area','evolved_area','intermediate_area','final_area',
          'roi_pixels','valid_roi_pixels','foreground_samples','background_samples','filled_outside_roi',
          'holes_filled','initial_components','final_components','component_change','fallbacks') + CHANGES
RATIOS = {'added_precision':('added_tp','added_pixels'),
          'removed_fp_fraction':('removed_fp','removed_pixels'),
          'valid_roi_fraction':('valid_roi_pixels','roi_pixels')}
FIELDS = COUNTS + tuple(RATIOS) + ('fallback_reason','resegmentation_seconds','local_histograms')
BINS = {'contrast':[-255,-40,-20,0,20,40,80,120,180,255],
        'threshold':[0,32,64,96,128,160,192,224,255]}
_CONTOUR_LOCK = Lock()


def resegmentation_configurations(group=None):
    baseline = growth_configurations('B')[1]['parameters']
    e11 = aggressive_configurations('A')[0]['parameters']
    plans = {
        'A': [dict(window=w,alpha=a) for w,a in ((129,.35),(129,.50),(129,.65),(65,.35),(65,.50))],
        'B': [dict(lambda2=value,num_iter=12,smoothing=1,lambda1=1.) for value in (.7,1.)],
        'C': [dict(window=129,alpha=.50)],
        'CTRL': [dict(control_method='E10.1',control_parameters=baseline),
                 dict(control_method='E11',control_parameters=e11)],
    }
    if group is not None and group not in plans:
        raise ValueError('Grupo E12 inválido')
    configs = []
    for name, variants in plans.items():
        if group not in (None,name):
            continue
        for i, variant in enumerate(variants,1):
            params = dict(deepcopy(variant),group=name)
            if name != 'CTRL':
                params.update(reference=deepcopy(baseline),aux_sigma=2,roi_radius=32)
                if name != 'B':
                    params.update(inside_seed_distance=3,outside_seed_distance=5,min_samples=32,
                                  min_contrast=20,max_steps=512)
            configs.append(dict(id=f'E12-{name}-{i:02d}',method='E12',groups=[f'E12-{name}'],parameters=params))
    return configs


def masked_means(image, seeds, window):
    kernel = (window,window)
    weights = seeds.astype(np.float32)
    counts = cv2.boxFilter(weights,cv2.CV_32F,kernel,normalize=False,borderType=cv2.BORDER_REFLECT_101)
    sums = cv2.boxFilter(image * weights,cv2.CV_32F,kernel,normalize=False,borderType=cv2.BORDER_REFLECT_101)
    mean = np.divide(sums,counts,out=np.zeros_like(sums),where=counts > 0)
    return counts,mean


def resegment(image, initial, params, *, capture_evolution=False):
    """Resegment a boolean initialization. The caller supplies only the photograph and prediction."""
    start = perf_counter()
    data = dict(initial=initial,candidate=None,intermediate=initial,holes=np.zeros_like(initial),
                holes_filled=0, fallback=None, snapshots={})
    if not initial.any():
        data['fallback'] = 'empty_initial'
    elif initial.all():
        data['fallback'] = 'full_initial'
    if data['fallback']:
        return initial.copy(), {**data,'seconds':perf_counter()-start}

    aux = gaussian(grayscale(image),params['aux_sigma']).astype(np.float32)
    outside = distance_transform_edt(~initial)
    roi = outside <= params['roi_radius']
    data.update(aux=aux,roi=roi)
    if params['group'] == 'B':
        options = {}
        if capture_evolution:
            iteration = 0

            def snapshot(mask):
                nonlocal iteration
                if iteration in (0,4,8,12):
                    data['snapshots'][iteration] = (mask != 0).copy()
                iteration += 1

            options['iter_callback'] = snapshot
        # scikit-image alternates two smoothing operators. Twelve passes leave their
        # phase unchanged, provided calls within a process cannot interleave.
        with _CONTOUR_LOCK:
            evolved = morphological_chan_vese(aux / np.float32(255),params['num_iter'],
                                               init_level_set=initial,smoothing=params['smoothing'],
                                               lambda1=params['lambda1'],lambda2=params['lambda2'],**options) != 0
        data.update(evolved=evolved,candidate=evolved & roi)
        intermediate = data['candidate']
    else:
        foreground = distance_transform_edt(initial) >= params['inside_seed_distance']
        background = outside >= params['outside_seed_distance']
        data.update(foreground=foreground,background=background)
        minimum = params['min_samples']
        if foreground.sum() < minimum or background.sum() < minimum:
            return initial.copy(), {**data,'fallback':'insufficient_seeds','seconds':perf_counter()-start}
        nf, f = masked_means(aux,foreground,params['window'])
        nb, b = masked_means(aux,background,params['window'])
        contrast = b-f
        threshold = f + params['alpha']*contrast
        enough = (nf >= minimum) & (nb >= minimum)
        valid = enough & (contrast >= params['min_contrast'])
        candidate = np.where(valid,aux <= threshold,initial) & roi
        marker = candidate & foreground
        data.update(f=f,b=b,contrast=contrast,threshold=threshold,enough=enough,valid=valid,
                    candidate=candidate,marker=marker)
        if not marker.any():
            return initial.copy(), {**data,'fallback':'empty_marker','seconds':perf_counter()-start}
        intermediate = reconstruct(marker,candidate,8,params['max_steps'])[0]
        assert not np.any(intermediate & ~candidate)
    assert not np.any(intermediate & ~roi)
    final, holes, count = fill_holes(intermediate)
    assert np.array_equal(final & ~intermediate,holes)
    return final, {**data,'intermediate':intermediate,'holes':holes,'holes_filled':count,
                   'seconds':perf_counter()-start}


def segment_resegmentation(image,params,diagnostics, *, capture_evolution=True):
    from .segmentation import segment
    if not params:
        params = resegmentation_configurations('A')[0]['parameters']
    group = params['group']
    if group == 'CTRL':
        result = segment(image,params['control_method'],params['control_parameters'],diagnostics)
        if not diagnostics:
            return result
        final,stages,_ = result
        return final,{**stages,'resegmentation_control':True},params
    if group == 'C':
        # This is exactly the M15 stage, before the spatial and structural operations.
        initial, = hysteresis_masks(image,params['reference']['hysteresis'],[15])
    else:
        initial = segment(image,'E10.1',params['reference']) != 0
    final,data = resegment(image,initial,params,capture_evolution=diagnostics and capture_evolution)
    assert final.shape == image.shape[:2]
    prediction = final.astype(np.uint8)
    if not diagnostics:
        return prediction
    panels = [('rgb','RGB original',image),('initial_mask','Inicialização M15' if group == 'C' else 'Inicialização E10.1-B-02',
                                           initial.astype(np.uint8))]
    for key,title in [('aux','Gaussian auxiliar'),('roi','Região de interesse'),
                      ('foreground','Amostras de fissura'),('background','Amostras de concreto'),
                      ('f','Intensidade local F'),('b','Intensidade local B'),('contrast','Contraste B − F'),
                      ('threshold','Limiar adaptativo'),('valid','Estimativas válidas'),
                      ('candidate','Candidata após ROI'),('marker','Marcador')]:
        if data.get(key) is not None:
            value = data[key]
            panels.append((key+'_mask' if value.dtype == bool else 'e12_'+key,title,
                           value.astype(np.uint8) if value.dtype == bool else value))
    panels.extend((f'iteration_{i}_mask',f'Contorno na iteração {i}, antes da ROI',mask.astype(np.uint8))
                  for i,mask in data['snapshots'].items())
    panels.extend([('intermediate_mask','Antes do preenchimento',data['intermediate'].astype(np.uint8)),
                   ('holes_mask','Regiões preenchidas',data['holes'].astype(np.uint8)),
                   ('final_mask','Máscara final',prediction)])
    return prediction,dict(differential_stages=panels,resegmentation=data),params


def ratios(values):
    return {key:values[a]/values[b] if values[b] else None for key,(a,b) in RATIOS.items() if b in values and a in values}


def resegmentation_metrics(stages, truth, prediction):
    if stages.get('resegmentation_control'):
        return {}
    data = stages['resegmentation']
    initial, middle, final, real = data['initial'],data['intermediate'],prediction != 0,truth != 0
    def components(mask):
        return cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)[0]-1
    before, after = components(initial),components(final)
    values = dict(initial_area=int(initial.sum()),intermediate_area=int(middle.sum()),final_area=int(final.sum()),
                  holes_filled=data['holes_filled'],initial_components=before,final_components=after,
                  component_change=after-before,fallbacks=int(data['fallback'] is not None),
                  fallback_reason=data['fallback'],resegmentation_seconds=data['seconds'])
    for key,field in (('candidate','candidate_area'),('evolved','evolved_area'),('roi','roi_pixels'),
                      ('foreground','foreground_samples'),('background','background_samples')):
        if data.get(key) is not None:
            values[field] = int(data[key].sum())
    if 'roi' in data:
        values['filled_outside_roi'] = int((data['holes'] & ~data['roi']).sum())
    if 'evolved' in data:
        values.update(change_counts(data['evolved'],middle,real,'roi_clipped_'))
    hist = {}
    if 'foreground' in data:
        values['valid_roi_pixels'] = 0
    if 'valid' in data:
        evaluated = data['roi'] & data['valid']
        values['valid_roi_pixels'] = int(evaluated.sum())
        for key, mask in [('contrast',data['roi'] & data['enough']),('threshold',evaluated)]:
            hist[key] = np.histogram(data[key][mask],bins=BINS[key])[0].tolist()
    values.update(change_counts(initial,middle,real,'resegmented_'))
    values.update(change_counts(middle,final,real,'filled_'))
    values.update(change_counts(initial,final,real,''))
    return {**values,**ratios(values),'local_histograms':hist}


def summarize_resegmentation(rows):
    if 'initial_area' not in rows[0]:
        return {}
    values = {key:sum(row[key] for row in rows if key in row) for key in COUNTS if any(key in row for row in rows)}
    hist = {key:np.sum([row['local_histograms'][key] for row in rows if key in row['local_histograms']],axis=0).tolist()
            for key in BINS if any(key in row['local_histograms'] for row in rows)}
    fallback_reasons = {}
    for row in rows:
        reason = row['fallback_reason']
        if reason is not None:
            fallback_reasons[reason] = fallback_reasons.get(reason,0)+1
    return {**values,**ratios(values),'histogram_edges':{key:BINS[key] for key in hist},
            'histograms':hist,'fallback_reasons':fallback_reasons,
            'resegmentation_seconds':sum(row['resegmentation_seconds'] for row in rows)}
