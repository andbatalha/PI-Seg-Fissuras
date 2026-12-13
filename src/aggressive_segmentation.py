"""E11 morphological transformations and independent candidate pipeline."""
from copy import deepcopy

import cv2
import numpy as np

from .consensus_fusion import change_counts
from .growth_control import growth_configurations
from .preprocessing import gaussian, grayscale, otsu_dark

STAGES = ('initial','closed','filled','dilated','filtered')
STAGE_FIELDS = tuple(f'{stage}_{key}' for stage in STAGES for key in ('area','components','tp','fp'))
CHANGE_FIELDS = tuple(f'{prefix}{direction}_{kind}'
                      for prefix in ('','closed_','filled_','dilated_','filtered_')
                      for direction in ('added','removed') for kind in ('pixels','tp','fp'))
COUNTS = STAGE_FIELDS + CHANGE_FIELDS + ('holes_filled','hole_area')
RATIOS = ('added_precision','relative_area_change')
FIELDS = COUNTS + RATIOS + ('otsu_original','otsu_used')


def aggressive_configurations(group=None):
    plans = {
        'A': ({}, {'kernel':31}, {'kernel':63}, {'kernel':31,'dilation':5}),
        'B': tuple(dict(threshold=mode,kernel=size,min_area=area,sigma=6)
                   for mode in ('original','permissive') for size in (31,63) for area in (4096,8192)),
        'CTRL': ({},)}
    if group is not None and group not in plans:
        raise ValueError('Grupo E11 inválido')
    return [dict(id=f'E11-{name}-{i:02d}',method='E11',groups=[f'E11-{name}'],
                 parameters=dict(params,group=name, **(
                     {'reference':deepcopy(growth_configurations('B')[1]['parameters'])} if name != 'B' else {})))
            for name, variants in plans.items() if group in (None,name)
            for i,params in enumerate(variants,1)]


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))


def closing(mask,size):
    # For a binary image the neutral exterior is 0 in dilation and 1 in erosion.
    expanded = cv2.dilate(mask.astype(np.uint8),ellipse(size),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return cv2.erode(expanded,ellipse(size),borderType=cv2.BORDER_CONSTANT,borderValue=1) != 0


def dilate(mask,size):
    return cv2.dilate(mask.astype(np.uint8),ellipse(size),borderType=cv2.BORDER_CONSTANT,borderValue=0) != 0


def fill_holes(mask):
    count, labels = cv2.connectedComponents((~mask).astype(np.uint8),connectivity=4)
    enclosed = np.ones(count,bool)
    enclosed[0] = False
    enclosed[labels[0,:]] = enclosed[labels[-1,:]] = False
    enclosed[labels[:,0]] = enclosed[labels[:,-1]] = False
    holes = enclosed[labels]
    return mask | holes, holes, int(enclosed.sum())


def select_area(mask,minimum):
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    keep = stats[:,cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def candidates(image,sigma,mode):
    smooth = gaussian(grayscale(image),sigma)
    dark, threshold = otsu_dark(smooth)
    intensities = smooth.astype(np.int16)
    median = float(np.median(smooth))
    original = (dark != 0) & (intensities < median-35)
    used = threshold
    candidate = original
    if mode == 'permissive':
        used = min(255.,threshold+10)
        candidate = (intensities <= used) & (intensities < median-20)
        assert not np.any(original & ~candidate)
    return smooth,candidate,threshold,used


def segment_aggressive(image,params,diagnostics):
    from .segmentation import segment
    if not params:
        params = aggressive_configurations('A')[0]['parameters']
    group = params['group']
    smooth = threshold = used = None
    if group == 'B':
        smooth,initial,threshold,used = candidates(image,params['sigma'],params['threshold'])
    else:
        initial = segment(image,'E10.1',params['reference']) != 0
    stages = {'initial':initial}
    final = initial
    holes = np.zeros_like(initial)
    n_holes = 0
    if group != 'CTRL':
        if 'kernel' in params:
            final = stages['closed'] = closing(final,params['kernel'])
        final, holes, n_holes = fill_holes(final)
        stages['filled'] = final
        if 'dilation' in params:
            final = stages['dilated'] = dilate(final,params['dilation'])
        if group == 'B':
            final = stages['filtered'] = select_area(final,params['min_area'])
    assert final.shape == image.shape[:2]
    final = final.astype(np.uint8)
    if not diagnostics:
        return final
    panels = [('rgb','RGB original',image)]
    if smooth is not None:
        panels.append(('smooth','Gaussian sigma 6',smooth))
    labels = dict(initial='Candidata inicial' if group == 'B' else 'Referência E10.1-B-02',
                  closed='Após fechamento',filled='Após preenchimento',dilated='Após dilatação',filtered='Componentes aceitos')
    for key, mask in stages.items():
        if key == 'filled':
            panels.append(('holes_mask','Regiões preenchidas',holes.astype(np.uint8)))
        panels.append((key+'_mask',labels[key],mask.astype(np.uint8)))
    if group == 'B':
        panels.append(('discarded_mask','Componentes rejeitados',(stages['filled'] & ~stages['filtered']).astype(np.uint8)))
    panels.append(('final_mask','Máscara final',final))
    return final,dict(differential_stages=panels,aggressive_stages=stages,aggressive_group=group,
                      holes_filled=n_holes,hole_area=int(holes.sum()),otsu_original=threshold,otsu_used=used),params


def ratios(values):
    areas = [values[f'{key}_area'] for key in STAGES if f'{key}_area' in values]
    return dict(added_precision=values['added_tp']/values['added_pixels'] if values['added_pixels'] else None,
                relative_area_change=(areas[-1]-areas[0])/areas[0] if areas[0] else None)


def aggressive_metrics(stages,truth,prediction):
    real,final = truth != 0,prediction != 0
    masks = stages['aggressive_stages']
    values = dict(holes_filled=stages['holes_filled'],hole_area=stages['hole_area'])
    before = None
    for key,mask in masks.items():
        values.update({key+'_area':int(mask.sum()),key+'_tp':int((mask & real).sum()),
                       key+'_fp':int((mask & ~real).sum()),
                       key+'_components':cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)[0]-1})
        if before is not None:
            values.update(change_counts(before,mask,real,key+'_'))
        before = mask
    values.update(change_counts(masks['initial'],final,real,''))
    return {**values,**ratios(values),'otsu_original':stages['otsu_original'],'otsu_used':stages['otsu_used']}


def summarize_aggressive(rows):
    values = {key:sum(row[key] for row in rows) for key in COUNTS if key in rows[0]}
    thresholds = {key+'_mean':float(np.mean([row[key] for row in rows])) if rows[0][key] is not None else None
                  for key in ('otsu_original','otsu_used')}
    return {**values,**ratios(values),**thresholds}
