"""E13 independent directional, Hessian and local-threshold segmenters."""
from copy import deepcopy
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
import skimage
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.filters import sato, threshold_niblack, threshold_sauvola
from skimage.morphology import skeletonize

from .aggressive_segmentation import aggressive_configurations, closing, fill_holes
from .growth_control import growth_configurations
from .hysteresis import reconstruct
from .preprocessing import gaussian, grayscale, otsu_dark

ANGLES = tuple(np.arange(8)*22.5)
WIDTHS = (3,7,15)
SCALES = (1.5,3,6)
PERCENTILES = (50,90,95,99,99.5)
LOCAL_BINS = (-256,0,32,64,96,128,160,192,224,256)
TIMINGS = ('directional','sato','frangi','adaptive','reconstruction','postprocess')
STAGES = ('response_mask','support','raw_seeds','seeds','reconstructed','adaptive','contrast_rejected',
          'candidate','closed','filled','final','reconstruction_added','holes','rejected')
STAGE_FIELDS = tuple(f'{stage}_{key}' for stage in STAGES for key in ('pixels','tp','fp'))
CONSENSUS = ('area_a','area_b','area_c','exclusive_a','exclusive_b','exclusive_c',
             'overlap_ab','overlap_ac','overlap_bc','overlap_abc') + tuple(
                 f'votes_{n}_{key}' for n in range(4) for key in ('pixels','tp','fp'))
RECOVERY = ('reference_pixels','reference_fn','added_pixels','added_tp','added_fp','empty_reference_recovered',
            'empty_reference_with_tp','empty_reference_with_fp')
COUNTS = STAGE_FIELDS + CONSENSUS + RECOVERY + ('seed_components','holes_filled')
FIELDS = COUNTS + ('added_precision','reference_fn_recovered','response_threshold','skimage_version',
                  'directional_diagnostics') + tuple(stage+'_seconds' for stage in TIMINGS)


def directional_configurations(group=None):
    plans = {
        'A': [{'algorithm':'directional','threshold':t} for t in (12,24)],
        'B': [{'algorithm':name,'floor':floor,'skimage_version':skimage.__version__}
              for name,floor in (('sato',.01),('frangi',.02))],
        'C': [{'algorithm':name} for name in ('sauvola','niblack')],
        'D': [{'skimage_version':skimage.__version__},
              {'skimage_version':skimage.__version__,'reference':aggressive_configurations('A')[0]['parameters']}],
        'CTRL': [dict(control_method='E10.1',control_parameters=growth_configurations('B')[1]['parameters']),
                 dict(control_method='E11',control_parameters=aggressive_configurations('A')[0]['parameters'])],
    }
    if group is not None and group not in plans:
        raise ValueError('Grupo E13 inválido')
    return [dict(id=f'E13-{name}-{index:02d}',method='E13',groups=[f'E13-{name}'],
                 parameters=dict(deepcopy(params),group=name))
            for name,variants in plans.items() if group in (None,name)
            for index,params in enumerate(variants,1)]


@lru_cache(maxsize=1)
def directional_kernels():
    bank = []
    for width in WIDTHS:
        # Diagonal of the supporting rectangle bounds any rotated projection.
        radius = int(np.ceil(np.hypot(2*width,1.5*width)))
        y,x = np.ogrid[-radius:radius+1,-radius:radius+1]
        for angle in ANGLES:
            theta = np.deg2rad(angle)
            u = x*np.cos(theta) + y*np.sin(theta)
            v = -x*np.sin(theta) + y*np.cos(theta)
            support = (np.abs(u) <= 2*width+1e-12) & (np.abs(v) <= 1.5*width+1e-12)
            center = support & (np.abs(v) <= width/2+1e-12)
            sides = support & ~center
            weight = np.exp(-(u*u)/(2*width**2))
            kernel = np.zeros_like(weight)
            kernel[center] = -weight[center]/weight[center].sum()
            kernel[sides] = weight[sides]/weight[sides].sum()
            kernel = kernel.astype(np.float32)
            kernel.setflags(write=False)
            bank.append(kernel)
    return tuple(bank)


def directional_response(image,winners=False):
    best = np.zeros_like(image,dtype=np.float32)
    index = np.full(image.shape,255,np.uint8) if winners else None
    for i,kernel in enumerate(directional_kernels()):
        response = cv2.filter2D(image,cv2.CV_32F,kernel,borderType=cv2.BORDER_REFLECT_101)
        if index is not None:
            index[response > best] = i
        np.maximum(best,response,out=best)
    return best,index


def threshold_response(response,floor):
    ensure_finite(response)
    positive = response[response > 0]
    if not positive.size:
        return np.zeros_like(response,bool),floor,None
    percentile = float(np.percentile(positive,99.5))
    threshold = max(floor,.25*percentile)
    return (response > 0) & (response >= threshold),threshold,percentile


def ensure_finite(values):
    if not np.isfinite(values).all():
        raise ValueError('Resposta E13 contém valores não finitos.')


def frangi_dark(image, sigmas=SCALES, beta=.5, gamma=None, mode='reflect'):
    """2-D Frangi 0.26 scoring with explicit dark-ridge polarity at each scale."""
    result = np.zeros_like(image)
    for sigma in sigmas:
        eig = hessian_matrix_eigvals(hessian_matrix(
            image, sigma, mode=mode, use_gaussian_derivatives=True))
        first_dominates = np.abs(eig[0]) > np.abs(eig[1])
        dominant = np.where(first_dominates,eig[0],eig[1])
        minor = np.where(first_dominates,eig[1],eig[0])
        norm = np.sqrt((eig**2).sum(axis=0))
        if gamma is None:
            gamma = float(norm.max()) / 2 or 1.
        # In 2-D the plate factor is identically one (r_a = infinity).
        positive = dominant > 0
        ratio = np.divide(np.abs(minor), np.maximum(dominant, 1e-10),
                          out=np.zeros_like(dominant), where=positive)
        score = np.exp(-ratio**2/(2*beta**2)) * (1-np.exp(-norm**2/(2*gamma**2)))
        np.maximum(result, np.where(positive, score, 0), out=result)
    return result


def structure(mask):
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    area = stats[:,cv2.CC_STAT_AREA]
    accept = area >= 2048
    accept[0] = False
    thin = (area >= 256) & ~accept
    thin[0] = False
    if thin.any():
        skeleton = skeletonize(thin[labels],method='zhang')
        lengths = np.bincount(labels[skeleton],minlength=len(area))
        accept |= thin & (lengths >= 128)
    return accept[labels]


def postprocess(candidate,close):
    closed = closing(candidate,7) if close else candidate
    filled,holes,n_holes = fill_holes(closed)
    final = structure(filled)
    assert not np.any(closed & ~filled) and not np.any(final & ~filled)
    return dict(candidate=candidate,**({'closed':closed} if close else {}),filled=filled,holes=holes,
                final=final,rejected=filled & ~final),n_holes


class ImageEvidence:
    """Intermediate maps are retained only while one image/configuration is being processed."""

    def __init__(self,image):
        self.gray = grayscale(image)
        self.maps = {}
        self.times = {}

    def run(self,key,fn):
        start = perf_counter()
        result = fn()
        field = key+'_seconds'
        self.times[field] = self.times.get(field,0.) + perf_counter()-start
        return result

    def local(self,algorithm):
        def compute():
            if 'i1' not in self.maps:
                i1 = self.maps['i1'] = gaussian(self.gray,1).astype(np.float32)
                mean = cv2.boxFilter(i1,cv2.CV_32F,(65,65),normalize=True,borderType=cv2.BORDER_REFLECT_101)
                contrast = self.maps['contrast'] = mean-i1
                self.maps['contrast_mask'] = (contrast >= 8) | (i1 < float(np.median(i1))-20)
            i1 = self.maps['i1']
            if algorithm == 'sauvola':
                threshold = threshold_sauvola(i1,window_size=65,k=.15,r=128)
            else:
                threshold = threshold_niblack(i1,window_size=65,k=.60)
            ensure_finite(threshold)
            raw = i1 < threshold
            return threshold,raw,raw & self.maps['contrast_mask']
        if algorithm not in self.maps:
            self.maps[algorithm] = self.run('adaptive',compute)
        return self.maps[algorithm]

    def support(self):
        if 'support' not in self.maps:
            def combine():
                smooth = gaussian(self.gray,6)
                _,otsu = otsu_dark(smooth)
                i6 = self.maps['i6'] = smooth.astype(np.float32)
                self.maps['global'] = (i6 <= min(255.,otsu+10)) & (i6 < float(np.median(i6))-20)
                return local | self.maps['global']
            _,_,local = self.local('sauvola')
            self.maps['support'] = self.run('adaptive',combine)
        return self.maps['support']


def independent(evidence,params,diagnostics=False,winner_map=False):
    algorithm = params['algorithm']
    info = {}
    if algorithm in ('sauvola','niblack'):
        threshold, raw, candidate = evidence.local(algorithm)
        info.update(local_threshold=threshold,adaptive=raw,contrast_rejected=raw & ~candidate)
    else:
        support = evidence.support()
        if algorithm == 'directional':
            response,index = evidence.run('directional',lambda: directional_response(evidence.maps['i1'],diagnostics))
            ensure_finite(response)
            threshold = params['threshold']
            response_mask = response >= threshold
            if index is not None:
                info['winners'] = index
                info['winner_map'] = winner_map
        else:
            image = evidence.gray.astype(np.float32)/np.float32(255)
            options = dict(sigmas=SCALES,black_ridges=True,mode='reflect')
            if algorithm == 'sato':
                response = evidence.run('sato',lambda: sato(image,**options))
            else:
                response = evidence.run('frangi',lambda: frangi_dark(image))
            response_mask,threshold,p995 = threshold_response(response,params['floor'])
            info['positive_p995'] = p995
        def grow():
            raw_seeds = response_mask & support & evidence.maps['contrast_mask']
            _,labels,stats,_ = cv2.connectedComponentsWithStats(raw_seeds.astype(np.uint8),connectivity=8)
            keep = stats[:,cv2.CC_STAT_AREA] >= 16
            keep[0] = False
            seeds = keep[labels]
            candidate = reconstruct(seeds,support,8,16)[0]
            assert not np.any(seeds & ~candidate) and not np.any(candidate & ~support)
            return raw_seeds,seeds,candidate,int(keep.sum())
        raw_seeds,seeds,candidate,n_seeds = evidence.run('reconstruction',grow)
        info.update(response=response,response_mask=response_mask,response_threshold=threshold,support=support,
                    raw_seeds=raw_seeds,seeds=seeds,seed_components=n_seeds,reconstructed=candidate,
                    reconstruction_added=candidate & ~seeds)
    stages,holes = evidence.run('postprocess',lambda: postprocess(candidate,True))
    return {**info,**stages,'holes_filled':holes}


def consensus(evidence):
    a = independent(evidence,{'algorithm':'directional','threshold':12})['final']
    b = independent(evidence,{'algorithm':'sato','floor':.01})['final']
    c = independent(evidence,{'algorithm':'sauvola'})['final']
    votes = a.astype(np.uint8) + b.astype(np.uint8) + c.astype(np.uint8)
    stages,holes = evidence.run('postprocess',lambda: postprocess(votes >= 2,False))
    return dict(stages,a=a,b=b,c=c,votes=votes,consensus_final=stages['final'],holes_filled=holes)


def segment_directional(image,params,diagnostics, *, winner_map=True):
    from .segmentation import segment
    if not params:
        params = directional_configurations('A')[0]['parameters']
    group = params['group']
    if group == 'CTRL':
        result = segment(image,params['control_method'],params['control_parameters'],diagnostics)
        if not diagnostics:
            return result
        mask,stages,_ = result
        return mask,{**stages,'directional_control':True},params
    evidence = ImageEvidence(image)
    if group == 'D':
        data = consensus(evidence)
        if 'reference' in params:
            reference = segment(image,'E11',params['reference']) != 0
            data.update(reference=reference,final=reference | data['consensus_final'])
    else:
        data = independent(evidence,params,diagnostics,winner_map)
    final = data['final'].astype(np.uint8)
    assert final.shape == image.shape[:2]
    if not diagnostics:
        return final
    data.update(evidence.times,algorithm=params.get('algorithm'),group=group,skimage_version=skimage.__version__)
    panels = [('rgb','RGB original',image),('i0','Grayscale I0',evidence.gray)]
    for key,title in [('i1','Gaussian I1'),('i6','Gaussian I6'),('contrast','Contraste local'),
                      ('contrast_mask','Evidência de contraste'),('global','Candidata global permissiva')]:
        if key in evidence.maps:
            value = evidence.maps[key]
            suffix = '_mask' if value.dtype == bool else ''
            panel_key = 'e13_contrast' if key == 'contrast' else key+suffix
            if key in ('i1','i6'):
                value = value.astype(np.uint8)
            panels.append((panel_key,title,value.astype(np.uint8) if suffix else value))
    if group in ('A','B'):
        panels.append(('local_support_mask','Candidata Sauvola com contraste',evidence.maps['sauvola'][2].astype(np.uint8)))
        panels.append(('e13_threshold','Limiar Sauvola do suporte',evidence.maps['sauvola'][0]))
    if 'response' in data:
        panels.append(('e13_'+params['algorithm'],'Resposta '+params['algorithm'],data['response']))
    if data.get('winner_map'):
        index = data['winners']
        panels.extend([('e13_angle','Orientação predominante',np.where(index != 255,(index%8)*22.5,np.nan)),
                       ('e13_width','Largura predominante',np.where(index != 255,np.take(WIDTHS,index//8,mode='clip'),np.nan))])
    if 'local_threshold' in data:
        panels.append(('e13_threshold','Limiar '+params['algorithm'],data['local_threshold']))
    if 'votes' in data:
        panels.append(('e13_votes','Consenso de A-01, B-01 e C-01',data['votes']))
    titles = dict(response_mask='Resposta acima do limiar',support='Suporte W',raw_seeds='Sementes brutas',seeds='Sementes filtradas',
                  reconstructed='Reconstrução',adaptive='Máscara adaptativa bruta',contrast_rejected='Descartada por contraste',
                  candidate='Candidata ao pós-processamento',closed='Fechamento',holes='Buracos preenchidos',filled='Após preenchimento',
                  rejected='Componentes rejeitados',consensus_final='Consenso após seleção',reference='Referência E11-A-01',
                  a='E13-A-01',b='E13-B-01',c='E13-C-01')
    panels.extend((key+'_mask',title,data[key].astype(np.uint8)) for key,title in titles.items() if key in data)
    accepted = data.get('consensus_final',data['final'])
    panels.extend([('accepted_mask','Componentes aceitos',accepted.astype(np.uint8)),('final_mask','Máscara final',final)])
    return final,dict(differential_stages=panels,directional=data),params


def pixel_counts(mask,truth,prefix):
    tp = int(np.count_nonzero(mask & truth))
    size = int(np.count_nonzero(mask))
    return {prefix+'_pixels':size,prefix+'_tp':tp,prefix+'_fp':size-tp}


def recovery_ratios(values):
    return {key:values['added_tp']/values[den] if values[den] else None
            for key,den in [('added_precision','added_pixels'),('reference_fn_recovered','reference_fn')]
            if den in values}


def directional_metrics(stages,truth):
    if stages.get('directional_control'):
        return {}
    data = stages['directional']
    real = truth != 0
    counts = {k:data[k] for k in ('seed_components','holes_filled','response_threshold','skimage_version') if k in data}
    counts.update({k:data[k] for k in data if k.endswith('_seconds')})
    for key in STAGES:
        if key in data:
            counts.update(pixel_counts(data[key],real,key))
    info = {}
    if 'response' in data:
        response = data['response']
        info['response'] = {'min':float(response.min()),'max':float(response.max()),
                            **{f'p{q}':float(v) for q,v in zip(PERCENTILES,np.percentile(response,PERCENTILES))}}
        if 'positive_p995' in data:
            info['positive_p995'] = data['positive_p995']
    if 'winners' in data:
        winner = data['winners'][data['seeds']]
        winner = winner[winner != 255]
        info['orientations'] = np.bincount(winner%8,minlength=8).tolist()
        info['widths'] = np.bincount(winner//8,minlength=3).tolist()
    if 'local_threshold' in data:
        info['threshold_histogram'] = np.histogram(data['local_threshold'],bins=LOCAL_BINS)[0].tolist()
    if 'votes' in data:
        a,b,c,votes = (data[key] for key in ('a','b','c','votes'))
        for name,mask in [('a',a),('b',b),('c',c)]:
            counts['area_'+name] = int(mask.sum())
            counts['exclusive_'+name] = int((mask & (votes == 1)).sum())
        for name,mask in [('ab',a & b),('ac',a & c),('bc',b & c),('abc',votes == 3)]:
            counts['overlap_'+name] = int(mask.sum())
        for n in range(4):
            counts.update(pixel_counts(votes == n,real,f'votes_{n}'))
    if 'reference' in data:
        ref = data['reference']
        assert not np.any(ref & ~data['final'])
        counts.update(pixel_counts(data['final'] & ~ref,real,'added'))
        counts.update(reference_pixels=int(ref.sum()),reference_fn=int((real & ~ref).sum()),
                      empty_reference_recovered=int(not ref.any() and data['final'].any()),
                      empty_reference_with_tp=int(not ref.any() and counts['added_tp'] > 0),
                      empty_reference_with_fp=int(not ref.any() and counts['added_fp'] > 0))
    return {**counts,**recovery_ratios(counts),'directional_diagnostics':info}


def summarize_directional(rows):
    values = {key:sum(row[key] for row in rows) for key in (*COUNTS,*(s+'_seconds' for s in TIMINGS))
              if key in rows[0]}
    diagnostics = [row['directional_diagnostics'] for row in rows]
    for field in ('orientations','widths','threshold_histogram'):
        if field in diagnostics[0]:
            values[field] = np.sum([d[field] for d in diagnostics],axis=0).tolist()
    if 'threshold_histogram' in values:
        values['threshold_histogram_edges'] = LOCAL_BINS
    if 'orientations' in values:
        values['orientation_degrees'] = [float(a) for a in ANGLES]
        values['nominal_widths'] = WIDTHS
    if 'response' in diagnostics[0]:
        responses = [d['response'] for d in diagnostics]
        values.update(response_min=min(r['min'] for r in responses),response_max=max(r['max'] for r in responses),
                      response_mean_image_percentiles={f'p{q}':float(np.mean([r[f'p{q}'] for r in responses]))
                                                       for q in PERCENTILES},
                      response_threshold_mean=float(np.mean([row['response_threshold'] for row in rows])))
    values['skimage_version'] = rows[0]['skimage_version']
    return {**values,**recovery_ratios(values)}
