"""Synthetic E12 checks, using real libraries when installed."""
import ast
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np


def components(mask, connectivity=8):
    labels = np.zeros(mask.shape,np.int32)
    neighbors = [(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)
                 if (dy or dx) and (connectivity == 8 or not (dy and dx))]
    count = 0
    for point in zip(*np.where(mask)):
        if labels[point]:
            continue
        count += 1
        pending = [point]
        labels[point] = count
        while pending:
            y,x = pending.pop()
            for dy,dx in neighbors:
                a,b = y+dy,x+dx
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a,b] and not labels[a,b]:
                    labels[a,b] = count
                    pending.append((a,b))
    return count+1,labels


@contextmanager
def libraries(real):
    if real:
        from src import adaptive_resegmentation
        yield adaptive_resegmentation
        return
    names = ('cv2','scipy','scipy.ndimage','skimage','skimage.segmentation','skimage.morphology','skimage.filters')
    mods = {name:ModuleType(name) for name in names}
    cv = mods['cv2']
    cv.CV_32F,cv.BORDER_REFLECT_101,cv.COLOR_RGB2GRAY = 5,4,0
    cv.connectedComponents = components
    cv.cvtColor = lambda image, code: image[...,0]
    cv.GaussianBlur = lambda image, size, sigmaX: image.copy()
    def box_filter(image, depth, kernel, normalize, borderType):
        assert depth == cv.CV_32F and not normalize and borderType == cv.BORDER_REFLECT_101
        assert image.dtype == np.float32
        w = kernel[0]
        padded = np.pad(image,w//2,mode='reflect')
        integral = np.pad(padded,((1,0),(1,0))).cumsum(0,dtype=np.float64).cumsum(1)
        return (integral[w:,w:]-integral[w:,:-w]-integral[:-w,w:]+integral[:-w,:-w]).astype(np.float32)
    def edt(mask):
        points = np.indices(mask.shape).reshape(2,-1).T
        anchors = np.argwhere(~mask)
        assert len(anchors), 'EDT called without reference pixels'
        chunks = np.array_split(points,max(1,len(points)//64))
        return np.concatenate([np.sqrt(np.min(((part[:,None]-anchors)**2).sum(2),axis=1))
                               for part in chunks]).reshape(mask.shape)
    def dilate(mask,kernel):
        h,w = mask.shape
        padded = np.pad(mask,1)
        return np.maximum.reduce([padded[y:y+h,x:x+w] for y,x in np.argwhere(kernel)])
    def contour(image,num_iter,init_level_set,smoothing,lambda1,lambda2,iter_callback=None):
        assert image.dtype == np.float32 and 0 <= image.min() <= image.max() <= 1
        assert (num_iter,smoothing,lambda1) == (12,1,1.) and lambda2 in (.7,1.)
        mask = init_level_set.astype(np.uint8)
        if iter_callback:
            iter_callback(mask)
        for _ in range(num_iter):
            mask[:] = (dilate(mask,np.ones((3,3))) != 0) & (image < .4)
            if iter_callback:
                iter_callback(mask)
        return mask
    cv.boxFilter,cv.dilate = box_filter,dilate
    mods['scipy.ndimage'].distance_transform_edt = edt
    mods['skimage.segmentation'].morphological_chan_vese = contour
    mods['skimage.morphology'].skeletonize = mods['skimage.filters'].frangi = None
    with patch.dict(sys.modules,mods):
        from src import adaptive_resegmentation
        yield adaptive_resegmentation


def scene(variable=False):
    shape = (75,120)
    gray = np.broadcast_to(np.arange(shape[1])//3 + 140 if variable else np.full(shape[1],175),shape).copy()
    gray[:50,47:62] = 30                       # wide crack touching an image edge
    gray[50:,53:56] = 35                       # thin continuation
    gray[28:34,92:100] = 25                    # isolated dark stain
    main = np.zeros(shape,bool)
    main[:29,44:65] = True                     # initial overestimate
    main[34:54,49:60] = True                   # gap and narrower initialization
    truth = np.zeros(shape,bool)
    truth[:50,47:62] = True
    truth[50:,53:56] = True
    return np.repeat(gray.astype(np.uint8)[...,None],3,axis=2),main,truth


def contour_case(task):
    real, variable, index = task
    with libraries(real) as e:
        rgb, main, _ = scene(variable)
        params = e.resegmentation_configurations('B')[index]['parameters']
        final,data = e.resegment(rgb,main,params)
        assert not data['snapshots']
        return final


def checks(e):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    configs = e.resegmentation_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 10
    assert [len(e.resegmentation_configurations(g)) for g in ('A','B','C','CTRL')] == [5,2,1,2]
    for folder, ident, config in [('E10.1','E10.1-B-02',configs[-2]),('E11','E11-A-01',configs[-1])]:
        artifact = Path('results/cracks4k/experiments')/folder/'configuration.json'
        if artifact.exists():
            stored = json.loads(artifact.read_text(encoding='utf-8'))
            assert config['parameters']['control_parameters'] == stored['parameters'][ident]
    params = configs[1]['parameters']
    for variable in (False,True):
        rgb,main,truth = scene(variable)
        final,data = e.resegment(rgb,main,params)
        assert final.shape == main.shape and not data['fallback']
        assert data['marker'].any() and data['valid'].any()
        assert all(np.isfinite(data[key]).all() for key in ('aux','f','b','contrast','threshold'))
        assert not np.any(data['intermediate'] & ~data['roi'])
        assert not np.any(data['intermediate'] & ~data['candidate'])
        assert np.array_equal(final & ~data['intermediate'],data['holes'])
        assert int((final & truth & ~main).sum()) > 0
        assert int((~final & main & ~truth).sum()) > 0
        assert not final[30,95]               # isolated stain stays disconnected
    for initial,reason in ((np.zeros_like(main),'empty_initial'),(np.ones_like(main),'full_initial')):
        with patch.object(e,'distance_transform_edt',side_effect=AssertionError('unexpected EDT')):
            final,data = e.resegment(rgb,initial,params)
            assert np.array_equal(final,initial) and data['fallback'] == reason
    thin = np.zeros_like(main); thin[:,52] = True
    assert e.resegment(rgb,thin,params)[1]['fallback'] == 'insufficient_seeds'
    nearly_full = np.ones_like(main); nearly_full[0,0] = False
    assert e.resegment(rgb,nearly_full,params)[1]['fallback'] == 'insufficient_seeds'
    _, low_contrast = e.resegment(np.full_like(rgb,128),main,params)
    assert not low_contrast['valid'].any()
    assert np.array_equal(low_contrast['candidate'],main)
    support = np.ones((3,520),bool); marker = np.zeros_like(support); marker[1,0] = True
    limited = e.reconstruct(marker,support,8,512)[0]
    assert limited[1,512] and not limited[:,513:].any()
    shape = main.shape
    with patch.object(e,'masked_means',side_effect=[(np.full(shape,40),np.zeros(shape)),
                                                   (np.full(shape,40),np.full(shape,20))]):
        final,data = e.resegment(np.full_like(rgb,200),main,params)
        assert data['fallback'] == 'empty_marker' and np.array_equal(final,main)
    # Force a known evolution to verify post-evolution clipping and filling outside ROI.
    ring = np.zeros((95,95),bool)
    ring[5:90,5] = ring[5:90,89] = True
    ring[5,5:90] = ring[89,5:90] = True
    raw = ring.copy(); raw[47,47] = True
    b_params = e.resegmentation_configurations('B')[0]['parameters']
    def scripted_contour(*args,**kwargs):
        for _ in range(13):
            kwargs['iter_callback'](raw)
        return raw
    with patch.object(e,'morphological_chan_vese',side_effect=scripted_contour):
        final,data = e.resegment(np.zeros((*ring.shape,3),np.uint8),ring,b_params,capture_evolution=True)
    assert set(data['snapshots']) == {0,4,8,12}
    assert not data['intermediate'][47,47] and final[47,47] and not data['roi'][47,47]
    stats = e.resegmentation_metrics({'resegmentation':data},final,final)
    assert stats['roi_clipped_removed_pixels'] == 1 and stats['filled_outside_roi'] > 0
    saved = {}
    inspected = None
    for cfg in configs:
        p = cfg['parameters']
        if p['group'] == 'CTRL':
            with patch.object(segmentation,'segment',return_value=(main.astype(np.uint8),{},{})) as source:
                pred,stages,_ = e.segment_resegmentation(rgb,p,True)
                source.assert_called_once_with(rgb,p['control_method'],p['control_parameters'],True)
                assert np.array_equal(pred,main)
        elif p['group'] == 'C':
            with patch.object(e,'hysteresis_masks',return_value=[truth]) as source:
                pred,stages,_ = e.segment_resegmentation(rgb,p,True)
                source.assert_called_once_with(rgb,p['reference']['hysteresis'],[15])
                assert np.array_equal(stages['resegmentation']['initial'],truth)
        else:
            with patch.object(segmentation,'segment',return_value=main.astype(np.uint8)) as source:
                pred,stages,_ = e.segment_resegmentation(rgb,p,True,capture_evolution=False)
                source.assert_called_once_with(rgb,'E10.1',p['reference'])
                assert not stages['resegmentation']['snapshots']
                if p['group'] == 'A':
                    inspected = dict(stages=stages,truth=truth,prediction=pred)
        stats = e.resegmentation_metrics(stages,truth,pred)
        if stats:
            before = stages['resegmentation']['initial']
            assert stats['added_tp']+stats['added_fp'] == int(((pred != 0) & ~before).sum())
            assert stats['removed_tp']+stats['removed_fp'] == int(((pred == 0) & before).sum())
        counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),pred)
        saved[cfg['id']] = [dict(id='synthetic',category='positive',counts=counts,
                                 metrics=evaluation.calculate_metrics(counts),resegmentation_evaluation=True,**stats)]
    assert inspected is not None
    st = Mock()
    path = Path('src/inspector_app.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_resegmentation_diagnostics')
    ns = dict(np=np,st=st)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    ns['_resegmentation_diagnostics'](inspected)
    assert st.image.call_count == 2 and st.json.call_count == 1
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E12-synthetic'; folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,saved,dict.fromkeys(saved,'synthetic'),
                                    'train',42,{},dict.fromkeys(saved,0))
        entries = experiment_catalog.catalog(Path(tmp))
        assert len(entries) == 10 and all(entry['family'] == 'E12' for entry in entries)
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert metrics['E12-A-01']['resegmentation']['initial_area'] == int(main.sum())
        assert 'local_histograms' in (folder/'per_image.csv').read_text(encoding='utf-8')


def main():
    for path in Path('src').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    real = all(importlib.util.find_spec(name) is not None for name in ('cv2','scipy','skimage'))
    with libraries(real) as e:
        checks(e)
    tasks = [(real,variable,index) for variable in (False,True) for index in (0,1)]
    expected = list(map(contour_case,tasks))
    # Reverse the order to expose state that could leak across tasks in a worker.
    with ProcessPoolExecutor(max_workers=2) as pool:
        observed = list(pool.map(contour_case,reversed(tasks)))[::-1]
    assert all(np.array_equal(left,right) for left,right in zip(expected,observed))
    print('PASS E12 with real OpenCV, SciPy and scikit-image.' if real else
          'PASS E12 with substitutes for OpenCV, SciPy and scikit-image.')
    print('PASS sequential/parallel agreement for the libraries used in this run.')


if __name__ == '__main__':
    main()
