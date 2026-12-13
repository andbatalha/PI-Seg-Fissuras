"""Synthetic E11 checks with OpenCV or explicit substitutes."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np


def check(e, real):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    configs = e.aggressive_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 13
    assert [len(e.aggressive_configurations(g)) for g in ('A','B','CTRL')] == [4,8,1]
    history = Path('results/cracks4k/experiments/E10.1/configuration.json')
    if history.exists():
        stored = json.loads(history.read_text(encoding='utf-8'))
        assert configs[-1]['parameters']['reference'] == stored['parameters']['E10.1-B-02']
    mask = np.zeros((220,220),bool)
    mask[30:42,20:75] = mask[30:42,84:145] = True
    mask[72,25:125] = True
    mask[120:190,10:50] = True
    mask[140:160,20:40] = False
    mask[120:190,125:200] = True
    mask[140:160,150:180] = False
    mask[148:152,175:200] = False
    mask[:9,205:213] = True
    filled, holes, count = e.fill_holes(mask)
    assert count == 1 and holes.sum() == 400 and filled[150,28] and not filled[150,160]
    assert not np.any(mask & ~filled)
    closed = e.closing(mask,31)
    assert closed[35,79] and not closed[170,90] and closed.shape == mask.shape
    expanded = e.dilate(mask,5)
    assert not np.any(mask & ~expanded) and expanded[71,50] and expanded[0,204]
    for constant in (np.zeros_like(mask),np.ones_like(mask)):
        assert np.array_equal(e.fill_holes(constant)[0],constant)
        assert np.array_equal(e.closing(constant,31),constant)
        assert np.array_equal(e.dilate(constant,5),constant)
    area = np.zeros_like(mask)
    area[0:55,0:80] = True
    area[100:200,120:210] = True
    low,high = (e.select_area(area,n) for n in (4096,8192))
    assert np.array_equal(low,area) and high.sum() == 9000 and not np.any(high & ~low)
    assert not e.select_area(mask,8192).any()
    after_morph = np.zeros_like(mask)
    after_morph[30:85,20:65] = after_morph[30:85,73:118] = True
    assert not e.select_area(after_morph,4096).any()
    assert e.select_area(e.closing(after_morph,31),4096).sum() >= 4096
    rgb = np.repeat(np.where(mask,30,190).astype(np.uint8)[...,None],3,axis=2)
    if real:
        _, original, _, _ = e.candidates(rgb,6,'original')
        baseline,stages,_ = segmentation.segment(rgb,'B00.10',
                                             dict(sigma=6,contrast_offset=35,min_area=4096,connectivity=8),True)
        assert np.array_equal(original,stages['pre_postprocessing_mask'])
        assert np.array_equal(e.select_area(original,4096),baseline)
    else:
        e.grayscale = lambda img: img[...,0]
        e.gaussian = lambda img,sigma: img
        e.otsu_dark = lambda img: ((img <= 80).astype(np.uint8),80.)
    _, original, _, _ = e.candidates(rgb,6,'original')
    _, permissive, original_t, used = e.candidates(rgb,6,'permissive')
    assert not np.any(original & ~permissive) and used == min(255,original_t+10)
    rows = {}
    last = None
    for config in configs:
        params = config['parameters']
        def reference(image,method,used):
            assert method == 'E10.1' and used == params['reference']
            return mask.astype(np.uint8)
        with patch.object(segmentation,'segment',side_effect=reference) as historical:
            pred,stages,_ = e.segment_aggressive(rgb,params,True)
            assert historical.call_count == (params['group'] != 'B')
        if params['group'] == 'CTRL':
            assert np.array_equal(pred,mask)
        final = pred != 0
        before = stages['aggressive_stages']['initial']
        values = e.aggressive_metrics(stages,mask,pred)
        assert values['added_tp']+values['added_fp'] == int((final & ~before).sum())
        assert values['removed_tp']+values['removed_fp'] == int((before & ~final).sum())
        if params['group'] == 'B':
            assert np.array_equal(final,e.select_area(stages['aggressive_stages']['filled'],params['min_area']))
            last = dict(stages=stages,truth=mask,prediction=pred)
        counts = evaluation.calculate_evaluation_counts(mask.astype(np.uint8),pred)
        rows[config['id']] = [dict(id='synthetic',category='positive',counts=counts,
                                   metrics=evaluation.calculate_metrics(counts),aggressive_evaluation=True,**values)]
    st = Mock()
    path = Path('src/inspector_app.py')
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                if isinstance(n,ast.FunctionDef) and n.name == '_aggressive_diagnostics')
    ns = dict(st=st,np=np)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    ns['_aggressive_diagnostics'](last)
    assert st.image.called and st.json.called
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E11-synthetic'; folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,rows,dict.fromkeys(rows,'synthetic'),
                                    'train',42,{},dict.fromkeys(rows,0))
        entries = experiment_catalog.catalog(Path(tmp))
        assert len(entries) == 13 and all(entry['family']=='E11' for entry in entries)
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert metrics['E11-A-01']['aggressive']['hole_area'] == 400
        assert 'otsu_used_mean' in (folder/'comparison.csv').read_text(encoding='utf-8')


def main():
    for path in Path('src').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    try:
        from src import aggressive_segmentation as e
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','skimage'):
            raise
        names = ('cv2','skimage','skimage.filters','skimage.morphology')
        mods = {name:ModuleType(name) for name in names}
        cv = mods['cv2']
        cv.MORPH_ELLIPSE,cv.BORDER_CONSTANT,cv.CC_STAT_AREA = 0,0,4
        def ellipse(_,size):
            r = size[0]//2
            y,x = np.ogrid[-r:r+1,-r:r+1]
            return y*y+x*x <= r*r
        def morphology(mask,kernel,borderType,borderValue,operation):
            r = kernel.shape[0]//2
            h,w = mask.shape
            padded = np.pad(mask,r,constant_values=borderValue)
            result = mask.copy()
            for y,x in np.argwhere(kernel):
                operation(result,padded[y:y+h,x:x+w],out=result)
            return result
        def components(mask,connectivity):
            labels = np.zeros(mask.shape,np.int32)
            h,w = mask.shape
            offsets = [(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)
                       if (dy or dx) and (connectivity == 8 or not (dy and dx))]
            count = 0
            for start in zip(*np.where(mask)):
                if labels[start]:
                    continue
                count += 1
                pending = [start]
                labels[start] = count
                while pending:
                    y,x = pending.pop()
                    for dy,dx in offsets:
                        a,b = y+dy,x+dx
                        if 0 <= a < h and 0 <= b < w and mask[a,b] and not labels[a,b]:
                            labels[a,b] = count
                            pending.append((a,b))
            return count+1,labels
        def stats(mask,connectivity):
            count,labels = components(mask,connectivity)
            data = np.zeros((count,5),int)
            data[:,4] = np.bincount(labels.ravel(),minlength=count)
            return count,labels,data,None
        cv.getStructuringElement,cv.connectedComponents,cv.connectedComponentsWithStats = ellipse,components,stats
        cv.dilate = lambda *args,**kwargs: morphology(*args,**kwargs,operation=np.maximum)
        cv.erode = lambda *args,**kwargs: morphology(*args,**kwargs,operation=np.minimum)
        mods['skimage.filters'].frangi = None
        mods['skimage.morphology'].skeletonize = None
        with patch.dict(sys.modules,mods):
            from src import aggressive_segmentation
            check(aggressive_segmentation,False)
        print('PASS E11 with substitute OpenCV operations.')
    else:
        check(e,True)
        print('PASS E11 with real OpenCV operations.')


if __name__ == '__main__':
    main()
