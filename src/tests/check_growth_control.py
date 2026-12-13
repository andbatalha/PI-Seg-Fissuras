"""Synthetic E10.1 checks, with explicit substitutes when libraries are absent."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import numpy as np


def check(g):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    from src.candidate_recovery import recovery_configurations
    configs = g.growth_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 10
    assert [c['parameters']['control'] for c in configs[-2:]] == [
        c['parameters'] for c in recovery_configurations('A')[1:]]
    for c in configs[-2:]:
        expected = np.ones((2,2), np.uint8)
        with patch.object(segmentation,'segment',return_value=expected) as delegated:
            assert g.segment_growth(None,c['parameters'],False) is expected
            delegated.assert_called_once_with(None,'E08.2',c['parameters']['control'],False)
    p = g.growth_configurations('C')[0]['parameters']
    m5 = np.zeros((100,100), bool)
    m5[1,3:35] = True
    longitudinal = m5.copy()
    longitudinal[1,35:70] = True
    lateral = m5.copy()
    lateral[:7,3:35] = True
    mixed = lateral | longitudinal
    mixed[1:32,50] = True
    mixed[50,4:40] = True
    curved = longitudinal.copy()
    for x in range(70,95):
        curved[1+(x-70)//3,x] = True
    small = m5.copy()
    small[1,35:44] = True
    blank = np.zeros_like(m5)
    for permissive in (lateral,longitudinal,mixed,curved,small,m5):
        middle, info = g.limit_growth(m5,permissive,p)
        spatial, _ = g.limit_growth(m5,permissive,{'radius':2})
        assert not np.any(m5 & ~middle) and not np.any(middle & ~permissive)
        assert not np.any(middle & ~info['allowed'])
        assert np.array_equal(g.reconstruct(m5,middle,8)[0],middle)
        assert not middle[50].any()
        if info['valid'] is None or not info['valid'].any():
            assert np.array_equal(middle,spatial)
        if permissive is small:
            assert info['valid_segments'] == 0
        if permissive is longitudinal:
            assert middle.sum() > spatial.sum()
        if permissive is m5:
            assert info['distance'] is None
    middle, info = g.limit_growth(blank,longitudinal,p)
    assert info['fallback'] and np.array_equal(middle,longitudinal)
    assert not g.limit_growth(blank,blank,p)[0].any()
    try:
        g.limit_growth(m5,blank,p)
    except ValueError as exc:
        assert 'M5' in str(exc)
    else:
        raise AssertionError('M5 outside M15 must fail')
    middle, info = g.limit_growth(m5,mixed,p)
    truth = longitudinal
    final, _, _, details = g.fusion.fuse({'M':middle,'D':m5}, {'selection':[256,.25]})
    assert np.array_equal(final,details['accepted'][details['labels']])
    assert not np.any(final & ~middle)
    stages = dict(growth=info, fusion_masks={'M':m5,'D':m5}, fusion_intermediate=middle,
                  fusion_votes=None,fusion_components=details,fusion_control=False)
    values = g.growth_metrics(stages,truth,final)
    assert values['available_tp'] == values['recovered_tp']+values['rejected_tp']
    assert values['available_fp'] == values['recovered_fp']+values['rejected_fp']
    assert values['selection_removed_tp']+values['selection_removed_fp'] == int((middle & ~final).sum())
    counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8), final.astype(np.uint8))
    values.update(id='synthetic',category='positive',counts=counts,metrics=evaluation.calculate_metrics(counts),
                  growth_evaluation=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E10.1-synthetic'
        folder.mkdir()
        key = 'E10.1-C-01'
        parameter_sweep._checkpoint(folder,configs,{key:[values]},{key:'synthetic'},'train',42,{}, {key:0})
        assert experiment_catalog.catalog(Path(tmp))[0]['family'] == 'E10'
        saved = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert saved[key]['fusion']['recovered_tp'] == values['recovered_tp']
        assert 'recovered_tp' in (folder/'per_image.csv').read_text(encoding='utf-8')
    strong = m5.astype(np.uint8)
    gray = np.full(m5.shape,255,np.uint8)
    gray[1,3:35] = 0
    gray[1,35:40] = 18
    gray[1,40:45] = 20
    gray[1,45:50] = 22
    params = p['hysteresis']
    with patch.object(segmentation,'segment',return_value=(strong,
            {'diagnostic_values':{'otsu_threshold':10,'contrast_threshold':30},'preprocessed':gray}, {})) as seed:
        masks = g.hysteresis_masks(None,params,[5,8,10,12,15])
        assert seed.call_count == 1
    assert all(not np.any(a & ~b) for a,b in zip(masks,masks[1:]))
    assert masks[1].sum() < masks[2].sum() < masks[3].sum()
    check_inspection(g)


def check_inspection(g):
    """Execute the inspector entry point and diagnostic renderer without Streamlit."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src import segmentation
    from src.candidate_recovery import recovery_configurations
    from src.evaluation import calculate_evaluation_counts, calculate_metrics

    m5 = np.zeros((12, 20), bool)
    m5[4, 3:15] = True
    median = m5.copy()
    gaussian = np.zeros_like(m5)
    gaussian[4, 3:9] = True
    image = np.zeros((*m5.shape, 3), np.uint8)
    st = Mock()
    ns = dict(np=np, json=json, st=st, pd=SimpleNamespace(DataFrame=lambda rows: rows), DATASET=Path('.'),
              _ensure_segmentation_api=lambda: None, calculate_evaluation_counts=calculate_evaluation_counts,
              calculate_metrics=calculate_metrics, load_sample=lambda *_: (image, m5.astype(np.uint8)),
              _load_split_map=lambda *_: {'example': {'image_path':'synthetic','category':'positive'}})
    tree = ast.parse(Path('src/inspector_app.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('_inspect_one', '_fusion_diagnostics', '_diagnostic_stages'):
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'inspector_app.py', 'exec'), ns)
    real_segment = segmentation.segment
    def segment(rgb, method, params, return_intermediates=False):
        if method == 'E04.2':
            return m5.astype(np.uint8)
        if method == 'E06.1':
            assert 'G' in expected, 'Chamou o diferencial gaussiano sem evidência G'
            return gaussian.astype(np.uint8)
        if method == 'E06.2':
            assert 'D' in expected
            return median.astype(np.uint8)
        return real_segment(rgb, method, params, return_intermediates)
    ns['segment'] = segment
    historical_file = Path('results/cracks4k/experiments/E10.1/configuration.json')
    growth_config = g.growth_configurations('B')[1]
    if historical_file.exists():
        stored = json.loads(historical_file.read_text(encoding='utf-8'))
        growth_config['parameters'] = stored['parameters']['E10.1-B-02']
    both = g.fusion.fusion_configurations('B')[1]
    only_g = dict(both, parameters={**both['parameters'],
        'sources': {key: value for key, value in both['parameters']['sources'].items() if key != 'D'}})
    cases = [(growth_config, 'D'), *[(c,'D') for c in recovery_configurations('A')[1:]],
             (both,'GD'), (only_g,'G')]
    with patch.object(segmentation, 'segment', segment), patch.object(g, 'hysteresis_masks', return_value=[m5,m5]):
        for config, expected in cases:
            st.reset_mock()
            inspected = ns['_inspect_one']('example',config['method'],json.dumps(config['parameters']),'',0)
            stages = inspected['stages']
            panels = {key for key, _, _ in ns['_diagnostic_stages'](stages)}
            assert panels.intersection({'G_mask','D_mask'}) == {key+'_mask' for key in expected}
            assert set(stages['fusion_components']['shared']) == set(expected+'E')
            ns['_fusion_diagnostics'](inspected)
            st.caption.assert_called_once_with('Evidência do suporte diferencial: ' + ' ∪ '.join(expected))
            row = st.dataframe.call_args.args[0][0]
            assert row['Suporte'] == (1 if 'D' in expected else .5)
            assert {key for key in ('G','D') if 'Pixels em comum com '+key in row} == set(expected)


def main():
    for file in Path('src').rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'))
    try:
        from src import growth_control as g
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','skimage'):
            raise
        from src.tests.check_adaptive_refinement import components
        modules = {name:ModuleType(name) for name in ('cv2','skimage','skimage.filters','skimage.morphology')}
        cv = modules['cv2']
        cv.connectedComponents = components
        def stats(mask, connectivity=8):
            n,labels = components(mask,connectivity)
            result = np.zeros((n,5),int)
            result[:,4] = np.bincount(labels.ravel(),minlength=n)
            return n,labels,result,None
        def distance(mask,*_):
            anchors = np.argwhere(mask == 0)
            points = np.indices(mask.shape).reshape(2,-1).T
            return np.sqrt(((points[:,None]-anchors)**2).sum(axis=2).min(axis=1)).reshape(mask.shape)
        def dilate(mask,kernel):
            h,w = mask.shape
            padded = np.pad(mask,1)
            return np.maximum.reduce([padded[y:y+h,x:x+w] for y,x in np.argwhere(kernel)])
        cv.connectedComponentsWithStats, cv.CC_STAT_AREA = stats,4
        cv.DIST_L2, cv.DIST_MASK_PRECISE, cv.distanceTransform, cv.dilate = 2,0,distance,dilate
        modules['skimage.filters'].frangi = None
        def supplied_skeleton(mask,method):
            assert method == 'zhang'
            result = mask.copy()
            if mask.shape == (100,100) and mask[6,3]:
                result[:7,3:35] = False
                result[1,3:35] = True
            return result
        modules['skimage.morphology'].skeletonize = supplied_skeleton
        with patch.dict(sys.modules,modules):
            from src import growth_control
            check(growth_control)
        print('PASS E10.1 with supplied skeletons and substitute OpenCV operations.')
    else:
        check(g)
        print('PASS E10.1 with OpenCV and Zhang.')


if __name__ == '__main__':
    main()
