"""E10.3 synthetic regression checks."""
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
    configs = e.local_contrast_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 5
    marker = np.zeros((100,100),bool); marker[40,10] = True
    response = np.zeros(marker.shape,np.uint8)
    response[40,11:80] = 25
    response[40,11:25] = 35
    response[41:46,20:24] = 35
    response[60:65,30:38] = 40
    high, _ = e.recover(marker,response,30,32)
    low, weak = e.recover(marker,response,20,32)
    assert not np.any(high & ~low) and np.all(low[marker])
    assert low[40,42] and not low[40,43] and not low[60:65].any()
    assert high[44,22] and not np.any(low & ~(marker | weak))
    assert not e.recover(np.zeros_like(marker),response,20,32)[0].any()
    assert np.array_equal(e.recover(marker,np.zeros_like(response),20,32)[0],marker)
    if real:
        from src.preprocessing import filter_components
        fine = np.zeros((200,200),np.uint8)
        fine[70:80,15:175] = 1
        assert not filter_components(fine,4096,connectivity=8)[0].any()
        assert np.array_equal(filter_components(fine,1024,connectivity=8)[0],fine)
        y,x = np.indices(marker.shape)
        gray = (155 + x//3 + y//4).astype(np.uint8)
        gray[38:43,10:75] = 30
        rgb = np.repeat(gray[...,None],3,axis=2)
        _,_,bh = e.black_hat(rgb,2,63)
        assert bh.dtype == np.uint8 and bh[40,45] > bh[10,45]
    params = configs[0]['parameters']
    reference = params['reference']
    raw_seed = marker.copy()
    raw_seed[45,10:45] = True
    truth = marker.copy(); truth[40,10:50] = True
    m15 = truth.copy(); m15[40,35:] = False
    middle = marker.copy(); middle[40,10:22] = True
    rgb = np.zeros((*marker.shape,3),np.uint8)
    stages = dict(growth=dict(m5=marker,m15=m15),growth_seed=marker,growth_raw_seed=raw_seed,
                  fusion_intermediate=middle,fusion_components={'accepted':np.array([False,True])},
                  differential_stages=[('final_mask','Final',marker.astype(np.uint8))])
    rows = {}
    inspect_cases = []
    for config in configs:
        params = config['parameters']
        group = params['group']
        def historical(image, used, diagnostics, include_seed=False):
            assert diagnostics and include_seed
            expected_area = params.get('seed_area',4096)
            assert used['hysteresis']['seed_parameters']['min_area'] == expected_area
            assert used['median']['min_area'] == 4096
            return marker.astype(np.uint8), stages, used
        with patch.object(e,'segment_growth',side_effect=historical) as base, patch.object(
                e,'black_hat',return_value=(response,response,response)), patch.object(
                segmentation,'segment',return_value=(marker.astype(np.uint8),stages,reference)) as control:
            pred, info, _ = e.segment_local_contrast(rgb,params,True)
            if group == 'CTRL':
                control.assert_called_once_with(rgb,'E10.1',reference,True)
                assert np.array_equal(pred,marker)
            else:
                assert base.call_count == 1
        stats = e.local_metrics(info,truth,pred)
        counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),pred)
        if group == 'A':
            assert stats['initial_components'] == 2 and stats['seed_components'] == 1
        if group == 'B':
            assert stats['added_tp']+stats['added_fp'] == int(((pred != 0) & ~marker).sum())
            assert counts['TP'] >= 1 and evaluation.calculate_metrics(counts)['Recall'] >= 1/int(truth.sum())
        ids = {key for key,_,_ in info['differential_stages']}
        if group == 'B':
            assert {'black_hat','weak_mask','recovered_mask','reference_final_mask','final_mask'} <= ids
            inspect_cases.append(dict(stages={**info,'fusion_masks':{'M':marker}}, prediction=pred,
                                      truth=truth,parameters=params))
        rows[config['id']] = [dict(id='synthetic',category='positive',counts=counts,
                                   metrics=evaluation.calculate_metrics(counts),local_evaluation=True,**stats)]
    # Render the real stage dispatcher with a fake Streamlit surface.
    path = Path('src/inspector_app.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_stages_tab')
    st = Mock(); st.columns.return_value = [Mock(),Mock(),Mock()]
    historical_view = Mock()
    ns = dict(np=np,st=st,_fusion_diagnostics=historical_view,
              _show_differential_stage=Mock(),_diagnostic_stages=lambda s:s['differential_stages'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    for inspected in inspect_cases:
        ns['_stages_tab'](inspected)
        assert np.array_equal(historical_view.call_args.args[0]['prediction'],marker)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E10.3-synthetic'; folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,rows,dict.fromkeys(rows,'synthetic'),
                                    'train',42,{},dict.fromkeys(rows,0))
        assert len(experiment_catalog.catalog(Path(tmp))) == 5
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert metrics['E10.3-B-02']['local_contrast']['added_tp'] > 0
        assert 'seed_components' in (folder/'comparison.csv').read_text(encoding='utf-8')


def main():
    for path in Path('src').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    try:
        from src import local_contrast_recovery
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','skimage'):
            raise
        from src.tests.check_adaptive_refinement import components
        mods = {name:ModuleType(name) for name in ('cv2','skimage','skimage.filters','skimage.morphology')}
        mods['skimage.filters'].frangi = mods['skimage.morphology'].skeletonize = None
        def dilate(mask,kernel):
            h,w = mask.shape
            pad = np.pad(mask,1)
            return np.maximum.reduce([pad[y:y+h,x:x+w] for y,x in np.argwhere(kernel)])
        mods['cv2'].dilate = dilate
        mods['cv2'].connectedComponents = components
        with patch.dict(sys.modules,mods):
            from src import local_contrast_recovery
            check(local_contrast_recovery,False)
        print('PASS E10.3 with supplied Black-Hat and substitute OpenCV operations.')
    else:
        check(local_contrast_recovery,True)
        print('PASS E10.3 with OpenCV Black-Hat and reconstruction.')


if __name__ == '__main__':
    main()
