"""Synthetic E08.2 regression and checkpoint checks."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import numpy as np


def checks(r):
    from src import experiment_catalog, parameter_sweep, segmentation, evaluation
    configs = r.recovery_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 10
    assert configs[-1]['parameters']['control']['parameters'] == r.fusion.fusion_configurations('B')[1]['parameters']
    main = np.zeros((85, 150), bool)
    main[30, 10:100] = True
    guided = main.copy()
    guided[30, 100:125] = True
    guided[40, 10:90] = True
    guided[46, 25:100] = True
    guided[20:26, 30:36] = True
    guided[75, 10:100] = True
    raw_median = np.zeros_like(main)
    raw_median[40, 10:25] = True
    truth = main.copy()
    truth[40, 10:90] = True
    rgb = np.zeros((*main.shape,3), np.uint8)
    selected = {}
    saved = {}
    for c in configs:
        params = c['parameters']
        calls = []
        def source(image, method, values, diagnostics=False):
            calls.append((method, values))
            if method == 'E04.2':
                return main.astype(np.uint8)
            if method == 'E06.4':
                assert diagnostics and values['min_area'] == 32
                return guided.astype(np.uint8), {'pre_postprocessing_mask':guided}, values
            if method == 'E06.2':
                if params['group'] == 'B':
                    assert values['min_area'] == 0
                return raw_median.astype(np.uint8)
            return np.zeros_like(main,np.uint8)
        with patch.object(segmentation, 'segment', source):
            pred, stages, _ = r.segment_recovery(rgb, params, True)
        final = pred != 0
        if params['group'] == 'A':
            assert not np.any(final & ~main)
            assert (sum(method == 'E06.1' for method,_ in calls) == (params['main_delta'] == 15 and 'G' in params['sources']))
        if params['group'] == 'B':
            assert not np.any(main & ~final) and not np.any(final & ~(main | guided))
            assert not any(method == 'E06.1' for method,_ in calls)
            assert final[30,120] and not final[75,20] and not final[22,32]
            selected[params['recovery']] = final
        if params['group'] == 'C':
            assert not np.any(final & ~stages['fusion_intermediate'])
            details = stages['fusion_components']
            assert np.array_equal(final, details['accepted'][details['labels']])
        if params['group'] == 'CTRL':
            control = params['control']
            assert (control['method'],control['parameters']) in calls
            assert np.array_equal(final, main if control['method'] == 'E04.2' else np.zeros_like(main))
        metrics = r.recovery_metrics(stages, truth, pred)
        assert metrics['added_tp'] + metrics['added_fp'] == int((final & ~main).sum())
        assert metrics['removed_tp'] + metrics['removed_fp'] == int((main & ~final).sum())
        counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8), pred)
        saved[c['id']] = [dict(id='synthetic',category='positive',counts=counts,
                              metrics=evaluation.calculate_metrics(counts),**metrics)]
    b1,b2,b3 = (selected[i] for i in (1,2,3))
    assert not np.any(b1 & ~b3) and not np.any(b3 & ~b2)
    assert b2[40,20] and b2[46,30] and b3[40,20] and not b3[46,30]
    blank = np.zeros_like(main)
    params = r.recovery_configurations('B')[1]['parameters']
    assert not r.recover(blank,guided,None,params)[0].any()
    assert np.array_equal(r.recover(main,blank,None,params)[0], main)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)/'E08.2-synthetic'
        folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,saved,dict.fromkeys(saved,'synthetic'),
                                    'train',42,{},dict.fromkeys(saved,0))
        assert len(experiment_catalog.catalog(Path(temp))) == 10
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert metrics['E08.2-B-03']['fusion']['rejected_support'] > 0
        assert 'potential_fn_fraction' in (folder/'comparison.csv').read_text(encoding='utf-8')


def main():
    for file in Path('src').rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'))
    try:
        from src import candidate_recovery
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','skimage'):
            raise
        mods = {name: ModuleType(name) for name in ('cv2','skimage','skimage.filters','skimage.morphology')}
        mods['skimage.filters'].frangi = None
        mods['skimage.morphology'].skeletonize = None
        with patch.dict(sys.modules,mods):
            from src import candidate_recovery as r
            from src.tests.check_adaptive_refinement import components
            def mock_components(mask):
                n, labels = components(mask.astype(np.uint8))
                areas = np.bincount(labels.ravel(),minlength=n)
                areas[0] = 0
                skel = mask.copy()
                skel[20:26,30:36] = False
                return labels,skel,areas,np.bincount(labels[skel],minlength=n)
            def mock_distance(mask,*args):
                points = np.argwhere(mask == 0)
                coords = np.indices(mask.shape).reshape(2,-1).T
                return np.sqrt(np.min(((coords[:,None,:]-points)**2).sum(2),axis=1)).reshape(mask.shape)
            r.cv2.DIST_L2, r.cv2.DIST_MASK_PRECISE = 2,0
            r.cv2.distanceTransform = mock_distance
            with patch.object(r,'prepare_components',mock_components), patch.object(r.fusion,'prepare_components',mock_components):
                checks(r)
        print('PASS E08.2 with supplied labels, skeletons and distance transform.')
    else:
        checks(candidate_recovery)
        print('PASS E08.2 with real labeling, Zhang skeleton and distance transform.')


if __name__ == '__main__':
    main()
