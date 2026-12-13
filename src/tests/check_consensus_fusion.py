"""Synthetic E08.1 checks. Run with python -B -m src.tests.check_consensus_fusion."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import numpy as np


def checks(f, real):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    from src.tests.check_adaptive_refinement import components

    def supplied_components(mask):
        count, labels = components(mask.astype(np.uint8))
        areas = np.bincount(labels.ravel(), minlength=count)
        areas[0] = 0
        return labels, mask.copy(), areas, areas.copy()

    configs = f.fusion_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 15
    directory = Path('results/cracks4k/experiments')
    for key, run, ident in [('M','E04.2','E04.2-A-05'),('G','E06.1','E06.1-B-09'),
                            ('D','E06.2','E06.2-B-06'),('R','E04.2','E04.2-C-02'),('F','E06.4','E06.4-B-06')]:
        cfg = json.loads((directory/run/'configuration.json').read_text(encoding='utf-8'))
        assert f.SOURCES[key][1] == cfg['parameters'][ident]
    assert configs[-2]['parameters']['control']['parameters'] == json.loads(
        (directory/'E04.2/configuration.json').read_text(encoding='utf-8'))['parameters']['E04.2-A-07']
    blank = np.zeros((20, 330), bool)
    main, g, d, r, guided = (blank.copy() for _ in range(5))
    main[1, 1:301] = True
    main[5, 10:15] = True
    main[9, 10:15] = True
    g[5, 10:12] = True
    g[15, 20:25] = d[15, 20:25] = True
    r[5:10, 12] = True
    guided[17, 30] = True
    supplied = dict(M=main, G=g, D=d, R=r, F=guided)
    truth = main | r
    rgb = np.zeros((*main.shape, 3), np.uint8)
    saved = {}
    for config in configs:
        params = config['parameters']
        source_masks = [(source, supplied[key]) for key, source in params['sources'].items()]
        control = params.get('control')
        if control and control != params['sources']['M']:
            source_masks.append((control, r))
        calls = []
        def source(image, method, parameters):
            entry = dict(method=method, parameters=parameters)
            calls.append(entry)
            return next(mask.astype(np.uint8) for ref,mask in source_masks if ref == entry)
        with patch.object(segmentation,'segment',source), patch.object(
                f,'prepare_components', f.prepare_components if real else supplied_components):
            pred, stages, _ = f.segment_fusion(rgb,params,True)
        assert calls == [ref for ref,_ in source_masks]
        final = pred != 0
        if control:
            assert np.array_equal(final, main if control == params['sources']['M'] else r)
        elif 'selection' in params:
            details = stages['fusion_components']
            assert np.array_equal(final, details['accepted'][details['labels']])
            assert not np.any(final & ~stages['fusion_intermediate'])
            if 'fusion' not in params:
                assert final[1,10] and final[5,14] and not final[9,14]
                assert not np.any(final & ~main)
            elif params['fusion'] == 'R':
                labels = details['labels']
                assert labels[5,12] == labels[9,12]
        else:
            mode = params['fusion']
            extra = {'intersection':g & d, 'votes':(g & d)|(g & guided)|(d & guided)}.get(mode)
            if extra is None:
                extra = supplied[mode]
            assert np.array_equal(final, main | extra)
        stats = f.fusion_metrics(stages,truth,pred)
        counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),pred)
        base_counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),main.astype(np.uint8))
        for key in ('TP','FP'):
            delta = counts[key]-base_counts[key]
            assert delta == stats['added_'+key.lower()]-stats['removed_'+key.lower()]
        if 'fusion' in params and 'selection' not in params:
            assert counts['TP'] >= base_counts['TP'] and counts['FP'] >= base_counts['FP']
            assert evaluation.calculate_metrics(counts)['Recall'] >= evaluation.calculate_metrics(base_counts)['Recall']
        if 'selection' in params and 'fusion' not in params:
            assert counts['TP'] <= base_counts['TP'] and counts['FP'] <= base_counts['FP']
            assert evaluation.calculate_metrics(counts)['Recall'] <= evaluation.calculate_metrics(base_counts)['Recall']
        if 'selection' in params and 'fusion' in params:
            for kind in ('tp','fp'):
                assert stats['added_'+kind]-stats['removed_'+kind] == (
                    stats['recovery_added_'+kind]-stats['selection_removed_'+kind])
        saved[config['id']] = [dict(id='synthetic',category='positive',counts=counts,
                                   metrics=evaluation.calculate_metrics(counts), **stats)]
    with patch.object(f,'prepare_components', f.prepare_components if real else supplied_components):
        assert not f.fuse(dict(M=blank,G=blank,D=blank),dict(selection=[256,.25]))[0].any()
    assert f.fuse(dict(M=blank,G=g,D=d,F=blank),dict(fusion='votes'))[0].sum() == 5
    assert np.array_equal(f.fuse(dict(M=main,G=blank),dict(fusion='G'))[0],main)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E08.1-synthetic'
        folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,saved,dict.fromkeys(saved,'synthetic'),
                                    'train',42,{},dict.fromkeys(saved,0))
        entries = experiment_catalog.catalog(Path(tmp))
        assert len(entries) == 15 and all(e['family'] == 'E08' and e['complete'] for e in entries)
        summary = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert summary['E08.1-A-06']['fusion']['auxiliary']['G']['extra_fp'] == 5
        assert summary['E08.1-A-06']['fusion']['consensus']['2'] == 5
        assert all((folder/name).is_file() for name in ('configuration.json','per_image.csv','comparison.csv'))


def main():
    for file in Path('src').rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'))
    try:
        from src import consensus_fusion
        import src.skeleton_connections
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','scipy','skimage'):
            raise
        modules = {name: ModuleType(name) for name in
                   ('cv2','scipy','scipy.spatial','skimage','skimage.draw','skimage.morphology','skimage.filters')}
        modules['scipy.spatial'].cKDTree = None
        modules['skimage.draw'].line = None
        modules['skimage.morphology'].skeletonize = None
        modules['skimage.filters'].frangi = None
        with patch.dict(sys.modules,modules):
            from src import consensus_fusion
            checks(consensus_fusion,False)
        print('PASS E08.1: syntax, fusion, invariants, controls and checkpoints with supplied components.')
    else:
        checks(consensus_fusion,True)
        print('PASS E08.1: syntax, fusion, invariants, controls and checkpoints with real components.')


if __name__ == '__main__':
    main()
