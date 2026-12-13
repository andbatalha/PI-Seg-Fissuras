"""Small synthetic regression checks; run as python -B -m src.tests.check_structural_filter."""
import ast
import csv
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np


def masks():
    result = {}
    m = np.zeros((160, 160), bool); m[30, 10:150] = True
    result['horizontal'] = m
    result['diagonal'] = np.eye(160, dtype=bool)
    m = np.zeros((160, 160), bool)
    x = np.arange(10, 150); y = (40+20*np.sin(x/20)).astype(int); m[y, x] = True
    # Join adjacent sampled locations to ensure an 8-connected curve.
    for i in range(len(x)-1):
        m[min(y[i], y[i+1]):max(y[i], y[i+1])+1, x[i]] = True
    result['curve'] = m
    result['branched'] = result['horizontal'] | result['diagonal']
    yy, xx = np.indices((160, 160))
    result['circle'] = (xx-80)**2+(yy-80)**2 <= 20**2
    m = np.zeros((160, 160), bool); m[20:100, 20:100] = True
    result['large_area'] = m
    m = result['horizontal'].copy(); m[100, 10:150] = True; m[140, 5:15] = True
    result['disconnected_and_small'] = m
    result['empty'] = np.zeros((160, 160), bool)
    return result


def main():
    root = Path(__file__).resolve().parents[2]
    for path in (root/'src').glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    real = all(importlib.util.find_spec(name) is not None for name in ('cv2', 'skimage'))
    if real:
        from src import structural_filter as f
        run_checks(f, root, True)
    else:
        # Supplied skeletons only test downstream accounting/routing; not Zhang.
        from .check_adaptive_refinement import components
        def stats(mask, connectivity=8):
            count, labels = components(mask, connectivity)
            values = np.zeros((count, 5), np.int32)
            values[:, 4] = np.bincount(labels.ravel(), minlength=count)
            return count, labels, values, np.zeros((count, 2))
        cv = types.SimpleNamespace(connectedComponents=components, connectedComponentsWithStats=stats, CC_STAT_AREA=4)
        morphology = types.ModuleType('skimage.morphology')
        def supplied_skeleton(mask, method):
            assert method == 'zhang' and mask.dtype == bool
            return mask.copy()
        morphology.skeletonize = supplied_skeleton
        filters = types.ModuleType('skimage.filters'); filters.frangi = None
        with patch.dict(sys.modules, {'cv2': cv, 'skimage': types.ModuleType('skimage'),
                                     'skimage.morphology': morphology, 'skimage.filters': filters}):
            f = importlib.import_module('src.structural_filter')
            run_checks(f, root, False)
    print('PASS: syntax, ten configurations, accounting, monotonicity, whole components, group B, empty masks, checkpoints/catalog.')
    print('Real OpenCV/Zhang synthetic checks: ' + ('PASS' if real else 'NOT RUN; substitutes do not validate real skeletonization or preprocessing.'))


def run_checks(f, root, real):
    configs = f.structural_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 10
    assert [len(f.structural_configurations(g)) for g in ('A', 'B', 'CTRL')] == [3, 3, 4]
    baseline_config = json.loads((root/'results/cracks4k/experiments/E02.6/configuration.json').read_text())
    assert f.BASELINE == baseline_config['parameters']['E02.6-11']
    historical = json.loads((root/'results/cracks4k/experiments/E04.2/configuration.json').read_text())
    assert f.HYSTERESIS == historical['parameters']['E04.2-A-05']
    from src import evaluation, segmentation, parameter_sweep, experiment_catalog
    # Control routing: use the same historical component filter and reconstruction.
    from src import preprocessing
    control_raw = np.zeros((100, 100), np.uint8)
    control_raw[0:70, 0:70] = 1
    control_raw[80, 0:40] = 1
    control_rgb = np.repeat(control_raw[..., None], 3, axis=2)
    def area_filter(mask, min_area, connectivity=8):
        n, lab, stats, _ = f.cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
        keep = stats[:, f.cv2.CC_STAT_AREA] >= min_area; keep[0] = False
        return keep[lab].astype('uint8'), None
    actual_filter = preprocessing.filter_components if real else area_filter
    baseline = actual_filter(control_raw, 4096, connectivity=8)[0]
    historical_calls = []
    def historical_source(image, method, params, diagnostics=False):
        historical_calls.append((method, params))
        if method == 'E04.2':
            assert params == f.HYSTERESIS
            return control_raw.copy()
        assert method == 'B00.10' and params == f.BASELINE
        return baseline, {'pre_postprocessing_mask': control_raw,
            'grayscale': control_raw, 'preprocessed': control_raw}, params
    with patch.object(segmentation, 'segment', historical_source), patch.object(preprocessing, 'filter_components', actual_filter):
        for c in f.structural_configurations('CTRL'):
            result, stages, _ = f.segment_structural(control_rgb, c['parameters'], True)
            expected = (control_raw if c['parameters']['control_method'] == 'E04.2' else
                        actual_filter(control_raw, c['parameters']['control_parameters']['min_area'], connectivity=8)[0])
            assert np.array_equal(result, expected)
    assert historical_calls[-1] == ('E04.2', f.HYSTERESIS)
    saved = None
    for name, raw in masks().items():
        count, original, stats, _ = f.cv2.connectedComponentsWithStats(raw.astype('uint8'), connectivity=8)
        preliminary = stats[:, f.cv2.CC_STAT_AREA] >= 32; preliminary[0] = False
        candidate = preliminary[original]
        if name == 'disconnected_and_small':
            assert not candidate[140, 5:15].any()
        labels, skeleton, areas, lengths = f.prepare_components(candidate)
        assert np.array_equal(np.bincount(labels[skeleton], minlength=len(areas)), lengths)
        base_lut = areas >= 4096; base_lut[0] = False
        baseline = base_lut[labels]
        truth = raw.copy(); truth[:, 80:] = False
        for strategy in ('A', 'B'):
            previous = candidate
            for threshold in (64, 128, 256):
                final, accepted, structural, area = f.select_components(labels, areas, lengths, strategy, threshold)
                assert not np.any(final & ~candidate)
                assert np.array_equal(final != 0, accepted[labels])
                assert accepted.sum() <= len(areas)-1
                assert not np.any((final != 0) & ~previous)
                previous = final != 0
                if strategy == 'B':
                    assert not np.any(baseline & (final == 0))
                before = evaluation.calculate_evaluation_counts(truth.astype('uint8'), baseline.astype('uint8'))
                after = evaluation.calculate_evaluation_counts(truth.astype('uint8'), final)
                if strategy == 'B':
                    assert after['TP'] >= before['TP'] and after['FP'] >= before['FP']
                    r0 = evaluation.calculate_metrics(before)['Recall']; r1 = evaluation.calculate_metrics(after)['Recall']
                    assert r0 is None or r1 >= r0
                if not raw.any(): assert not final.any()
        # Pipeline routing and all diagnostics, with exact candidate supplied as
        # the historical pre-area result. Real filtering is exercised if available.
        rgb = np.repeat((raw*50).astype('uint8')[..., None], 3, axis=2)
        def source(image, method, params, diagnostics=False):
            assert method == 'B00.10' and params == f.BASELINE
            return baseline.astype('uint8'), {'pre_postprocessing_mask': raw.astype('uint8'),
                'grayscale': rgb[..., 0], 'preprocessed': rgb[..., 0]}, params
        config = f.structural_configurations('B')[0]
        with patch.object(segmentation, 'segment', source):
            pred, stages, used = f.segment_structural(rgb, config['parameters'], True)
        values = f.structural_metrics(stages, truth, pred)
        assert values['removed_pixels'] == 0
        assert values['added_pixels'] == int(((pred != 0) & ~baseline).sum())
        assert values['added_tp']+values['added_fp'] == values['added_pixels']
        assert values['accepted_area']+values['rejected_area'] == int(candidate.sum())
        rows = f.component_rows(stages, truth)
        assert sum(row['TP']+row['FP'] for row in rows) == int(candidate.sum())
        counts = evaluation.calculate_evaluation_counts(truth.astype('uint8'), pred)
        saved = {'id': 'synthetic', 'category': 'positive', 'counts': counts,
                 'metrics': evaluation.calculate_metrics(counts), **values}
        if real and name == 'horizontal':
            assert lengths.sum() == 140
        if real and name == 'diagonal':
            assert lengths.sum() == 160
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E07.1-synthetic'; folder.mkdir()
        key = config['id']
        parameter_sweep._checkpoint(folder, configs, {key: [saved]}, {key:'synthetic'}, 'train', 42, {}, {key: 0})
        entry = experiment_catalog.catalog(Path(tmp))[0]
        assert entry['family'] == 'E07' and entry['complete']
        assert entry['parameters'] == config['parameters']
        metrics = json.loads((folder/'metrics.json').read_text())[key]['structural']
        assert metrics['skeleton_pixels'] == saved['skeleton_pixels']
        with (folder/'per_image.csv').open() as stream:
            row = next(csv.DictReader(stream)); assert int(row['skeleton_pixels']) == saved['skeleton_pixels']


if __name__ == '__main__':
    main()
