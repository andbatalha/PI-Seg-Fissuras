"""Synthetic checks; substitutes are explicit, never a validation of OpenCV."""
import ast
import csv
import importlib
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np


def erode(mask, kernel, **kwargs):
    padded = np.pad(mask, 1)
    return np.minimum.reduce([padded[y:y+mask.shape[0], x:x+mask.shape[1]]
                              for y in range(3) for x in range(3)])


def components(mask, connectivity=8):
    labels = np.zeros(mask.shape, int)
    count = 0
    for y, x in zip(*np.where(mask)):
        if labels[y, x]:
            continue
        count += 1
        pending = [(y, x)]
        labels[y, x] = count
        while pending:
            a, b = pending.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    i, j = a+dy, b+dx
                    if 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i, j] and not labels[i, j]:
                        labels[i, j] = count
                        pending.append((i, j))
    return count+1, labels


def main():
    root = Path(__file__).resolve().parents[2]
    for path in (root / 'src').glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    fake_cv = types.SimpleNamespace(erode=erode, BORDER_CONSTANT=0, connectedComponents=components)
    fake_filters = types.ModuleType('skimage.filters')
    fake_filters.frangi = lambda *args, **kwargs: None
    with patch.dict(sys.modules, {'cv2': fake_cv, 'skimage': types.ModuleType('skimage'), 'skimage.filters': fake_filters}):
        a = importlib.import_module('src.adaptive_refinement')
        sweep = importlib.import_module('src.parameter_sweep')
        evaluation = importlib.import_module('src.evaluation')
        catalog = importlib.import_module('src.experiment_catalog')
        configs = a.refinement_configurations()
        assert len(configs) == len({c['id'] for c in configs}) == 29
        assert len({json.dumps(c['parameters'], sort_keys=True) for c in configs}) == 29
        for run, ident, actual in [('E04.2', 'E04.2-A-05', a.BASE),
                                   ('E06.1', 'E06.1-B-09', a.AUXILIARIES['S05'][1]),
                                   ('E06.2', 'E06.2-B-06', a.AUXILIARIES['S06'][1]),
                                   ('E04.2', 'E04.2-C-02', a.AUXILIARIES['S07'][1])]:
            historical = json.loads((root / f'results/cracks4k/experiments/{run}/configuration.json').read_text())
            assert actual == historical['parameters'][ident]
        mask = np.ones((12, 12), bool)
        gray = np.full(mask.shape, 30.)
        gray[:, 6:] = 90
        assert a.select_seeds(mask, gray, 'S01').sum() == 144
        assert a.select_seeds(mask, gray, 'S02').sum() == 100
        assert a.select_seeds(mask, gray, 'S03').sum() == 72  # ties exceed 25%
        assert a.select_seeds(mask, gray, 'S04').sum() == 72
        for strategy in ('S05', 'S06', 'S07'):
            assert np.array_equal(a.select_seeds(mask, gray, strategy, gray == 30), gray == 30)
            assert not a.select_seeds(mask, gray, strategy, np.zeros_like(mask)).any()
        # Dark crack + connected brown stain; variable intensity; two colors;
        # isolated false detection; contaminated seeds. Features are explicit,
        # so these examples test rejection, not RGB-to-LAB conversion.
        scenes = [np.stack([gray, gray*0+4, gray*0+2], axis=2),
                  np.broadcast_to(np.arange(12)[None, :, None]*8., (12, 12, 1)).copy(),
                  np.stack([gray*0+30, gray, gray*0], axis=2),
                  gray[..., None].copy(), gray[..., None].copy()]
        saved = None
        for index, features in enumerate(scenes):
            initial = mask.copy()
            if index == 3:
                initial[:] = False
                initial[:8, :] = True
                initial[11, 11] = True
            seeds = initial & (gray == 30) if index != 4 else initial.copy()
            final, distance, compatible, info = a.refine(initial, seeds, features, 8)
            if not info['fallback']:
                expected = np.linalg.norm(features-np.median(features[seeds], axis=0), axis=2)
                np.testing.assert_allclose(distance, expected)
                assert np.array_equal(final != 0, initial & (expected <= 8))
            truth = gray == 30
            stages = {'initial_mask': initial, 'refinement_seeds': seeds,
                      'removed_mask': initial & (final == 0), 'diagnostic_values': info}
            values = a.refinement_metrics(stages, truth, final)
            before = evaluation.calculate_evaluation_counts(truth.astype('uint8'), initial.astype('uint8'))
            after = evaluation.calculate_evaluation_counts(truth.astype('uint8'), final)
            assert after['TP'] <= before['TP'] and after['FP'] <= before['FP']
            assert evaluation.calculate_metrics(after)['Recall'] <= evaluation.calculate_metrics(before)['Recall']
            assert values['removed_tp'] + values['removed_fp'] == values['removed_pixels']
            saved = {'id': 'synthetic', 'category': 'positive', 'counts': after,
                     'metrics': evaluation.calculate_metrics(after), **values}
        for initial, seeds, expected in [(mask, np.zeros_like(mask), 'insufficient_seeds'),
                                          (np.zeros_like(mask), np.zeros_like(mask), 'empty_initial')]:
            final, _, _, info = a.refine(initial, seeds, gray[..., None], 8)
            assert np.array_equal(final, initial) and info['fallback_reason'] == expected
        final, _, _, info = a.refine(mask, mask, gray[..., None], 8, control=True)
        assert np.array_equal(final, mask) and info['fallback_reason'] == 'control'
        segmentation = importlib.import_module('src.segmentation')
        rgb = np.repeat(gray[..., None], 3, axis=2).astype('uint8')
        converted = {'gray': gray, 'L*': gray, 'a*': gray*0+4, 'b*': gray*0+2}
        for config in configs:
            calls = []
            def synthetic_segment(image, method, params):
                assert image is rgb
                calls.append((method, params))
                return mask.astype('uint8')
            with patch.object(segmentation, 'segment', synthetic_segment), patch.object(a, 'channels', return_value=converted) as conversion:
                final, stages, used = a.segment_refinement(rgb, config['parameters'], True)
                assert used == config['parameters']
                assert calls[0] == ('E04.2', a.BASE)
                assert len(calls) == (2 if used['seed_strategy'] in a.AUXILIARIES else 1)
                assert conversion.call_count == 1
                assert np.array_equal(stages['removed_mask'], mask & (final == 0))
                if used['seed_strategy'] in a.AUXILIARIES:
                    assert calls[1] == a.AUXILIARIES[used['seed_strategy']]
        # Temporary directory only; no historical artifacts touched.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'E05.2-synthetic'
            folder.mkdir()
            config = configs[0]
            key = config['id']
            sweep._checkpoint(folder, [config], {key: [saved]}, {key: 'synthetic'}, 'train', 42, {}, {key: 0})
            entries = catalog.catalog(Path(tmp))
            assert len(entries) == 1 and entries[0]['family'] == 'E05' and entries[0]['complete']
            assert entries[0]['parameters'] == config['parameters']
            assert json.loads((folder/'metrics.json').read_text()) [key]['refinement']['initial_pixels'] == saved['initial_pixels']
            row = next(csv.DictReader((folder/'per_image.csv').open(encoding='utf-8')))
            assert json.loads(row['refinement_diagnostics']) == saved['refinement_diagnostics']
    print('PASS: syntax, 29 configurations, historical parameters, seven seed strategies, ties, distances, fallbacks, invariants, checkpoints and catalog (OpenCV substituted).')


if __name__ == '__main__':
    main()
