"""Training-only chromatic analysis, independent of segmentation decisions."""
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np

from .evaluation import false_component_map

CAP = 4096
HUE_MIN_S = 0.05
REFERENCES = ('E04.2-A-05', 'E04.2-A-07', 'E02.6-11', 'E06.4-B-06', 'E06.2-B-06')
SPACES = {'Grayscale': ('gray',), 'LAB L*': ('L*',), 'LAB a*,b*': ('a*', 'b*'),
          'LAB': ('L*', 'a*', 'b*'), 'HSV S,V': ('S', 'V'), 'RGB normalizado': ('r', 'g', 'b')}


def channels(rgb):
    unit = rgb.astype(np.float32) / 255
    total = unit.sum(axis=2)
    rgb_normal = np.divide(unit, total[..., None], out=np.zeros_like(unit), where=total[..., None] != 0)
    hsv = cv2.cvtColor(unit, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(unit, cv2.COLOR_RGB2Lab)
    hue = np.where(hsv[..., 1] >= HUE_MIN_S, hsv[..., 0] % 360, np.nan)
    hsi = np.divide(3 * unit.min(axis=2), total, out=np.ones_like(total), where=total != 0)
    return {'gray': cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
            **dict(zip('RGB', rgb.transpose(2, 0, 1))),
            **dict(zip('rgb', rgb_normal.transpose(2, 0, 1))),
            'H': hue, 'S': hsv[..., 1], 'V': hsv[..., 2], 'S_HSI': np.clip(1-hsi, 0, 1),
            'I_HSI': total * 85, **dict(zip(('L*', 'a*', 'b*'), lab.transpose(2, 0, 1))),
            'chroma': np.hypot(lab[..., 1], lab[..., 2])}


def describe(values, circular=False):
    values = values[np.isfinite(values)]
    if not values.size:
        return {'n': 0}
    if circular:
        resultant = np.exp(1j * np.deg2rad(values.astype(float))).mean()
        length = abs(resultant)
        return {'n': len(values), 'circular_mean': float(np.angle(resultant, deg=True) % 360) if length > 1e-12 else None,
                'resultant': float(length),
                'circular_std': float(np.rad2deg(np.sqrt(-2*np.log(min(1, length))))) if length > 1e-12 else None}
    p05, q1, median, q3, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    return {'n': len(values), 'mean': float(values.mean()), 'std': float(values.std()),
            **dict(zip(('p05', 'q1', 'median', 'q3', 'p95'), map(float, (p05, q1, median, q3, p95)))),
            'mad': float(np.median(np.abs(values-median)))}


def auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side='left')
    right = np.searchsorted(ordered, positive, side='right')
    return float((left + right).mean() / (2 * len(negative)))


def distance_to(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def error_regions(truth, prediction, gt_distance):
    tp = truth & prediction
    fp = ~truth & prediction
    fn = truth & ~prediction
    tn = ~truth & ~prediction
    labels, false = false_component_map(prediction, truth)
    isolated = false[labels]
    near = distance_to(prediction) <= 20
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, FP_isolated=fp & isolated,
                FP_connected=fp & ~isolated, FN_near=fn & near, FN_far=fn & ~near,
                TN_near=tn & (gt_distance <= 20), TN_far=tn & (gt_distance > 20))


def seed_masks(truth, prediction):
    eroded = cv2.erode(prediction.astype(np.uint8), np.ones((3, 3), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    fallback = bool(prediction.any() and not eroded.any())
    return {'ORACLE': truth & prediction, 'REAL': prediction,
            'REAL_eroded': prediction if fallback else eroded}, fallback


def signature_maps(color, seeds, space):
    names = SPACES[space]
    if not seeds.any():
        return None, None, None
    center = [float(np.median(color[name][seeds])) for name in names]
    mad = [float(np.median(np.abs(color[name][seeds].astype(float)-value)))
           for name, value in zip(names, center)]
    distances = np.sqrt(sum((color[name].astype(np.float32)-value)**2
                            for name, value in zip(names, center)))
    return center, mad, distances


def sample_indices(mask, rng, cap=CAP):
    indices = np.flatnonzero(mask)
    return rng.choice(indices, cap, replace=False) if len(indices) > cap else indices


def analyze(task):
    record, root, refs, seed = task
    if record['new_partition'] != 'train':
        raise ValueError('E05.1 é exclusivo da partição de treinamento')
    from .dataset.loader import load_sample
    from .segmentation import segment
    image, label = load_sample(root/record['image_path'], root/record['mask_path'] if record['mask_path'] else None,
                               record['category'])
    truth = label != 0
    color = channels(image)
    gt_distance = distance_to(truth)
    base = dict(image=record['id'], category=record['category'])
    entropy = int.from_bytes(hashlib.sha256(record['id'].encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed % 2**64, entropy]))
    tables = {key: [] for key in ('channel_statistics', 'separability', 'signature_statistics', 'image_diagnostics')}

    def compare(ref, name, variant, pair, left, right, *, distance=False, overlap=False):
        score = auc(-left if distance else left, -right if distance else right)
        difference = standardized = None
        if score is not None:
            difference = float(np.median(left) - np.median(right))
            spread = float(np.sqrt((left.var() + right.var()) / 2))
            standardized = difference / spread if spread else None
        tables['separability'].append(dict(**base, reference=ref, feature=name, variant=variant,
            comparison=pair, left_n=len(left), right_n=len(right), auc=score,
            auc_separability=max(score, 1-score) if score is not None else None,
            median_difference=difference, standardized_difference=standardized, seed_overlap=overlap))

    def channel_stats(ref, regions):
        for name, mask in regions.items():
            for feature, values in color.items():
                tables['channel_statistics'].append(dict(**base, reference=ref, region=name,
                    feature=feature, **describe(values[mask], feature == 'H')))

    background = {'background': ~truth, 'background_0_5': ~truth & (gt_distance <= 5),
                  'background_5_20': ~truth & (gt_distance > 5) & (gt_distance <= 20),
                  'background_near': ~truth & (gt_distance <= 20),
                  'background_far': ~truth & (gt_distance > 20)}
    channel_stats('GT', {'crack': truth, **background})
    crack = sample_indices(truth, rng)
    for region, mask in background.items():
        other = sample_indices(mask, rng)
        for name, array in color.items():
            if name != 'H':
                compare('GT', name, 'channel', 'crack/' + region, array.ravel()[crack].astype(float),
                        array.ravel()[other].astype(float))
    predictions = {}
    for ref in refs:
        name, method, params = ref
        key = method, json.dumps(params, sort_keys=True)
        if key not in predictions:
            predictions[key] = segment(image, method, params) != 0
        prediction = predictions[key]
        regions = error_regions(truth, prediction, gt_distance)
        channel_stats(name, regions)
        sampled = {region: sample_indices(mask, rng) for region, mask in regions.items()}
        seeds, fallback = seed_masks(truth, prediction)
        tables['image_diagnostics'].append(dict(**base, reference=name, erosion_fallback=fallback,
            **{region: int(mask.sum()) for region, mask in regions.items()},
            **{variant+'_seeds': int(mask.sum()) for variant, mask in seeds.items()}))
        for variant, seed_mask in seeds.items():
            for space in SPACES:
                center, mad, distances = signature_maps(color, seed_mask, space)
                values = {region: distances.ravel()[sampled[region]] if distances is not None else np.array([])
                          for region in ('TP', 'FP', 'FN', 'TN_near', 'TN_far')}
                for region, data in values.items():
                    overlap = bool(seed_mask.ravel()[sampled[region]].any())
                    tables['signature_statistics'].append(dict(**base, reference=name, variant=variant,
                        feature=space, region=region, seed_n=int(seed_mask.sum()), center=center, seed_mad=mad,
                        seed_overlap=overlap, **describe(data)))
                for left, right in (('TP', 'FP'), ('FN', 'TN_near'), ('TP', 'FN')):
                    overlap = bool(seed_mask.ravel()[sampled[left]].any() or seed_mask.ravel()[sampled[right]].any())
                    compare(name, space, variant, left+'/'+right, values[left], values[right],
                            distance=True, overlap=overlap)
    return tables


TABLE_FIELDS = {
    'channel_statistics': ('reference', 'region', 'feature', 'n', 'mean', 'std', 'p05', 'q1', 'median',
                           'q3', 'p95', 'mad', 'circular_mean', 'resultant', 'circular_std'),
    'separability': ('reference', 'feature', 'variant', 'comparison', 'left_n', 'right_n', 'auc',
                     'auc_separability', 'median_difference', 'standardized_difference', 'seed_overlap'),
    'signature_statistics': ('reference', 'variant', 'feature', 'region', 'seed_n', 'center', 'seed_mad',
                             'seed_overlap', 'n', 'mean', 'std', 'p05', 'q1', 'median', 'q3', 'p95', 'mad'),
    'image_diagnostics': ('reference', 'erosion_fallback', 'TP', 'FP', 'FN', 'TN', 'FP_isolated',
                          'FP_connected', 'FN_near', 'FN_far', 'TN_near', 'TN_far',
                          'ORACLE_seeds', 'REAL_seeds', 'REAL_eroded_seeds'),
}


def persist(folder, configuration, results):
    from array import array
    from contextlib import ExitStack

    configuration_file = folder / 'configuration.json'
    configuration_file.write_text(json.dumps({**configuration, 'status': 'running'}, indent=2), encoding='utf-8')
    groups = {}
    processed = 0
    with ExitStack() as stack:
        writers = {}
        for table, fields in TABLE_FIELDS.items():
            stream = stack.enter_context((folder / (table+'.csv')).open('w', newline='', encoding='utf-8'))
            writers[table] = csv.DictWriter(stream, fieldnames=('image', 'category', *fields))
            writers[table].writeheader()
        for result in results:
            for table, rows in result.items():
                for row in rows:
                    writers[table].writerow(row)
                    dimensions = {key: row[key] for key in ('reference', 'feature', 'region', 'variant',
                                                           'comparison', 'seed_overlap') if key in row}
                    for category in ('all', row['category']):
                        key = table, category, tuple(dimensions.items())
                        count, metrics = groups.setdefault(key, [0, defaultdict(lambda: array('d'))])
                        groups[key][0] = count + 1
                        for metric, value in row.items():
                            if metric not in dimensions and isinstance(value, (int, float)) and (
                                    row.get('n', 1) or metric in ('n', 'seed_n')):
                                metrics[metric].append(value)
            processed += 1
            print(f'\rImagens analisadas: {processed}/{len(configuration["image_ids"])}', end='', flush=True)
    summary = []
    for (table, category, dimensions), (count, metrics) in groups.items():
        valid_metric = {'separability': 'auc', 'channel_statistics': 'mean',
                        'signature_statistics': 'median'}.get(table)
        if table == 'channel_statistics' and dict(dimensions).get('feature') == 'H':
            valid_metric = 'circular_mean'
        summary.append(dict(table=table, category=category, **dict(dimensions), images=count,
            valid_images=len(metrics.get(valid_metric, ())) if valid_metric else count,
            metrics={metric: describe(np.asarray(values), metric == 'circular_mean')
                     for metric, values in metrics.items()}))
    (folder/'summary.json').write_text(json.dumps(dict(images=processed, groups=summary), indent=2, allow_nan=False),
                                      encoding='utf-8')
    configuration_file.write_text(json.dumps({**configuration, 'status': 'complete'}, indent=2), encoding='utf-8')
    print()


def run_menu(runner):
    from .experiment_catalog import catalog
    from .segmentation import DEFAULTS

    entries = [entry for entry in catalog(runner.RESULTS)
               if entry['partition'] == 'train' and entry['complete']
               and entry['method'] in DEFAULTS and isinstance(entry['parameters'], dict)
               and DEFAULTS[entry['method']].keys() <= entry['parameters'].keys()]
    entries.sort(key=lambda e: (e['config_id'] not in REFERENCES,
                               REFERENCES.index(e['config_id']) if e['config_id'] in REFERENCES else 0,
                               e['run_id'], e['config_id']))
    for i, entry in enumerate(entries, 1):
        print(f'{i}. {entry["run_id"]}/{entry["config_id"]}')
    default = [str(i) for i, entry in enumerate(entries, 1) if entry['config_id'] == REFERENCES[0]]
    while True:
        raw = input('Referências separadas por vírgula (0 volta, G apenas GT'
                    + (f', Enter = {default[0]}' if default else '') + '): ').strip()
        if raw == '0':
            return
        if raw.lower() == 'g':
            selected = []
            break
        try:
            numbers = list(dict.fromkeys(map(int, (raw or (default or [''])[0]).split(','))))
            if not all(1 <= i <= len(entries) for i in numbers):
                raise ValueError
            selected = [entries[i-1] for i in numbers]
            break
        except ValueError:
            print('Selecione referências válidas.')
    print('Partição: Treinamento (divisão agrupada)')
    category = runner._select_category()
    if category is None:
        return
    rows = runner._rows_for(runner.load_split(), 'train', category)
    scope = runner._choose('Escopo:', [('1', 'Partição completa', 'all'), ('2', 'Amostra', 'sample')])
    if scope is None:
        return
    limit = None
    if scope == 'sample':
        limit = int(input(f'Quantidade [1–{len(rows)}]: '))
        if not 1 <= limit <= len(rows):
            raise ValueError('Quantidade de imagens fora do intervalo')
    seed = int(input('Seed [42]: ').strip() or '42')
    rows = runner._sample(rows, limit, seed)
    if not rows:
        raise ValueError('Nenhuma imagem atende à seleção')
    processing = runner._select_processing()
    if processing is None:
        return
    mode, workers, _ = processing
    name = input('Nome da execução (0 volta): ').strip()
    if name == '0':
        return
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Nome de execução inválido')
    folder = runner.RESULTS.parent / 'diagnostics' / 'E05.1' / name
    refs = [(e['run_id']+'/'+e['config_id'], e['method'], e['parameters']) for e in selected]
    configuration = dict(partition='train', category=category, seed=seed, scope=scope, mode=mode,
                         workers=workers, references=refs, sample_cap=CAP, hue_min_s=HUE_MIN_S,
                         image_ids=[row['id'] for row in rows], sampling='uniform without replacement per image/category')
    if not runner._confirm(f'Analisar {len(rows)} imagens e salvar em {folder}?'):
        return
    folder.mkdir(parents=True, exist_ok=False)
    tasks = zip(rows, repeat(runner.DATASET), repeat(refs), repeat(seed))
    if mode != 'parallel':
        persist(folder, configuration, map(analyze, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=runner._worker_init) as pool:
            from itertools import islice

            def batches():
                while batch := list(islice(tasks, workers*2)):
                    yield from pool.map(analyze, batch)

            persist(folder, configuration, batches())
    print('Diagnóstico salvo em', folder)
