"""Create and optionally persist the grouped Cracks-4K experiment split.

Run manually from the repository root: python -m src.dataset.split
"""
import csv
import json
from pathlib import Path
import random
import time

import numpy as np

from .index import build_dataset_index
from .loader import load_sample

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / 'results/cracks4k/dataset_analysis/inventory.csv'
DATASET = ROOT / 'data/Cracks-4K'
SPLIT_CSV = ROOT / 'data/splits/cracks4k_split.csv'
STATS_JSON = ROOT / 'results/cracks4k/dataset_analysis/split_statistics.json'
PROPORTIONS = {'train': 0.64, 'val': 0.16, 'test': 0.20}
SEED = 42
PROTECTED_GROUPS = {
    '2017_01_25_16_05_32', '2017_01_25_16_06_11', '2017_01_25_16_06_19',
    '2017_01_25_16_06_28', '2017_01_25_16_06_37', '2017_01_25_16_06_44',
    '2015_12_06_09_19_55', '2015_12_06_09_20_49', '2015_12_06_09_23_25',
    '2015_12_06_09_25_48', '2015_12_06_09_33_26',
}
OUTPUT_COLUMNS = ('id', 'image_path', 'mask_path', 'category', 'group',
                  'original_partition', 'new_partition')


def _assign_groups(records):
    """Greedily minimize joint positive/negative deficits across all partitions."""
    groups = {}
    for record in records.values():
        groups.setdefault(record['possible_group'], []).append(record)
    absent = PROTECTED_GROUPS - groups.keys()
    if absent:
        raise ValueError(f'Grupos exploratórios ausentes do inventário: {sorted(absent)}')

    items = []
    for group, members in groups.items():
        counts = np.array([sum(r['category'] == category for r in members)
                           for category in ('positive', 'negative')], dtype=float)
        items.append((group, members, counts))
    rng = random.Random(SEED)
    rng.shuffle(items)
    items.sort(key=lambda item: -len(item[1]))

    total = sum((item[2] for item in items), np.zeros(2))
    targets = np.array([total * PROPORTIONS[part] for part in PROPORTIONS])
    current = np.zeros_like(targets)
    assignments = {}
    remaining = []
    for group, members, counts in items:
        if group in PROTECTED_GROUPS:
            assignments[group] = 'train'
            current[0] += counts
        else:
            remaining.append((group, members, counts))

    scale = np.maximum(targets, 1.0)
    for group, members, counts in remaining:
        best_part, best_score = None, None
        for part_index, part in enumerate(PROPORTIONS):
            trial = current.copy()
            trial[part_index] += counts
            # Compare deficits for both categories across all partitions jointly.
            score = float(np.square((targets - trial) / scale).sum())
            if best_score is None or score < best_score:
                best_part, best_score = part, score
        assignments[group] = best_part
        current[list(PROPORTIONS).index(best_part)] += counts
    return groups, assignments

def _check_sample(records, root):
    positives = sorted((r for r in records.values() if r['category'] == 'positive'), key=lambda r: r['id'])
    negatives = sorted((r for r in records.values() if r['category'] == 'negative'), key=lambda r: r['id'])
    for record in (positives[0], positives[len(positives)//2], positives[-1],
                   negatives[0], negatives[len(negatives)//2], negatives[-1]):
        image_path = root / record['image_path']
        mask_path = root / record['mask_path'] if record['mask_path'] else None
        image, mask = load_sample(image_path, mask_path, record['category'])
        if image.dtype != np.uint8 or mask.dtype != np.uint8:
            raise ValueError(f'Dtype incompatível: {record["id"]}')


def _validate(records, groups, assignments):
    checks = []
    checks.append(('Todas as fotografias distribuídas uma vez',
                   len(records) == 8446 and len({r['id'] for m in groups.values() for r in m}) == len(records)
                   and {r['id'] for m in groups.values() for r in m} == set(records)))
    checks.append(('Atribuição de grupos completa', set(assignments) == set(groups)))
    checks.append(('Grupos exploratórios no treinamento', PROTECTED_GROUPS <= groups.keys()
                   and all(assignments.get(g) == 'train' for g in PROTECTED_GROUPS)))
    intact = all(len({assignments.get(g) for _ in members}) == 1 and assignments.get(g) in PROPORTIONS
                 for g, members in groups.items())
    checks.append(('Nenhum grupo compartilhado entre partições', intact))

    counts = {part: {'positive': 0, 'negative': 0} for part in PROPORTIONS}
    for group, members in groups.items():
        part = assignments.get(group)
        if part in counts:
            for record in members:
                counts[part][record['category']] += 1
    total = sum(sum(values.values()) for values in counts.values())
    nonempty = total > 0 and all(sum(v.values()) > 0 for v in counts.values())
    checks.append(('Nenhuma partição vazia', nonempty))
    both = all(v['positive'] > 0 and v['negative'] > 0 for v in counts.values())
    checks.append(('Positivas e negativas em cada partição', both))
    split_proportions_ok = total > 0 and all(
        abs(sum(counts[p].values()) / total - PROPORTIONS[p]) <= 0.02 for p in PROPORTIONS)
    checks.append(('Proporções 64/16/20 dentro de ±2 p.p.', split_proportions_ok))
    balance_ok = all(sum(v.values()) > 0 and abs(v['positive']/sum(v.values()) - 0.5) <= 0.02
                     for v in counts.values())
    checks.append(('Equilíbrio 50/50 por partição dentro de ±2 p.p.', balance_ok))
    if len(records) != 8446:
        checks.append((f'Quantidade esperada de fotografias (8446; obtidas {len(records)})', False))
    return checks

def _make_rows(records, assignments):
    return [{
        'id': r['id'], 'image_path': r['image_path'], 'mask_path': r['mask_path'],
        'category': r['category'], 'group': r['possible_group'],
        'original_partition': r['partition'], 'new_partition': assignments[r['possible_group']],
    } for r in records.values()]


def _statistics(rows, groups, assignments, inventory_stats):
    totals = {'train': {'positive': 0, 'negative': 0, 'crack_pixels': 0, 'pixels': 0, 'groups': set()},
              'val': {'positive': 0, 'negative': 0, 'crack_pixels': 0, 'pixels': 0, 'groups': set()},
              'test': {'positive': 0, 'negative': 0, 'crack_pixels': 0, 'pixels': 0, 'groups': set()}}
    lookup = {r['id']: r for r in inventory_stats['records']}
    for row in rows:
        bucket = totals[row['new_partition']]
        bucket[row['category']] += 1
        bucket['groups'].add(row['group'])
        source = lookup[row['id']]
        pixels = int(source['width']) * int(source['height'])
        bucket['pixels'] += pixels
        if source['positive_pixels']:
            bucket['crack_pixels'] += int(source['positive_pixels'])
    total_images = len(rows)
    result = {}
    for part, bucket in totals.items():
        count = bucket['positive'] + bucket['negative']
        result[part] = {'positive_images': bucket['positive'], 'negative_images': bucket['negative'],
                        'total_images': count, 'dataset_fraction': count/total_images if total_images else None,
                        'groups': len(bucket['groups']), 'crack_pixels': bucket['crack_pixels'],
                        'positive_pixel_fraction': bucket['crack_pixels']/bucket['pixels'] if bucket['pixels'] else None,
                        'desired_fraction': PROPORTIONS[part],
                        'deviation_fraction': count/total_images-PROPORTIONS[part] if total_images else None}
    return result


def main():
    started = time.perf_counter()
    print('Cracks-4K | preparação da divisão experimental')
    print(f'Inventário: {INVENTORY.relative_to(ROOT)}')
    records = build_dataset_index(INVENTORY)
    print(f'Fotografias: {len(records)} | positivas: {sum(r["category"]=="positive" for r in records.values())} '
          f'| negativas: {sum(r["category"]=="negative" for r in records.values())}')
    groups, assignments = _assign_groups(records)
    found = len(PROTECTED_GROUPS & groups.keys())
    print(f'Grupos: {len(groups)} | exploratórios reservados no treino: {found}/{len(PROTECTED_GROUPS)}')
    print(f'Seed: {SEED} | proporções: {PROPORTIONS} | agrupamento pelo prefixo até segundos')
    print('Alocando grupos inteiros com equilíbrio aproximado por categoria...')
    checks = _validate(records, groups, assignments)
    paths_ok = True
    for record in records.values():
        image = DATASET / record['image_path']
        mask = DATASET / record['mask_path'] if record['mask_path'] else None
        if not image.is_file() or (record['category'] == 'positive' and (mask is None or not mask.is_file())):
            paths_ok = False
            print(f'[ERRO] Caminho ausente para {record["id"]}')
    checks.append(('Caminhos válidos', paths_ok))
    try:
        _check_sample(records, DATASET)
        checks.append(('Dimensões e ground truth binário; negativos vazios (amostra)', True))
    except Exception as exc:
        checks.append((f'Carregador em amostra: {exc}', False))

    for label, passed in checks:
        print(f'[{"OK" if passed else "ERRO"}] {label}')
    valid = all(passed for _, passed in checks)
    with INVENTORY.open(encoding='utf-8-sig', newline='') as stream:
        inventory_rows = list(csv.DictReader(stream))
    summary = _statistics(_make_rows(records, assignments), groups, assignments,
                          {'records': inventory_rows})
    print('\\nPartição | Positivas | Negativas | Total | Dataset | Grupos | Pixels fissura | Desvio')
    for part, values in summary.items():
        pos_total = values['positive_images'] + values['negative_images']
        positive_share = values['positive_images']/pos_total if pos_total else None
        fraction, crack_fraction, deviation = (values['dataset_fraction'],
                                                values['positive_pixel_fraction'],
                                                values['deviation_fraction'])
        total_text = f'{values["total_images"]:4} | {fraction:7.2%}' if fraction is not None else 'vazia | indefinido'
        balance_text = f'{positive_share:.2%}' if positive_share is not None else 'indefinido'
        crack_text = f'{crack_fraction:.4%}' if crack_fraction is not None else 'indefinido'
        deviation_text = f'{deviation:+.2%}' if deviation is not None else 'indefinido'
        print(f'{part:8} | {values["positive_images"]:9} | {values["negative_images"]:9} | '
              f'{total_text} | {values["groups"]:6} | {crack_text:>13} | {deviation_text}')
        print(f'         | equilíbrio positivo: {balance_text}')
    if not valid:
        raise SystemExit('Distribuição inválida; corrigir antes de persistir.')
    print('[OK] Distribuição válida; confirmação necessária antes de salvar.')
    print(f'Processamento: {time.perf_counter()-started:.2f}s')
    print(f'CSV: {SPLIT_CSV.relative_to(ROOT)}')
    print(f'Resumo: {STATS_JSON.relative_to(ROOT)}')
    if SPLIT_CSV.exists() or STATS_JSON.exists():
        answer = input('Já existe divisão persistida. Confirmar sobrescrita? [S/N]: ').strip().lower()
        if answer not in {'s', 'sim'}:
            print('Cancelado; nenhum artefato foi salvo.')
            return
    answer = input('Deseja salvar esta divisão experimental? [S/N]: ').strip().lower()
    if answer not in {'s', 'sim'}:
        print('Cancelado; nenhum artefato foi salvo.')
        return
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_CSV.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(_make_rows(records, assignments))
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps({'seed': SEED, 'proportions': PROPORTIONS,
                                     'partitions': summary}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Divisão salva: {SPLIT_CSV}')
    print(f'Resumo salvo: {STATS_JSON}')


if __name__ == '__main__':
    main()
