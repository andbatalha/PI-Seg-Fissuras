"""Leitura da divisão congelada do Cracks-4K."""
import csv
from pathlib import Path

from .loader import load_sample

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data' / 'Cracks-4K'
SPLIT = ROOT / 'data' / 'splits' / 'cracks4k_split.csv'
PARTITIONS = {'train':'Treinamento', 'val':'Validação', 'test':'Teste'}
SEED = 42


def rows_for(partition):
    if partition not in PARTITIONS:
        raise ValueError('Selecione treinamento, validação ou teste.')
    with SPLIT.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['new_partition'] == partition]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError(f'Partição vazia ou com IDs duplicados: {partition}')
    return sorted(rows,key=lambda row:row['id'])


def read_sample(row, root=DATASET):
    mask = root / row['mask_path'] if row['mask_path'] else None
    return load_sample(root / row['image_path'], mask, row['category'])
