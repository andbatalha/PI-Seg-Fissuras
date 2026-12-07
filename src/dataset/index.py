from pathlib import Path
import csv


REQUIRED_COLUMNS = {'id', 'image_path', 'mask_path', 'partition', 'category',
                    'possible_group', 'integrity'}


def build_dataset_index(inventory_path):
    """Read the diagnostic inventory into records keyed by unique image ID."""
    inventory_path = Path(inventory_path)
    with inventory_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Colunas ausentes no inventário: {sorted(missing)}')
        records = {}
        for row in reader:
            image_id = row['id']
            if image_id in records:
                raise ValueError(f'ID duplicado no inventário: {image_id}')
            if row['category'] not in {'positive', 'negative'}:
                raise ValueError(f"Categoria inválida para {image_id}: {row['category']}")
            if not row['possible_group']:
                raise ValueError(f'Grupo ausente para {image_id}')
            records[image_id] = row
    if not records:
        raise ValueError(f'Inventário vazio: {inventory_path}')
    return records


def select_images(dataset_index, partition=None, category=None):
    return [record for record in dataset_index.values()
            if (partition is None or record.get('new_partition', record['partition']) == partition)
            and (category is None or record['category'] == category)]
