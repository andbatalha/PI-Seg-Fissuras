"""Read-only Cracks-4K diagnosis: python src/inspect_dataset.py."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw, ExifTags

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / 'data/Cracks-4K'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
PARTITIONS = ('train', 'val', 'test')
PATTERN = re.compile(r'^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})_(\d+)$')


def find_images(root):
    """Legacy extension-based search, now with deterministic ordering."""
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_image(path):
    """Verify container and fully decode one image at a time."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            array = np.array(image)
            details = dict(width=image.width, height=image.height, mode=image.mode,
                           format=image.format, dtype=str(array.dtype))
            metadata = {'exif': {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in image.getexif().items()},
                        'info': {str(k): (f'<{len(v)} bytes>' if isinstance(v, bytes) else str(v))
                                 for k, v in image.info.items()}}
        return array, details, metadata, [str(w.message) for w in caught]


def distribution(rows):
    positives = [r for r in rows if r['category'] == 'positive']
    measured = [r for r in rows if r['positive_pixels'] is not None]
    measured_positive = [r for r in positives if r['positive_pixels'] is not None]
    total = sum(r['width'] * r['height'] for r in measured)
    crack = sum(r['positive_pixels'] for r in measured)
    positive_area = sum(r['width'] * r['height'] for r in measured_positive)
    return dict(photographs=len(rows), positive_images=len(positives), negative_images=len(rows)-len(positives),
                positive_image_fraction=len(positives)/len(rows) if rows else None,
                negative_image_fraction=1-len(positives)/len(rows) if rows else None,
                images_with_pixel_counts=len(measured), total_pixels=total,
                background_pixels=total-crack, crack_pixels=crack,
                positive_pixel_fraction=crack/total if total else None,
                positive_pixel_fraction_in_positive_images=(sum(r['positive_pixels'] for r in measured_positive)
                                                           /positive_area if positive_area else None))


def make_panel(rows, root, output, positive):
    candidates = sorted((r for r in rows if r['partition'] == 'train' and r['integrity'] == 'ok'
                         and r['category'] == ('positive' if positive else 'negative')),
                        key=lambda r: r['image_path'])
    selected = random.Random(42).sample(candidates, min(12, len(candidates)))
    cell_width = 720 if positive else 360
    canvas = Image.new('RGB', (3*cell_width, 4*400), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(selected):
        x, y = (i % 3)*cell_width, (i//3)*400
        draw.text((x+8, y+5), Path(row['image_path']).stem, fill='black')
        paths = [row['image_path']] + ([row['mask_path']] if positive else [])
        for j, path in enumerate(paths):
            with Image.open(root/path) as image:
                thumb = image.convert('RGB')
                thumb.thumbnail((352, 352), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x+j*360+(360-thumb.width)//2, y+30+(352-thumb.height)//2))
            draw.text((x+j*360+8, y+382), 'Mask (raw)' if j else 'RGB', fill='black')
    canvas.save(output, quality=95, subsampling=0)
    return [r['id'] for r in selected]


def diagnose(root, output):
    started = time.perf_counter()
    root, output = root.resolve(), output.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output == root or root in output.parents:
        raise ValueError('Output must be outside the dataset')
    for folder in ('Cracks', 'Noncracks', 'Pixel Labels'):
        for part in PARTITIONS:
            if not (root/folder/part).is_dir():
                raise ValueError(f'Missing directory: {folder}/{part}')
    files = sorted(p for p in root.rglob('*') if p.is_file())
    rel = lambda p: p.relative_to(root).as_posix()
    photos, masks, auxiliary = [], [], []
    for path in files:
        parts = path.relative_to(root).parts
        if len(parts) == 3 and parts[1] in PARTITIONS and path.suffix.lower() in IMAGE_EXTENSIONS:
            if parts[0] in ('Cracks', 'Noncracks'):
                photos.append(path)
                continue
            if parts[0] == 'Pixel Labels':
                masks.append(path)
                continue
        auxiliary.append(rel(path))
    issue_names = ('invalid_files', 'decode_warnings', 'unexpected_mask_encoding',
                   'empty_masks', 'full_masks', 'ambiguous_masks', 'positive_without_mask',
                   'negative_with_mask', 'negative_nonempty_mask', 'dimension_mismatch',
                   'unmatched_name_pattern', 'orphan_masks', 'ambiguous_photo_ids')
    issues = {key: [] for key in issue_names}
    summaries = defaultdict(lambda: defaultdict(Counter))
    mask_index, photo_index = defaultdict(list), defaultdict(list)
    for path in masks:
        mask_index[(path.parent.name, path.stem)].append(path)
    for path in photos:
        photo_index[(path.parent.name, path.stem)].append(path)
    metadata_counts, metadata_examples = Counter(), {}

    def summarize(kind, details, metadata, name, notices):
        for key in ('mode', 'format', 'dtype'):
            summaries[kind][key][details[key]] += 1
        summaries[kind]['resolution'][f"{details['width']}x{details['height']}"] += 1
        for section, entries in metadata.items():
            for key, value in entries.items():
                tag = f'{kind}:{section}:{key}'
                metadata_counts[tag] += 1
                metadata_examples.setdefault(tag, dict(path=name, value=value))
        if notices:
            issues['decode_warnings'].append(dict(path=name, warnings=notices))

    mask_data = {}
    for i, path in enumerate(masks, 1):
        name = rel(path)
        try:
            array, details, metadata, notices = read_image(path)
            summarize('masks', details, metadata, name, notices)
            values, counts = np.unique(array, return_counts=True)
            values = list(map(int, values))
            valid = array.ndim == 2 and set(values) <= {0, 1, 255} and not (1 in values and 255 in values)
            if not valid:
                issues['unexpected_mask_encoding'].append(dict(path=name, values=values))
            positive_pixels = int(np.count_nonzero(array)) if valid else None
            mask_data[name] = dict(**details, positive_pixels=positive_pixels, valid=valid, values=values)
            for value, count in zip(values, counts):
                summaries['masks']['pixel_values'][str(value)] += int(count)
            if positive_pixels == 0:
                issues['empty_masks'].append(name)
            if positive_pixels == details['width']*details['height']:
                issues['full_masks'].append(name)
        except Exception as exc:
            issues['invalid_files'].append(dict(path=name, error=str(exc)))
        if i % 1000 == 0:
            print(f'Masks: {i}/{len(masks)}', flush=True)
    rows = []
    hashes, decoded, stems, groups = (defaultdict(list) for _ in range(4))
    for i, path in enumerate(photos, 1):
        name, part = rel(path), path.parent.name
        category = 'positive' if path.parent.parent.name == 'Cracks' else 'negative'
        matches = mask_index.get((part, path.stem), [])
        mask_path = rel(matches[0]) if len(matches) == 1 else ''
        faults = []
        if len(matches) > 1:
            faults.append('ambiguous_mask')
            issues['ambiguous_masks'].append(name)
        if not matches and category == 'positive':
            faults.append('missing_mask')
            issues['positive_without_mask'].append(name)
        if matches and category == 'negative':
            issues['negative_with_mask'].append(name)
        match = PATTERN.fullmatch(path.stem)
        group = match.group(1) if match else ''
        if not group:
            issues['unmatched_name_pattern'].append(name)
        row = dict(id=name.rsplit('.', 1)[0], image_path=name, mask_path=mask_path, partition=part,
                   category=category, width=None, height=None, mode='', positive_pixels=None,
                   positive_fraction=None, pixel_count_source='unknown', possible_group=group,
                   sha256='', decoded_sha256='', integrity='')
        try:
            row['sha256'] = file_hash(path)
            array, details, metadata, notices = read_image(path)
            summarize('photographs', details, metadata, name, notices)
            row.update({key: details[key] for key in ('width', 'height', 'mode')})
            rgb = np.asarray(Image.fromarray(array).convert('RGB'))
            digest = hashlib.sha256(str(rgb.shape).encode('ascii'))
            digest.update(rgb.tobytes())
            row['decoded_sha256'] = digest.hexdigest()
            if mask_path:
                mask = mask_data.get(mask_path)
                if not mask or not mask['valid']:
                    faults.append('invalid_mask')
                elif (mask['width'], mask['height']) != (row['width'], row['height']):
                    faults.append('dimension_mismatch')
                    issues['dimension_mismatch'].append(name)
                else:
                    row['positive_pixels'] = mask['positive_pixels']
                    row['pixel_count_source'] = 'mask_nonzero'
                    if category == 'negative' and mask['positive_pixels']:
                        faults.append('negative_nonempty_mask')
                        issues['negative_nonempty_mask'].append(name)
            elif not matches and category == 'negative':
                # Only explicit Noncracks photos; never synthesize a missing positive mask.
                row['positive_pixels'] = 0
                row['pixel_count_source'] = 'explicit_negative_category'
            if row['positive_pixels'] is not None:
                row['positive_fraction'] = row['positive_pixels']/(row['width']*row['height'])
        except Exception as exc:
            faults.append('invalid_image')
            issues['invalid_files'].append(dict(path=name, error=str(exc)))
        row['integrity'] = ';'.join(faults) if faults else 'ok'
        rows.append(row)
        for index, key in ((hashes, row['sha256']), (decoded, row['decoded_sha256']),
                           (stems, path.stem), (groups, group)):
            if key:
                index[key].append(name)
        if i % 1000 == 0:
            print(f'Photographs: {i}/{len(photos)}', flush=True)
    issues['orphan_masks'] = [rel(p) for p in masks if (p.parent.name, p.stem) not in photo_index]
    issues['ambiguous_photo_ids'] = [list(map(rel, paths)) for paths in photo_index.values() if len(paths)>1]
    occupancy = np.array([r['positive_fraction'] for r in rows if r['partition']=='train'
                          and r['category']=='positive' and r['positive_fraction'] is not None])
    occupancy_stats = dict(count=len(occupancy), unit='fraction', std_ddof=0)
    if len(occupancy):
        occupancy_stats.update(mean=float(occupancy.mean()), median=float(np.median(occupancy)),
                               std=float(occupancy.std()), min=float(occupancy.min()), max=float(occupancy.max()),
                               percentiles={str(p):float(np.percentile(occupancy,p)) for p in (5,25,75,95)})
    duplicates = lambda index: [paths for paths in index.values() if len(paths)>1]
    cross = lambda paths: len({p.split('/')[1] for p in paths})>1
    stats = dict(dataset_root=str(root), created_utc=datetime.now(timezone.utc).isoformat(), seed=42,
                 total_files=len(files), photographs=len(photos), masks=len(masks), auxiliary_files=auxiliary,
                 extensions=dict(Counter(p.suffix.lower() for p in files)),
                 size_bytes=sum(p.stat().st_size for p in files),
                 size_definition='Sum of logical file lengths, not filesystem allocation',
                 files_by_directory=dict(Counter(rel(p.parent) for p in files)), formats=summaries,
                 overall=distribution(rows),
                 partitions={p:dict(**distribution([r for r in rows if r['partition']==p]),
                                    masks=sum(m.parent.name==p for m in masks)) for p in PARTITIONS},
                 mask_policy=dict(background=0, crack='nonzero (1 or 255)',
                                  polarity='White=crack; semantic mapping visually confirmed in reference training panels',
                                  decoded_values='Pillow mode 1: False/True; conversion to L: 0/255',
                                  missing_negative_masks='Zero only for explicit Noncracks category',
                                  missing_positive_masks='Unknown, never synthesized'),
                 training_positive_occupancy=occupancy_stats, issues=issues,
                 duplicates=dict(repeated_stems=duplicates(stems), byte_identical=duplicates(hashes),
                                 byte_identical_cross_partition=[g for g in duplicates(hashes) if cross(g)],
                                 decoded_identical=duplicates(decoded),
                                 decoded_identical_cross_partition=[g for g in duplicates(decoded) if cross(g)]),
                 possible_acquisition_groups=dict(
                     rule='YYYY_MM_DD_HH_MM_SS prefix; suffix retained as opaque identifier',
                     interpretation='Filename hypothesis, not proof of shared source photograph',
                     count=len(groups), size_histogram=dict(Counter(len(g) for g in groups.values())),
                     cross_partition_count=sum(cross(g) for g in groups.values()),
                     cross_partition_image_count=sum(len(g) for g in groups.values() if cross(g)),
                     partition_combinations=dict(Counter('+'.join(sorted({p.split('/')[1] for p in g}))
                                                         for g in groups.values())),
                     group_count_per_partition={p:sum(any(n.split('/')[1]==p for n in g)
                                                     for g in groups.values()) for p in PARTITIONS},
                     details={key:dict(size=len(paths),
                                       partitions=dict(Counter(p.split('/')[1] for p in paths)),
                                       categories=dict(Counter(p.split('/')[0] for p in paths)))
                              for key, paths in sorted(groups.items())}),
                 metadata=dict(tag_counts=dict(metadata_counts), examples=metadata_examples),
                 limitations=['No perceptual similarity analysis or acquisition provenance supplied',
                              'Negative pixel counts rely on explicit Noncracks category',
                              'EXIF/info inspected; filesystem timestamps are not acquisition evidence'])
    output.mkdir(parents=True, exist_ok=True)
    with (output/'inventory.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['id'])
        writer.writeheader()
        writer.writerows(rows)
    stats['panels'] = dict(positive_ids=make_panel(rows,root,output/'positive_samples.jpg',True),
                          negative_ids=make_panel(rows,root,output/'negative_samples.jpg',False),
                          selection='Independent random.Random(42), sorted eligible training paths, without replacement')
    stats['elapsed_seconds'] = time.perf_counter()-started
    with (output/'statistics.json').open('w', encoding='utf-8') as stream:
        json.dump(stats,stream,indent=2,ensure_ascii=False)
    print(json.dumps({k:stats[k] for k in ('total_files','photographs','masks','size_bytes','partitions',
                                          'training_positive_occupancy','elapsed_seconds')},indent=2))
    print('Issue counts:', {k:len(v) for k,v in issues.items()})
    print('Reports:',output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DATASET_PATH)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'results/cracks4k/dataset_analysis')
    args = parser.parse_args()
    diagnose(args.root,args.output)


if __name__ == '__main__':
    main()
