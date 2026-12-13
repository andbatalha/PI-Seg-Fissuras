"""E07.2: local, evidence constrained links between skeleton endpoints."""
from heapq import heappop, heappush
from math import acos, degrees, hypot, sqrt

import numpy as np
from scipy.spatial import cKDTree
from skimage.draw import line

from .structural_filter import structural_configurations, HYSTERESIS

OFFSETS = tuple((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x)
FIXED = dict(sigma=6, contrast_offset=35, connectivity=8, preliminary_min_area=32,
             min_group_skeleton_pixels=256, tangent_steps=10, min_tangent_steps=3,
             corridor_radius=3, threshold_delta=5)
COUNTS = ('candidate_components', 'endpoints', 'valid_directions', 'branch_pixels', 'candidate_pairs',
          'rejected_distance', 'rejected_direction', 'rejected_support', 'rejected_no_gap',
          'rejected_path', 'rejected_conflict', 'selected_connections', 'used_connections',
          'structural_groups', 'recovered_components', 'rejected_components',
          'component_pixels', 'path_pixels', 'component_tp', 'component_fp', 'path_tp', 'path_fp',
          'added_pixels', 'added_tp', 'added_fp', 'other_added_pixels', 'other_added_tp', 'other_added_fp',
          'distance_sum', 'support_sum')
DERIVED = ('distance_mean', 'distance_max', 'support_mean', 'component_precision', 'path_precision', 'added_precision')


def connection_configurations(group=None):
    if group not in (None, 'A', 'CTRL'):
        raise ValueError('Grupo E07.2 inválido')
    configs = []
    if group in (None, 'A'):
        for i, (gap, angle, support) in enumerate(((16,30,.7),(32,30,.7),(32,45,.7),(32,45,.5)), 1):
            configs.append(dict(id=f'E07.2-A-{i:02d}', method='E07.2', groups=['E07.2-A'],
                                parameters=dict(FIXED, max_gap=gap, max_angle=angle, min_support=support)))
    if group in (None, 'CTRL'):
        for i, (method, params) in enumerate((('E07.1', structural_configurations('A')[-1]['parameters']),
                                              ('E04.2', HYSTERESIS)), 1):
            configs.append(dict(id=f'E07.2-CTRL-{i:02d}', method='E07.2', groups=['E07.2-CTRL'],
                                parameters=dict(FIXED, control_method=method, control_parameters=params)))
    return configs


def endpoint_directions(skeleton, steps, minimum):
    h, w = skeleton.shape
    padded = np.pad(skeleton, 1)
    degree = sum(padded[1+y:1+y+h, 1+x:1+x+w].astype(np.uint8) for y, x in OFFSETS)
    endpoints = [tuple(map(int, p)) for p in np.argwhere(skeleton & (degree == 1))]
    directions = {}
    for start in endpoints:
        previous, current = None, start
        for n in range(steps):
            y, x = current
            choices = [(y+dy, x+dx) for dy, dx in OFFSETS
                       if padded[y+dy+1, x+dx+1] and (y+dy, x+dx) != previous]
            if len(choices) != 1:
                break
            previous, current = current, choices[0]
            vector = np.subtract(start, current)
            length = np.linalg.norm(vector)
            if n+1 >= minimum and length:
                directions[start] = vector / length
    return endpoints, directions, int(np.count_nonzero(skeleton & (degree >= 3)))


def digital_line(a, b):
    return np.column_stack(line(*a, *b))


def supported_path(a, b, straight, labels, weak, radius):
    """Dijkstra within the Euclidean radius of a digital line pixel."""
    low = np.maximum(straight.min(axis=0)-radius, 0)
    high = np.minimum(straight.max(axis=0)+radius+1, labels.shape)
    region = tuple(slice(lo, hi) for lo, hi in zip(low, high))
    local = labels[region]
    coords = np.indices(local.shape).reshape(2, -1).T + low
    distances = cKDTree(straight).query(coords)[0].reshape(local.shape)
    first, second = labels[a], labels[b]
    allowed = (distances <= radius) & (
        ((local == 0) & weak[region]) | (local == first) | (local == second))
    src, dst = tuple(np.subtract(a, low)), tuple(np.subtract(b, low))
    costs, parent, queue = {src: 0.}, {}, [(0., src)]
    while queue:
        cost, point = heappop(queue)
        if cost != costs[point]:
            continue
        if point == dst:
            path = [dst]
            while path[-1] != src:
                path.append(parent[path[-1]])
            return np.array(path[::-1]) + low
        y, x = point
        for dy, dx in OFFSETS:
            nxt = y+dy, x+dx
            if not (0 <= nxt[0] < local.shape[0] and 0 <= nxt[1] < local.shape[1] and allowed[nxt]):
                continue
            new_cost = cost + (sqrt(2) if dy and dx else 1)
            if new_cost < costs.get(nxt, np.inf):
                costs[nxt], parent[nxt] = new_cost, point
                heappush(queue, (new_cost, nxt))
    return None


def connect(labels, skeleton, lengths, weak, params):
    endpoints, directions, branches = endpoint_directions(skeleton, params['tangent_steps'], params['min_tangent_steps'])
    candidate = labels != 0
    count = len(lengths)-1
    parent = list(range(count+1))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    values = dict.fromkeys(COUNTS, 0)
    values.update(candidate_components=count, endpoints=len(endpoints), valid_directions=len(directions), branch_pixels=branches)
    pairs = []
    eligible = []
    sizes = np.bincount([labels[p] for p in endpoints], minlength=count+1)
    cross_pairs = (len(endpoints)**2 - sum(int(n)**2 for n in sizes)) // 2
    values['candidate_pairs'] = cross_pairs
    values['rejected_distance'] = cross_pairs
    nearby = (sorted(cKDTree(endpoints).query_pairs(params['max_gap']))
              if endpoints and params['max_gap'] > 0 else [])
    for i, j in nearby:
        a, b = endpoints[i], endpoints[j]
        ca, cb = int(labels[a]), int(labels[b])
        if ca == cb:
            continue
        values['rejected_distance'] -= 1
        vector = np.subtract(b, a)
        gap = hypot(*vector)
        record = dict(a=a, b=b, component_a=ca, component_b=cb, distance=gap,
                      angle_a=None, angle_b=None, support=None, path_length=None, status='rejected', reason=None)
        pairs.append(record)
        reason = 'direction'
        if a in directions and b in directions:
            angles = [degrees(acos(float(np.clip(np.dot(direction, vec)/gap, -1, 1))))
                      for direction, vec in ((directions[a], vector), (directions[b], -vector))]
            record.update(angle_a=angles[0], angle_b=angles[1])
            if max(angles) <= params['max_angle']:
                straight = digital_line(a, b)
                mid = straight[1:-1]
                outside = mid[~candidate[tuple(mid.T)]]
                reason = 'no_gap'
                if len(outside):
                    ratio = float(weak[tuple(outside.T)].mean())
                    record['support'] = ratio
                    reason = 'support'
                    if ratio >= params['min_support']:
                        path = supported_path(a, b, straight, labels, weak, params['corridor_radius'])
                        reason = 'path'
                        if path is not None:
                            record['path_length'] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                            eligible.append(((-ratio, max(angles), gap, ca, cb, a, b), record, path))
                            continue
        record['reason'] = reason
        values['rejected_'+reason] += 1
    occupied, selected = set(), []
    for _, record, path in sorted(eligible, key=lambda item: item[0]):
        a, b = record['a'], record['b']
        if a in occupied or b in occupied:
            record['reason'] = 'conflict'
            values['rejected_conflict'] += 1
            continue
        occupied.update((a, b))
        parent[root(record['component_b'])] = root(record['component_a'])
        record['status'] = 'selected'
        record['path'] = path
        selected.append((record, path))
    roots = np.array([root(i) for i in range(count+1)])
    totals = np.zeros(count+1, dtype=np.int64)
    np.add.at(totals, roots, lengths)
    accepted = totals[roots] >= params['min_group_skeleton_pixels']
    accepted[0] = False
    original = accepted[labels]
    baseline = (lengths >= 256)[labels] & candidate
    path_mask = np.zeros_like(candidate)
    selected_mask = path_mask.copy()
    for record, path in selected:
        selected_mask[tuple(path.T)] = True
        if accepted[record['component_a']]:
            record['status'] = 'used'
            path_mask[tuple(path.T)] = True
    # A selected path may traverse only its two participating, accepted components.
    path_mask &= ~candidate
    final = original | path_mask
    recovered = original & ~baseline
    used = [r for r, _ in selected if r['status'] == 'used']
    values.update(selected_connections=len(selected), used_connections=len(used),
                  structural_groups=len(set(roots[1:])), rejected_components=count-int(accepted.sum()),
                  recovered_components=int(np.count_nonzero(accepted & (lengths < 256))),
                  distance_sum=sum(r['distance'] for r in used), support_sum=sum(r['support'] for r in used),
                  distance_max=max((r['distance'] for r in used), default=None))
    assert not np.any(baseline & ~final)
    assert not np.any(final & ~(candidate | weak))
    return final, baseline, recovered, path_mask, selected_mask, roots[labels], endpoints, directions, pairs, values


def segment_connections(image, params, diagnostics):
    from .segmentation import segment
    from .hysteresis import weak_candidates_a
    reference = dict(structural_configurations('A')[-1]['parameters'])
    for key in ('sigma', 'contrast_offset', 'connectivity', 'preliminary_min_area'):
        reference[key] = params[key]
    if params.get('control_method') == 'E07.1':
        reference = params['control_parameters']
    baseline, stages, _ = segment(image, 'E07.1', reference, True)
    panels = {key: pixels for key, _, pixels in stages['differential_stages']}
    labels, skeleton = stages['structural_labels'], panels['skeleton_mask'] != 0
    if 'control_method' in params:
        final = baseline if params['control_method'] == 'E07.1' else segment(image, params['control_method'], params['control_parameters'])
        if not diagnostics:
            return final
        values = dict.fromkeys(COUNTS, 0)
        values.update(candidate_components=len(stages['structural_lengths'])-1, distance_max=None)
        blank = np.zeros_like(baseline, dtype=bool)
        return final, {**stages, 'connection_values': values, 'connection_control': True,
            'connection_baseline': baseline, 'connection_components': blank, 'connection_paths': blank}, params
    # E07.1 exposes the same grayscale, Gaussian and thresholds used by E04.2.
    _, _, weak = weak_candidates_a(stages['structural_source'], params['threshold_delta'])
    final, check, recovered, paths, selected, groups, endpoints, directions, pairs, values = connect(
        labels, skeleton, stages['structural_lengths'], weak, params)
    assert np.array_equal(check, baseline != 0)
    final = final.astype(np.uint8)
    if not diagnostics:
        return final
    endpoint_mask = np.zeros_like(final)
    if endpoints:
        endpoint_mask[tuple(np.array(endpoints).T)] = 1
    panels = [('rgb','RGB original',image), ('candidate_mask','Candidata forte M',(labels != 0).astype(np.uint8)),
        ('weak_mask','Máscara fraca W',weak.astype(np.uint8)), ('skeleton_mask','Esqueleto',skeleton.astype(np.uint8)),
        ('endpoint_mask','Extremidades',endpoint_mask), ('selected_mask','Conexões selecionadas',selected.astype(np.uint8)),
        ('groups_mask','Componentes recuperados',recovered.astype(np.uint8)), ('final_mask','Máscara final',final),
        ('baseline_mask','E07.1-A-03',baseline)]
    return final, dict(differential_stages=panels, connection_values=values, connection_pairs=pairs,
        connection_groups=groups, connection_endpoints=endpoints, connection_directions=directions,
        connection_skeleton=skeleton, connection_baseline=baseline, connection_components=recovered,
        connection_paths=paths), params


def connection_metrics(stages, truth, prediction):
    values = dict(stages['connection_values'])
    real = truth != 0
    added = (prediction != 0) & (stages['connection_baseline'] == 0)
    components, paths = stages['connection_components'], stages['connection_paths']
    assert not np.any(components & paths)
    other = added & ~(components | paths)
    if not stages.get('connection_control'):
        assert not other.any()
        assert np.array_equal(added, components | paths)
        baseline = stages['connection_baseline'] != 0
        final = prediction != 0
        assert not np.any(baseline & ~final)
        assert np.count_nonzero(final & real) >= np.count_nonzero(baseline & real)
        assert np.count_nonzero(final & ~real) >= np.count_nonzero(baseline & ~real)
    for prefix, mask in (('component', components), ('path', paths), ('added', added), ('other_added', other)):
        values[prefix+'_pixels'] = int(mask.sum())
        values[prefix+'_tp'] = int((mask & real).sum())
        values[prefix+'_fp'] = int((mask & ~real).sum())
    return {**values, **derived(values)}


def derived(values):
    keys = dict(distance_mean=('distance_sum','used_connections'), support_mean=('support_sum','used_connections'),
                component_precision=('component_tp','component_pixels'), path_precision=('path_tp','path_pixels'),
                added_precision=('added_tp','added_pixels'))
    return {key: values[a]/values[b] if values[b] else None for key,(a,b) in keys.items()}


def summarize_connections(rows):
    values = {key: sum(row[key] for row in rows) for key in COUNTS}
    return {**values, **derived(values), 'distance_max': max(
        (row['distance_max'] for row in rows if row['distance_max'] is not None), default=None)}
