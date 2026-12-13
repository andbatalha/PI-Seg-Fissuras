"""E07.2 synthetic masks. Run with python -B -m src.tests.check_skeleton_connections."""
import ast
from itertools import combinations
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np


def checks(c):
    configs = c.connection_configurations()
    assert len({x['id'] for x in configs}) == len(configs) == 6
    p = configs[0]['parameters']
    shape = (40, 350)
    labels = np.zeros(shape, dtype=int)
    labels[0, 10:140] = 1
    labels[0, 150:280] = 2
    weak = np.zeros(shape, bool)
    weak[0, 140:150] = True
    lengths = np.array([0, 130, 130])
    run = lambda lab, w, **opts: c.connect(lab, lab != 0, lengths, w, {**p, **opts})
    final, baseline, components, paths, _, _, _, _, pairs, stats = run(labels, weak)
    assert stats['used_connections'] == 1 and stats['recovered_components'] == 2
    assert final.sum() == 270 and not baseline.any() and paths.sum() == 10
    assert np.array_equal(final, components | paths)
    trace = next(pair['path'] for pair in pairs if pair['status'] == 'used')
    assert (np.abs(np.diff(trace, axis=0)).max(axis=1) == 1).all()
    assert not np.any(final & ~(weak | (labels != 0)))
    assert np.array_equal(final[labels != 0], np.ones(260, bool))
    assert run(labels, np.zeros(shape, bool))[-1]['rejected_support'] == 1
    interrupted = weak.copy()
    interrupted[0, 145] = False
    assert run(labels, interrupted)[-1]['rejected_path'] == 1
    assert run(labels, weak, max_gap=8)[-1]['rejected_distance'] == 4
    assert np.array_equal(run(labels, weak, max_gap=0)[0], baseline)
    perpendicular = labels.copy()
    perpendicular[0, 150:280] = 0
    perpendicular[:20, 150] = 2
    assert run(perpendicular, weak)[-1]['rejected_direction'] >= 1
    conflict = labels.copy()
    conflict[2, 150:280] = 3
    evidence = weak.copy()
    evidence[:3, 140:151] = True
    out = c.connect(conflict, conflict != 0, np.array([0,130,130,130]), evidence,
                    {**p, 'max_angle':45, 'min_support':.5})
    assert out[-1]['rejected_conflict'] >= 1
    occupied = [point for pair in out[-2] if pair['status'] != 'rejected' for point in (pair['a'],pair['b'])]
    assert len(occupied) == len(set(occupied))
    empty = np.zeros(shape, int)
    assert not c.connect(empty, empty != 0, np.array([0]), weak, p)[0].any()
    long = labels.copy()
    long[10, 1:300] = 3
    out = c.connect(long, long != 0, np.array([0,130,130,299]), weak, p)
    assert np.all(out[0][out[1]])
    disabled = c.connect(long, long != 0, np.array([0,130,130,299]), weak, {**p,'max_gap':0})
    assert np.array_equal(disabled[0], disabled[1])
    branched = np.zeros((30, 30), bool)
    branched[10, 2:22] = True
    branched[2:11, 10] = True
    assert c.endpoint_directions(branched, 10, 3)[2] > 0
    curve = np.zeros_like(branched)
    curve[np.arange(2,20), 2 + np.arange(18)//2] = True
    assert len(c.endpoint_directions(curve, 10, 3)[1]) == 2
    short = np.zeros_like(branched)
    short[1, 1:3] = True
    short[10, 10] = True
    assert len(c.endpoint_directions(short, 10, 3)[0]) == 2
    assert not c.endpoint_directions(short, 10, 3)[1]
    compact = np.zeros_like(branched, dtype=int)
    compact[10:15, 10:15] = 1
    center = np.zeros_like(branched)
    center[12,12] = True
    assert not c.connect(compact, center, np.array([0,1]), center, p)[0].any()
    truth = labels == 1
    values = c.connection_metrics(dict(connection_values=stats, connection_baseline=baseline,
        connection_components=components, connection_paths=paths), truth, final)
    assert values['component_tp'] == 130 and values['path_fp'] == 10
    assert values['added_pixels'] == values['added_tp'] + values['added_fp']
    assert c.summarize_connections([values,values])['added_precision'] == values['added_precision']


def main():
    for file in Path('src').rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'))
    try:
        from src import skeleton_connections
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2', 'scipy', 'skimage'):
            raise
        class Tree:
            def __init__(self, points):
                self.points = np.asarray(points)
            def query_pairs(self, radius):
                return {(i,j) for i,j in combinations(range(len(self.points)),2)
                        if np.linalg.norm(self.points[i]-self.points[j]) <= radius}
            def query(self, points):
                distances = np.linalg.norm(np.asarray(points)[:,None,:]-self.points, axis=2)
                return distances.min(axis=1), distances.argmin(axis=1)
        def line(y1,x1,y2,x2):
            n = max(abs(y2-y1),abs(x2-x1))+1
            return tuple(np.rint(np.linspace(a,b,n)).astype(int) for a,b in ((y1,y2),(x1,x2)))
        modules = {name: ModuleType(name) for name in
                   ('cv2','scipy','scipy.spatial','skimage','skimage.draw','skimage.morphology')}
        modules['scipy.spatial'].cKDTree = Tree
        modules['skimage.draw'].line = line
        modules['skimage.morphology'].skeletonize = None
        with patch.dict(sys.modules, modules):
            from src import skeleton_connections
            checks(skeleton_connections)
        print('PASS synthetic connections with supplied skeletons and substitute KDTree/line.')
    else:
        checks(skeleton_connections)
        print('PASS synthetic connections with supplied skeletons and real KDTree/line.')


if __name__ == '__main__':
    main()
