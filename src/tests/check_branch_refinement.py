"""Synthetic branch graph, pruning, inspector and checkpoint checks."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np


def check(b, real):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    configs = b.branch_configurations()
    assert len(configs) == len({c['id'] for c in configs}) == 7
    historical = Path('results/cracks4k/experiments/E10.1/configuration.json')
    if historical.exists():
        assert configs[-1]['parameters']['baseline'] == json.loads(
            historical.read_text(encoding='utf-8'))['parameters']['E10.1-B-02']
    shape = (120,150)
    skel = np.zeros(shape,bool)
    skel[70,15:135] = True
    skel[52:70,75] = True
    main = np.zeros(shape,bool)
    main[67:74,15:135] = True
    main[50:68,70:81] = True
    rgb = np.full((*shape,3),35,np.uint8)
    truth = np.zeros(shape,bool)
    truth[67:74,15:135] = True
    if not real:
        b.skeletonize = lambda mask,method: skel & mask
    pred, rows, info = b.analyze(rgb,main,'ab',True)
    assert np.array_equal(pred,main)
    assert any(r['eligible'] and r['reason'] == 'critérios insuficientes' for r in rows)
    for color in ((150,80,35),(30,125,135)):
        rgb[50:66,70:81] = color
        pred, rows, info = b.analyze(rgb,main,'ab',True)
        assert any(r['removed'] and r['delta_ab'] >= 8 for r in rows)
        assert not np.any(pred & ~main) and np.all(pred[info['protected']])
        assert b.cv2.connectedComponents(pred.astype(np.uint8),connectivity=8)[0] == 2
    def source(image,method,params,return_intermediates=False):
        assert method == 'E10.1' and params == configs[-1]['parameters']['baseline']
        return main.astype(np.uint8)
    with patch.object(segmentation,'segment',source):
        control, _, _ = b.segment_branches(rgb,configs[-1]['parameters'],True)
        pred, stages, used = b.segment_branches(rgb,configs[0]['parameters'],True)
    assert np.array_equal(control,main)
    values = b.branch_metrics(stages,truth,pred)
    baseline = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),main.astype(np.uint8))
    counts = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),pred)
    assert counts['TP'] <= baseline['TP'] and counts['FP'] <= baseline['FP']
    assert evaluation.calculate_metrics(counts)['Recall'] <= evaluation.calculate_metrics(baseline)['Recall']
    assert values['removed_tp']+values['removed_fp'] == int((main & (pred == 0)).sum())
    assert values['rejected'] == 1
    empty = np.zeros_like(main)
    assert not b.analyze(rgb,empty,'color',True)[0].any()
    thin = skel.copy()
    thin[52:70,75] = False
    assert np.array_equal(b.analyze(rgb,thin,'ab',True)[0],thin)
    thin[62:70,75] = True
    output, tiny, _ = b.analyze(rgb,thin,'color',True)
    assert np.array_equal(output,thin) and any(r.get('insufficient_reference') for r in tiny)
    broken = np.zeros_like(main); broken[67:74,45:48] = True
    assert not b.connected_after(main,truth & ~broken,broken)
    with patch.object(b,'connected_after',return_value=False):
        kept, blocked, _ = b.analyze(rgb,main,'ab',True)
        assert np.array_equal(kept,main) and any(r['reason']=='proteção da conectividade' for r in blocked)
    branch = np.zeros(shape,bool)
    branch[70,15:135] = True
    branch[np.arange(52,70),np.arange(57,75)] = True
    edges = b.graph(branch)
    paths = list(b.terminal_paths(edges,b.circuit(edges)))
    diagonal = next(entry for entry in paths if entry[0] == (52,57))
    assert np.isclose(diagonal[2],17*np.sqrt(2)+1) and diagonal[-1] is None
    # A short diagonal Y without two substantially longer continuations is preserved.
    y = np.zeros(shape,bool)
    for i in range(19):
        y[60-i,75-i] = y[60-i,75+i] = y[60+i,75] = True
    edges = b.graph(y)
    assert all(item[-1] for item in b.terminal_paths(edges,b.circuit(edges)))
    adjacent = skel.copy()
    adjacent[71:80,76] = True
    assert len(set(b.circuit(b.graph(adjacent)).values())) == 1
    # The terminal endpoint near a border is rejected regardless of its color.
    edge = np.zeros(shape,bool)
    edge[25,15:135] = True
    edge[4:25,75] = True
    with patch.object(b,'skeletonize',side_effect=lambda mask,method: edge):
        kept, records, _ = b.analyze(rgb,edge,'ab',True)
        assert np.array_equal(kept,edge)
        assert any(r['reason']=='extremidade próxima à borda' for r in records)
    # A wide owned region can reach the border even when the skeleton endpoint does not.
    wide = edge.copy()
    wide[:25,71:80] = True
    interior = edge.copy(); interior[:10] = False
    with patch.object(b,'skeletonize',return_value=interior):
        kept, records, _ = b.analyze(rgb,wide,'ab',True)
        assert np.array_equal(kept,wide)
        assert any(r['reason']=='região vazia ou toca a borda' for r in records)
    # Two compact branches at the same junction, processed together from the original mask.
    dual = main.copy(); dual[73:91,70:81] = True
    dual_skel = skel.copy(); dual_skel[71:89,75] = True
    dual_rgb = rgb.copy(); dual_rgb[74:91,70:81] = (150,80,35)
    with patch.object(b,'skeletonize',return_value=dual_skel):
        kept, records, _ = b.analyze(dual_rgb,dual,'ab',True)
        assert sum(row['removed'] for row in records) == 2
        assert b.cv2.connectedComponents(kept.astype(np.uint8),connectivity=8)[0] == 2
    long = skel.copy(); long[2:52,75] = True
    edges = b.graph(long)
    assert any(item[-1]=='comprimento superior a 64' for item in b.terminal_paths(edges,b.circuit(edges)))
    st = Mock()
    st.selectbox.return_value = next(i for i,row in enumerate(stages['branches']) if row['removed'])
    tree = ast.parse(Path('src/inspector_app.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_branch_diagnostics')
    ns = dict(np=np,st=st)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'inspector_app.py','exec'),ns)
    ns['_branch_diagnostics'](dict(stages=stages,truth=truth,prediction=pred,image=rgb))
    assert st.image.call_count == 2 and st.json.call_count == 2
    row = dict(id='synthetic',category='positive',counts=counts,metrics=evaluation.calculate_metrics(counts),**values)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E10.2-synthetic'; folder.mkdir()
        key = configs[0]['id']
        parameter_sweep._checkpoint(folder,configs,{key:[row]},{key:'synthetic'},'train',42,{}, {key:0})
        assert experiment_catalog.catalog(Path(tmp))[0]['family']=='E10'
        assert json.loads((folder/'metrics.json').read_text(encoding='utf-8'))[key]['branches']['rejected']==1


def main():
    for file in Path('src').rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'))
    try:
        from src import branch_refinement
        from skimage.filters import frangi
    except ModuleNotFoundError as exc:
        if exc.name not in ('cv2','scipy','skimage'):
            raise
        from src.tests.check_adaptive_refinement import components
        names = ('cv2','scipy','scipy.ndimage','skimage','skimage.filters','skimage.morphology')
        modules = {name:ModuleType(name) for name in names}
        modules['skimage.filters'].frangi = None
        modules['skimage.morphology'].skeletonize = None
        def stats(mask,connectivity=8):
            count,labels = components(mask,connectivity)
            boxes = np.zeros((count,5),int)
            for i in range(1,count):
                points = np.argwhere(labels == i)
                y,x = points.min(axis=0)
                h,w = points.max(axis=0)-points.min(axis=0)+1
                boxes[i] = x,y,w,h,len(points)
            return count,labels,boxes,None
        def distance(mask):
            zeros = np.argwhere(~mask.astype(bool))
            points = np.indices(mask.shape).reshape(2,-1).T
            return np.concatenate([np.sqrt(((p[:,None]-zeros)**2).sum(axis=2).min(axis=1))
                                   for p in np.array_split(points,64)]).reshape(mask.shape)
        cv = modules['cv2']
        cv.connectedComponentsWithStats,cv.connectedComponents = stats,components
        cv.COLOR_RGB2Lab = 1
        cv.cvtColor = lambda rgb,mode: np.stack((rgb.mean(axis=2)*100,
            (rgb[...,0]-rgb[...,1])*100,(rgb[...,1]-rgb[...,2])*100),axis=2)
        modules['scipy.ndimage'].distance_transform_edt = distance
        with patch.dict(sys.modules,modules):
            from src import branch_refinement
            check(branch_refinement,False)
        print('PASS E10.2 with substitute LAB, distances, skeletons and connected components.')
    else:
        check(branch_refinement,True)
        print('PASS E10.2 with real OpenCV, SciPy and Zhang.')


if __name__ == '__main__':
    main()
