"""E10.2 localized terminal-branch pruning."""
from copy import deepcopy
from math import hypot

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from .growth_control import growth_configurations
from .consensus_fusion import change_counts

RULES = {'A': ('ab','light','color'), 'B': ('ab_shape','color_shape','shape'), 'CTRL': ('control',)}
FIELDS = ('components_analyzed','junctions','terminal_branches','eligible','rejected','preserved',
          'connectivity_blocked','insufficient_reference','removed_pixels','removed_tp','removed_fp',
          'removed_fp_fraction','component_change','positive_became_empty')
BINS = {'length':[0,16,32,64,128,256], 'width_ratio':[0,.75,1,1.3,2,4],
        'elongation':[0,1,3,5,10,32], 'delta_ab':[0,4,8,16,32,128],
        'delta_L':[-100,-12,0,12,24,100]}


def branch_configurations(group=None):
    if group is not None and group not in RULES:
        raise ValueError('Grupo E10.2 inválido')
    baseline = growth_configurations('B')[1]['parameters']
    return [dict(id=f'E10.2-{name}-{i:02d}', method='E10.2', groups=[f'E10.2-{name}'],
                 parameters={'rule':rule,'baseline':deepcopy(baseline)})
            for name,rules in RULES.items() if group in (None,name)
            for i,rule in enumerate(rules,1)]


def graph(skeleton):
    points = {tuple(map(int,p)) for p in np.argwhere(skeleton)}
    result = {}
    for y,x in sorted(points):
        result[y,x] = [(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1)
                       if (dy or dx) and (y+dy,x+dx) in points and
                       (not (dy and dx) or ((y+dy,x) not in points and (y,x+dx) not in points))]
    return result


def trace(edges, previous, current):
    path = [previous,current]
    seen = set(path)
    while len(edges[current]) == 2:
        nxt = next(p for p in edges[current] if p != previous)
        if nxt in seen:
            return [], 0.
        path.append(nxt)
        seen.add(nxt)
        previous,current = current,nxt
    return path, sum(hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(path,path[1:]))


def circuit(edges):
    pending = {p for p, adjacent in edges.items() if len(adjacent) >= 3}
    clusters = {}
    while pending:
        start = min(pending)
        todo = [start]
        pending.remove(start)
        while todo:
            point = todo.pop()
            clusters[point] = start
            for other in edges[point]:
                if other in pending:
                    pending.remove(other)
                    todo.append(other)
    return clusters


def terminal_paths(edges, clusters):
    members = {}
    for point, junction in clusters.items():
        members.setdefault(junction, []).append(point)
    for point, adjacent in edges.items():
        if len(adjacent) != 1:
            continue
        path, length = trace(edges, point, adjacent[0])
        if not path or path[-1] not in clusters:
            yield point, path, length, [], 'sem junção'
            continue
        junction = clusters[path[-1]]
        routes = {}
        for p in members[junction]:
            for neighbor in edges[p]:
                if neighbor in clusters and clusters[neighbor] == junction:
                    continue
                route, extent = trace(edges,p,neighbor)
                if not route or set(route[1:]).intersection(path) or clusters.get(route[-1]) == junction:
                    continue
                if extent >= 1.5*length:
                    # Distinct exits must have distinct destinations, including junction clusters.
                    target = clusters.get(route[-1], route[-1])
                    if target in routes or any(set(route[1:]) & set(other[1:]) for other in routes.values()):
                        routes[target] = None
                        break
                    routes[target] = route
            if any(route is None for route in routes.values()):
                break
        reason = ('comprimento superior a 64' if length > 64 else
                  'continuações ambíguas' if any(r is None for r in routes.values()) else
                  'menos de duas continuações longas' if len(routes) < 2 else None)
        yield point,path,length,list(routes.values())[:2],reason


def mask_for(shape, points):
    mask = np.zeros(shape,bool)
    if points:
        mask[tuple(np.asarray(points).T)] = True
    return mask


def distance_to(mask):
    return distance_transform_edt(~mask)


def owned(component, skeleton, points, protected):
    line = mask_for(component.shape, points)
    distance = distance_to(line)
    other = skeleton & ~line
    region = component & ~protected
    if other.any():
        region &= distance < distance_to(other)
    return region, region & (distance <= 2)


def junction_protection(shape, junctions, radii):
    protected = np.zeros(shape,bool)
    for y,x in junctions:
        radius = max(2.,radii[y,x])
        size = int(np.ceil(radius))
        y1,y2 = max(0,y-size),min(shape[0],y+size+1)
        x1,x2 = max(0,x-size),min(shape[1],x+size+1)
        yy,xx = np.ogrid[y1:y2,x1:x2]
        protected[y1:y2,x1:x2] |= (yy-y)**2+(xx-x)**2 <= radius**2
    return protected


def local_route(route):
    local, length = [], 0.
    for a,b in zip(route,route[1:]):
        length += hypot(b[0]-a[0],b[1]-a[1])
        if length > 32:
            break
        local.append(b)
    return local


def connected_after(component, protected, removal):
    remaining = component & ~removal
    return (not np.any(protected & ~remaining) and remaining.any() and
            cv2.connectedComponents(remaining.astype(np.uint8), connectivity=8)[0] == 2)


def analyze(image, main, rule, diagnostics):
    if rule == 'control' or not main.any():
        return main.copy(), [], {}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(main.astype(np.uint8), connectivity=8)
    skeleton = skeletonize(main, method='zhang')
    lab = None
    final = main.copy()
    marks = {key:np.zeros_like(main) for key in ('endpoints','junctions','protected','candidates')}
    records = []
    junction_count = 0
    h,w = main.shape
    for ident in range(1,count):
        x,y,width,height,_ = map(int,stats[ident])
        roi = np.s_[y:y+height,x:x+width]
        component = labels[roi] == ident
        skel = skeleton[roi] & component
        edges = graph(skel)
        clusters = circuit(edges)
        junction_count += len(set(clusters.values()))
        radii = distance_transform_edt(np.pad(component,1))[1:-1,1:-1]
        protected = junction_protection(component.shape,clusters,radii) & component
        marks['protected'][roi] |= protected
        marks['junctions'][roi] |= mask_for(component.shape,list(clusters))
        proposed = []
        for point,path,length,routes,reason in terminal_paths(edges,clusters):
            py,px = point[0]+y,point[1]+x
            marks['endpoints'][py,px] = True
            record = dict(component=ident,length=length,endpoint=[py,px],reason=reason,
                          eligible=False,removed=False)
            records.append(record)
            if reason is None and min(py,px,h-1-py,w-1-px) <= 8:
                record['reason'] = 'extremidade próxima à borda'
            if record['reason']:
                continue
            branch = path[:-1]
            region,sample = owned(component,skel,branch,protected)
            coords = np.argwhere(region)
            if not len(coords) or np.any((coords+[y,x] == 0) | (coords+[y,x] == [h-1,w-1])):
                record['reason'] = 'região vazia ou toca a borda'
                continue
            record['eligible'] = True
            marks['candidates'][roi] |= region
            refs = [local_route(route) for route in routes]
            ref_sample = np.zeros_like(region)
            for route,local in zip(routes,refs):
                if local:
                    owner,_ = owned(component,skel,route[1:],protected)
                    ref_sample |= owner & (distance_to(mask_for(component.shape,local)) <= 2)
            branch_points = mask_for(component.shape,branch) & ~protected
            ref_points = mask_for(component.shape,refs[0]+refs[1]) & ~protected
            if diagnostics:
                record.update(_region=(roi,region), _samples=(roi,sample,ref_sample))
            if not branch_points.any() or not ref_points.any():
                record['reason'] = 'raios insuficientes'
                continue
            rb,rr = float(np.median(radii[branch_points])),float(np.median(radii[ref_points]))
            if min(rb,rr) <= 0:
                record['reason'] = 'raios indefinidos'
                continue
            width_ratio,elongation = rb/rr,length/(2*rb)
            shape = width_ratio >= 1.3 or elongation <= 3
            record.update(radius=rb,reference_radius=rr,width_ratio=width_ratio,elongation=elongation,shape=shape,
                          branch_samples=int(sample.sum()),reference_samples=int(ref_sample.sum()))
            ab = light = False
            if rule != 'shape' or diagnostics:
                if min(sample.sum(),ref_sample.sum()) < 16:
                    record['insufficient_reference'] = True
                    if rule != 'shape':
                        record['reason'] = 'amostras LAB insuficientes'
                        continue
                else:
                    if lab is None:
                        lab = cv2.cvtColor(image.astype(np.float32)/255,cv2.COLOR_RGB2Lab)
                    branch_lab,ref_lab = np.median(lab[roi][sample],axis=0),np.median(lab[roi][ref_sample],axis=0)
                    delta_ab,delta_L = float(np.linalg.norm(branch_lab[1:]-ref_lab[1:])),float(branch_lab[0]-ref_lab[0])
                    ab,light = delta_ab >= 8,delta_L >= 12
                    record.update(branch_lab=branch_lab.tolist(),reference_lab=ref_lab.tolist(),
                                  delta_ab=delta_ab,delta_L=delta_L,ab=ab,light=light)
            decision = {'ab':ab,'light':light,'color':ab or light,'ab_shape':ab and shape,
                        'color_shape':(ab or light) and shape,'shape':shape}[rule]
            if decision:
                proposed.append((record,region,mask_for(component.shape,branch)))
            else:
                record['reason'] = 'critérios insuficientes'
        if proposed:
            removal = np.logical_or.reduce([region for _,region,_ in proposed])
            pruned_paths = np.logical_or.reduce([path for _,_,path in proposed])
            if connected_after(component,protected | (skel & ~pruned_paths),removal):
                final[roi] &= ~removal
                for record,_,_ in proposed:
                    record.update(removed=True,reason='critérios satisfeitos')
            else:
                for record,_,_ in proposed:
                    record['reason'] = 'proteção da conectividade'
    assert not np.any(final & ~main)
    return final,records,dict(marks,skeleton=skeleton,junction_count=junction_count,component_count=count-1)


def segment_branches(image, params, diagnostics):
    from .segmentation import segment
    if not params:
        params = branch_configurations('A')[0]['parameters']
    main = segment(image,'E10.1',params['baseline']) != 0
    final,records,info = analyze(image,main,params['rule'],diagnostics)
    if not diagnostics:
        return final.astype(np.uint8)
    panels = [('rgb','RGB original',image),('reference_mask','Referência E10.1-B-02',main.astype(np.uint8))]
    for key,title in [('skeleton','Esqueleto'),('endpoints','Extremidades'),('junctions','Junções'),
                      ('protected','Proteção das junções'),('candidates','Regiões candidatas')]:
        if key in info:
            panels.append((key+'_mask',title,info[key].astype(np.uint8)))
    panels.extend([('removed_mask','Regiões removidas',(main & ~final).astype(np.uint8)),
                   ('final_mask','Máscara final',final.astype(np.uint8))])
    return final.astype(np.uint8),dict(differential_stages=panels,branch_main=main,branches=records,
                                       branch_info=info),params


def branch_metrics(stages,truth,prediction):
    main, final, real = stages['branch_main'],prediction != 0,truth != 0
    changes = change_counts(main,final,real,'')
    assert changes['added_pixels'] == 0
    records,info = stages['branches'],stages['branch_info']
    removed = sum(r['removed'] for r in records)
    result = dict(components_analyzed=info.get('component_count',0),junctions=info.get('junction_count',0),
                  terminal_branches=sum(r['reason'] != 'sem junção' for r in records),
                  eligible=sum(r['eligible'] for r in records),rejected=removed,
                  preserved=sum(r['reason'] != 'sem junção' and not r['removed'] for r in records),
                  connectivity_blocked=sum(r['reason'] == 'proteção da conectividade' for r in records),
                  insufficient_reference=sum(bool(r.get('insufficient_reference')) for r in records),
                  component_change=0,positive_became_empty=int(real.any() and main.any() and not final.any()))
    result.update({key:value for key,value in changes.items() if key.startswith('removed')})
    hist = {}
    for key,edges in BINS.items():
        values = [r[key] for r in records if key in r]
        hist[key] = np.histogram(values,bins=[-np.inf,*edges,np.inf])[0].tolist()
    return {**result,'removed_fp_fraction':result['removed_fp']/result['removed_pixels'] if result['removed_pixels'] else None,
            'branch_diagnostics':{'histograms':hist}}


def summarize_branches(rows):
    totals = {key:sum(row[key] for row in rows) for key in FIELDS if key != 'removed_fp_fraction'}
    hist = {key:np.sum([row['branch_diagnostics']['histograms'][key] for row in rows],axis=0).tolist() for key in BINS}
    return {**totals,'removed_fp_fraction':totals['removed_fp']/totals['removed_pixels'] if totals['removed_pixels'] else None,
            'histogram_edges':BINS,'histograms':hist}
