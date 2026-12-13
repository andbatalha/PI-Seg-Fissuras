"""Synthetic checks for E13, using OpenCV and scikit-image when available."""
import ast
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from .check_adaptive_resegmentation import components


@contextmanager
def libraries(real):
    if real:
        from src import directional_segmentation
        yield directional_segmentation
        return
    names = ('cv2','skimage','skimage.filters','skimage.morphology','skimage.feature')
    mods = {name:ModuleType(name) for name in names}
    cv, filters = mods['cv2'],mods['skimage.filters']
    mods['skimage'].__version__ = 'synthetic'
    cv.CV_32F,cv.BORDER_REFLECT_101,cv.BORDER_CONSTANT,cv.COLOR_RGB2GRAY = 5,4,0,0
    cv.MORPH_ELLIPSE,cv.CC_STAT_AREA,cv.THRESH_BINARY_INV,cv.THRESH_OTSU = 2,4,1,8
    cv.cvtColor = lambda image,code: image[...,0]
    cv.GaussianBlur = lambda image,size,sigmaX: image.copy()
    cv.threshold = lambda image,*args: (65.,(image <= 65).astype(np.uint8))
    cv.connectedComponents = components
    def stats(mask,connectivity=8):
        count,labels = components(mask,connectivity)
        table = np.zeros((count,5),np.int32)
        table[:,4] = np.bincount(labels.ravel(),minlength=count)
        return count,labels,table,None
    def ellipse(mode,size):
        r = size[0]//2
        y,x = np.ogrid[-r:r+1,-r:r+1]
        return y*y+x*x <= r*r
    def morph(mask,kernel,op,borderValue):
        r = kernel.shape[0]//2
        h,w = mask.shape
        padded = np.pad(mask,r,constant_values=borderValue)
        result = np.full_like(mask,1 if op is np.minimum else 0)
        for y,x in np.argwhere(kernel):
            op(result,padded[y:y+h,x:x+w],out=result)
        return result
    def filter2d(image,depth,kernel,borderType):
        assert depth == cv.CV_32F and image.dtype == np.float32 and borderType == cv.BORDER_REFLECT_101
        ry,rx = (n//2 for n in kernel.shape)
        padded = np.pad(image,((ry,ry),(rx,rx)),mode='reflect')
        size = tuple(a+b-1 for a,b in zip(padded.shape,kernel.shape))
        axes = (0,1)
        conv = np.fft.irfft2(np.fft.rfft2(padded,s=size,axes=axes) *
                            np.fft.rfft2(kernel[::-1,::-1],s=size,axes=axes),s=size,axes=axes)
        h,w = image.shape
        return conv[2*ry:2*ry+h,2*rx:2*rx+w].astype(np.float32)
    def box(image,depth,window,normalize,borderType):
        assert depth == cv.CV_32F and image.dtype == np.float32 and borderType == cv.BORDER_REFLECT_101
        w = window[0]
        pad = np.pad(image,w//2,mode='reflect')
        sums = np.pad(pad,((1,0),(1,0))).cumsum(0,dtype=np.float64).cumsum(1)
        result = sums[w:,w:]-sums[:-w,w:]-sums[w:,:-w]+sums[:-w,:-w]
        return (result/(w*w) if normalize else result).astype(np.float32)
    cv.connectedComponentsWithStats,cv.getStructuringElement,cv.filter2D,cv.boxFilter = stats,ellipse,filter2d,box
    cv.dilate = lambda mask,kernel,borderType=0,borderValue=0: morph(mask,kernel,np.maximum,borderValue)
    cv.erode = lambda mask,kernel,borderType=0,borderValue=1: morph(mask,kernel,np.minimum,borderValue)
    def local(image,window_size,k,r=None):
        assert image.dtype == np.float32 and image.max() > 1 and window_size == 65
        mean = box(image,5,(65,65),True,4)
        std = np.sqrt(np.maximum(0,box(image**2,5,(65,65),True,4)-mean**2))
        return mean*(1+k*(std/r-1)) if r else mean-k*std
    def hessian(image,sigmas,black_ridges,mode,**options):
        assert image.dtype == np.float32 and 0 <= image.min() <= image.max() <= 1
        assert sigmas == (1.5,3,6) and black_ridges and mode == 'reflect'
        if options:
            assert options == {'alpha':.5,'beta':.5,'gamma':None}
        return np.maximum(image.mean()-image,0)
    def centerlines(mask,method):
        assert method == 'zhang'
        n,labels = components(mask)
        result = np.zeros_like(mask)
        for i in range(1,n):
            y,x = np.where(labels == i)
            middle = (int(y.max())+int(y.min()))//2
            result[middle,:] |= labels[middle,:] == i
        return result
    filters.sato = filters.frangi = hessian
    mods['skimage.feature'].hessian_matrix = lambda image,sigma,**kwargs: image
    mods['skimage.feature'].hessian_matrix_eigvals = lambda image: np.stack(
        (np.maximum(image.mean()-image,0), np.minimum(image.mean()-image,0)))
    filters.threshold_niblack = filters.threshold_sauvola = local
    mods['skimage.morphology'].skeletonize = centerlines
    with patch.dict(sys.modules,mods):
        from src import directional_segmentation
        yield directional_segmentation


def filter_checks(e,real):
    def diagnostic(name, angle, width, dark, light, params):
        return (f'{name} | orientação={angle}° largura={width} | '
                f'escura centro={dark[center]:.9g} mín/máx=({dark.min():.9g}, {dark.max():.9g}) | '
                f'clara centro={light[center]:.9g} mín/máx=({light.min():.9g}, {light.max():.9g}) | {params}')
    bank = e.directional_kernels()
    assert len(bank) == 24 and bank is e.directional_kernels()
    for kernel in bank:
        assert kernel.shape[0] % 2 and kernel.dtype == np.float32
        assert np.isclose(kernel[kernel > 0].sum(),1)
        assert np.isclose(kernel[kernel < 0].sum(),-1) and abs(kernel.sum()) < 1e-6
    shape = (105,105)
    yy,xx = np.indices(shape)
    constant = np.full(shape,180,np.float32)
    response,_ = e.directional_response(constant)
    assert np.max(np.abs(response)) < 1e-3
    center = (52,52)
    for offset,angle in [(yy-52,0),(xx-52,90),(yy-xx,45)]:
        for width in (3,7,15):
            dark = np.where(np.abs(offset) <= width//2,30,180).astype(np.float32)
            bright = 210-dark
            response,index = e.directional_response(dark,True)
            inverse,_ = e.directional_response(bright)
            msg = diagnostic('Direcional',angle,width,response,inverse,dict(angles=e.ANGLES,widths=e.WIDTHS))
            assert response[center] > 50 and inverse[center] < .6*response[center], msg
            assert e.ANGLES[index[center]%8] == angle, msg
    if real:
        from skimage.filters import frangi, sato
        for offset,angle in [(yy-52,0),(xx-52,90),((yy-xx)/np.sqrt(2),45)]:
            for width in (3,7,15):
                for gaussian_profile in (False,True):
                    profile = np.exp(-.5*(offset/(width/2))**2) if gaussian_profile else np.abs(offset) <= width/2
                    dark = (.8-.6*profile).astype(np.float32)
                    bright = 1-dark
                    opts = dict(sigmas=e.SCALES,black_ridges=True,mode='reflect')
                    for name,fn,native in [('Sato',sato,sato),('Frangi',e.frangi_dark,frangi)]:
                        native_opts = opts if name == 'Sato' else dict(opts,alpha=.5,beta=.5,gamma=None)
                        args = opts if name == 'Sato' else dict(sigmas=e.SCALES,mode='reflect')
                        black,white = fn(dark,**args),fn(bright,**args)
                        native_black,native_white = native(dark,**native_opts),native(bright,**native_opts)
                        msg = diagnostic(name,angle,width,black,white,dict(native_opts,gaussian=gaussian_profile))
                        print(msg)
                        print(diagnostic(name+' nativo',angle,width,native_black,native_white,native_opts))
                        assert np.isfinite(black).all() and np.isfinite(white).all(), msg
                        assert black[center] > white[center] and black[center] > 0, msg
                        np.testing.assert_allclose(black[center],native_black[center],rtol=2e-5,atol=1e-7)
                        if name == 'Sato':
                            np.testing.assert_array_equal(white,native_white)
        np.testing.assert_allclose(e.frangi_dark(constant/255),0,atol=1e-6)
    # With a zero minor eigenvalue the native penalty is one for either sign.
    # Put the strongest, wrong-sign curvature at a different scale.
    spectra = (np.array([[[0.,.2]],[[-2.,0.]]],np.float32),
               np.array([[[.5,0.]],[[0.,-3.]]],np.float32))
    with patch.object(e,'hessian_matrix',side_effect=lambda image,sigma,**kw: sigma), patch.object(
            e,'hessian_matrix_eigvals',side_effect=spectra):
        gated = e.frangi_dark(np.zeros((1,2),np.float32),sigmas=(1.5,3))
    np.testing.assert_allclose(gated,1-np.exp(-np.array([[.5,.2]])**2/2),rtol=1e-5)
    empty,threshold,positive = e.threshold_response(np.zeros(shape),.01)
    assert not empty.any() and threshold == .01 and positive is None
    sample = np.array([0,0,.01,.02,1.])
    mask,threshold,p995 = e.threshold_response(sample,.02)
    assert threshold == .25*p995 and np.array_equal(mask,[False,False,False,False,True])
    try:
        e.threshold_response(np.array([np.nan]),.01)
    except ValueError:
        pass
    else:
        raise AssertionError('nonfinite response accepted')


def integration_checks(e,real):
    from src import evaluation, experiment_catalog, parameter_sweep, segmentation
    configs = e.directional_configurations()
    assert len(configs) == len({config['id'] for config in configs}) == 10
    for folder,ident,config in [('E10.1','E10.1-B-02',configs[-2]),('E11','E11-A-01',configs[-1])]:
        path = Path('results/cracks4k/experiments')/folder/'configuration.json'
        if path.exists():
            stored = json.loads(path.read_text(encoding='utf-8'))
            assert config['parameters']['control_parameters'] == stored['parameters'][ident]
    shape = (150,205)
    yy,xx = np.indices(shape)
    gray = (140+xx//4+(yy%2)*2).astype(np.uint8)
    gray[48:62,:84] = gray[49:62,91:190] = 28
    curve = (85+9*np.sin(xx/20)).astype(int)
    gray[np.abs(yy-curve) <= 2] = 42
    gray[110:126,15:29] = 30
    rgb = np.repeat(gray[...,None],3,axis=2)
    truth = gray < 45
    thin = np.zeros(shape,bool)
    thin[15:18,10:185] = True
    thin[105:123,20:38] = True
    selected = e.structure(thin)
    assert np.all(selected[15:18,10:185]) and not selected[105:123,20:38].any()
    empty = np.zeros(shape,bool)
    assert not e.postprocess(empty,True)[0]['final'].any()
    support = np.ones((3,32),bool); seed = np.zeros_like(support); seed[1,0] = True
    reconstructed = e.reconstruct(seed,support,8,16)[0]
    assert reconstructed[1,16] and not reconstructed[:,17:].any()
    flat = np.repeat((100+(xx%2)*2).astype(np.uint8)[...,None],3,axis=2)
    assert not e.ImageEvidence(flat).local('niblack')[2].any()
    from src.aggressive_segmentation import candidates
    _,expected,_,_ = candidates(rgb,6,'permissive')
    evidence = e.ImageEvidence(rgb)
    evidence.support()
    assert np.array_equal(evidence.maps['global'],expected)
    saved = {}
    inspected = None
    for cfg in configs:
        p = cfg['parameters']
        def historical(image,method,parameters,diagnostics=False):
            assert p['group'] == 'CTRL' or 'reference' in p
            if p['group'] == 'CTRL':
                assert method == p['control_method'] and parameters == p['control_parameters']
                return truth.astype(np.uint8),{},parameters
            assert method == 'E11' and parameters == p['reference']
            return empty.astype(np.uint8)
        with patch.object(segmentation,'segment',side_effect=historical) as source:
            pred,stages,_ = e.segment_directional(rgb,p,True,winner_map=p['group']=='A')
            assert source.call_count == int(p['group']=='CTRL' or 'reference' in p)
        if p['group'] == 'CTRL':
            assert np.array_equal(pred,truth)
        counts = e.directional_metrics(stages,truth)
        data = stages.get('directional')
        if real and p['group'] == 'B':
            image = e.grayscale(rgb).astype(np.float32)/np.float32(255)
            expected = (e.sato(image,sigmas=e.SCALES,black_ridges=True,mode='reflect')
                        if p['algorithm'] == 'sato' else e.frangi_dark(image))
            np.testing.assert_array_equal(data['response'],expected,err_msg=cfg['id'])
        if p['group'] in ('A','B'):
            assert not np.any(data['seeds'] & ~data['support'])
            assert np.all(data['reconstructed'][data['seeds']])
            assert not np.any(data['reconstructed'] & ~data['support'])
            assert counts['seeds_pixels'] == counts['seeds_tp']+counts['seeds_fp']
            if p['group'] == 'A':
                assert sum(counts['directional_diagnostics']['orientations']) == counts['seeds_pixels']
        if p['group'] == 'D':
            assert np.array_equal(data['candidate'],(data['a'] & data['b']) |
                                  (data['a'] & data['c']) | (data['b'] & data['c']))
            assert data['votes'].dtype == np.uint8
            assert sum(counts[f'votes_{n}_pixels'] for n in range(4)) == truth.size
            if 'reference' in p:
                assert np.array_equal(pred,data['consensus_final'])
                inspected = dict(stages=stages,truth=truth,prediction=pred)
        ordinary = evaluation.calculate_evaluation_counts(truth.astype(np.uint8),pred)
        saved[cfg['id']] = [dict(id='synthetic',category='positive',counts=ordinary,
                                 metrics=evaluation.calculate_metrics(ordinary),**counts)]
    # Force complementary masks to verify consensus and recovery even with an empty historical reference.
    def individual(evidence,params):
        return {'final':selected if params['algorithm'] in ('directional','sato') else empty}
    with patch.object(e,'independent',side_effect=individual), patch.object(
            segmentation,'segment',return_value=empty.astype(np.uint8)):
        pred,stages,_ = e.segment_directional(rgb,configs[7]['parameters'],True)
        stats = e.directional_metrics(stages,truth)
        assert pred.any() and stats['empty_reference_recovered'] == 1
        assert stats['added_tp']+stats['added_fp'] == int(pred.sum())
    st = Mock()
    tree = ast.parse(Path('src/inspector_app.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_directional_diagnostics')
    ns = dict(np=np,st=st)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'inspector_app.py','exec'),ns)
    ns['_directional_diagnostics'](inspected)
    assert st.image.called and st.json.called
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'E13-synthetic'; folder.mkdir()
        parameter_sweep._checkpoint(folder,configs,saved,dict.fromkeys(saved,'synthetic'),
                                    'train',42,{},dict.fromkeys(saved,0))
        entries = experiment_catalog.catalog(Path(tmp))
        assert len(entries) == 10 and all(entry['family'] == 'E13' for entry in entries)
        report = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        assert report['E13-D-02']['directional']['skimage_version'] == e.skimage.__version__
        assert 'added_precision' in (folder/'comparison.csv').read_text(encoding='utf-8')


def main():
    for path in Path('src').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    real = all(importlib.util.find_spec(name) is not None for name in ('cv2','skimage'))
    with libraries(real) as e:
        filter_checks(e,real)
        integration_checks(e,real)
    print('PASS E13 with OpenCV and scikit-image.' if real else
          'PASS E13 with NumPy correlation and substitutes for OpenCV and scikit-image.')


if __name__ == '__main__':
    main()
