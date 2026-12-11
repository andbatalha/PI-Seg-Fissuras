"""Manual check with actual OpenCV, without accessing the dataset.
Run from repository root: python -m tools.verify_area_filter
"""
import cv2
import numpy as np
from src.preprocessing import filter_components


def reference(mask, min_area=1, min_axis_ratio=None, connectivity=8):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    result = np.zeros(mask.shape, dtype=np.uint8)
    kept = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        ys, xs = np.nonzero(labels == label)
        if len(xs) < 2:
            ratio = float('inf')
        else:
            covariance = np.cov(np.column_stack((xs, ys)), rowvar=False)
            eigenvalues = np.linalg.eigvalsh(covariance)
            ratio = float(np.sqrt(max(eigenvalues[-1], 0) / max(eigenvalues[0], 1e-12)))
        if area >= int(min_area) and (min_axis_ratio is None or ratio >= float(min_axis_ratio)):
            result[labels == label] = 1
            kept.append({'label': label, 'area': area, 'axis_ratio': ratio})
    return result, kept


def main():
    rng = np.random.default_rng(42)
    masks = [np.zeros((32,32),dtype=np.uint8), np.ones((32,32),dtype=np.uint8),
             np.eye(32,dtype=np.uint8), np.array([[1]],dtype=np.uint8),
             np.array([[0]],dtype=np.uint8)]
    for area in (261,262,263):
        mask=np.zeros((32,32),dtype=np.uint8); mask.flat[:area]=1; masks.append(mask)
    masks.extend((rng.random((48,64)) < fraction).astype(np.uint8)
                 for fraction in (0.02,0.2,0.5,0.9) for _ in range(4))
    checks=0
    for mask in masks:
        for connectivity in (4,8):
            for minimum in (0,1,2,262,263,4096):
                for axis_ratio in (None,3):
                    old, old_kept=reference(mask,minimum,axis_ratio,connectivity)
                    new, new_kept=filter_components(mask,minimum,axis_ratio,connectivity)
                    assert old.dtype==new.dtype==np.uint8 and old.shape==new.shape
                    np.testing.assert_array_equal(old,new)
                    assert old_kept==new_kept, (old_kept,new_kept)
                    checks+=1
    print(f'OK: {checks} equivalências pixel a pixel e metadados; OpenCV {cv2.__version__}.')


if __name__ == '__main__':
    main()
