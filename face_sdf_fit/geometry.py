"""피부 마스크 정렬과 삼각형 기반 UV 역투영."""

import numpy as np


def sample(image, x, y):
    """정수 좌표를 화소 중심으로 보고 경계에서는 가장 가까운 값을 쓴다."""
    x = np.clip(x, 0, image.shape[1] - 1)
    y = np.clip(y, 0, image.shape[0] - 1)
    i, j = x.astype(int), y.astype(int)
    u, v = np.minimum(i + 1, image.shape[1] - 1), np.minimum(j + 1, image.shape[0] - 1)
    p, q = x - i, y - j
    if image.ndim == 3:
        p, q = p[..., None], q[..., None]
    top = image[j, i] * (1 - p) + image[j, u] * p
    bottom = image[v, i] * (1 - p) + image[v, u] * p
    return (top * (1 - q) + bottom * q).astype(np.float32)


def landmarks(mask):
    """두 눈의 구멍과 얼굴 외곽에서 대응점을 찾는다."""
    yy, xx = np.where(mask)
    if not len(xx):
        raise ValueError("피부 마스크가 비어 있습니다.")
    top, bottom = yy.min(), yy.max()
    cx, width = (xx.min() + xx.max()) / 2, xx.max() - xx.min()
    points, eyes = [], []
    for side in (-1, 1):
        rows = []
        for y in range(top + int(.35 * (bottom-top)), top + int(.7 * (bottom-top))):
            edges = np.flatnonzero(np.diff(np.pad(mask[y], 1))) - .5
            if len(edges) < 6:
                continue
            left, right = edges[1:3] if side < 0 else edges[-3:-1]
            if right-left > .024*width and side*((left+right)/2-cx) > .08*width:
                rows.append((left, right, y))
        if len(rows) < 5:
            raise ValueError("두 눈 구멍이 보이도록 피부만 RGBA로 렌더하세요.")
        left, right, ys = np.array(rows).T
        eyes.append(((left.min()+right.max())/2, (ys.min()+ys.max())/2,
                     (right.max()-left.min())/2, (ys.max()-ys.min())/2))
        for q in (.05, .21, .5, .78, .95):
            a, b, y = rows[round(q * (len(rows)-1))]
            points.extend([(a, y), (b, y)])
    eye_y = np.mean(eyes, axis=0)[1]
    scale = mask.shape[0] / 648
    for y in np.r_[np.linspace(top+4*scale, eye_y, 8),
                   np.linspace(eye_y+21*scale, bottom-6*scale, 9)]:
        row = np.flatnonzero(mask[round(y)])
        if not row.size:
            raise ValueError("얼굴 외곽이 끊어져 있습니다.")
        points.extend([(row[0], y), (row[-1], y)])
    points.extend([(cx, top), (cx, bottom), (cx, eye_y)])
    return np.array(points), np.array(eyes)


def register(src, dst, shape):
    """얇은 판 스플라인으로 작업 화면의 각 점을 참조 좌표에 대응시킨다."""
    def kernel(d):
        return d * np.log(np.maximum(1e-10, d))

    scale = 300 * shape[0] / 648
    a = src / scale
    dist = ((a[:, None] - a[None, :])**2).sum(2)
    z = np.c_[np.ones(len(a)), a]
    matrix = np.block([[kernel(dist) + np.eye(len(a))*.0008, z],
                       [z.T, np.zeros((3, 3))]])
    coeff = np.linalg.solve(matrix, np.vstack([dst-src, np.zeros((3, 2))]))
    y, x = np.indices(shape, dtype=np.float32)
    u, v = x/scale, y/scale
    result = np.stack([x, y], -1) + coeff[-3]
    result += u[..., None]*coeff[-2] + v[..., None]*coeff[-1]
    for (px, py), delta in zip(a, coeff):
        result += kernel((px-u)**2 + (py-v)**2)[..., None] * delta
    return result.astype(np.float32).transpose(2, 0, 1)


def project(atlas, correction, triangles, scale=1.0):
    """화면 보정량을 UV 텍셀 중심에 보간한다. 모든 입력은 왼쪽 위가 원점이다."""
    atlas, correction, triangles = map(np.asarray, (atlas, correction, triangles))
    if atlas.ndim != 3 or atlas.shape[2] != 4 or atlas.dtype.kind != 'f':
        raise ValueError("맵은 실수형 H×W×4 배열이어야 합니다.")
    if correction.ndim != 3 or correction.shape[2] != 4 or scale <= 0:
        raise ValueError("보정량은 H×W×4, 화면 배율은 양수여야 합니다.")
    if triangles.ndim != 4 or triangles.shape[0] != 2 or triangles.shape[2:] != (3, 2):
        raise ValueError("삼각형은 (2, N, 3, 2) 배열이어야 합니다.")
    if not all(np.isfinite(x).all() for x in (atlas, correction, triangles, scale)):
        raise ValueError("입력에 유한하지 않은 값이 있습니다.")
    result = atlas.copy()
    height, width = atlas.shape[:2]
    covered = False
    for screen, uv in zip(*triangles):
        a, b, c = uv
        u, v = b-a, c-a
        det = u[0]*v[1] - u[1]*v[0]
        if abs(det) < 1e-6:
            continue
        i, j = np.maximum(0, np.floor(uv.min(0)).astype(int))
        k, l = np.minimum([width, height], np.ceil(uv.max(0)).astype(int))
        if i >= k or j >= l:
            continue
        x, y = np.arange(i, k)[None, :] + .5-a[0], np.arange(j, l)[:, None] + .5-a[1]
        p, q = (x*v[1]-y*v[0])/det, (y*u[0]-x*u[1])/det
        inside = (p >= -1e-6) & (q >= -1e-6) & (p+q <= 1.000001)
        yy, xx = np.where(inside)
        xy = (screen[0] + p[inside, None]*(screen[1]-screen[0])
              + q[inside, None]*(screen[2]-screen[0])) * scale - .5
        ok = ((xy >= -1e-5) & (xy <= np.array(correction.shape[1::-1])-1+1e-5)).all(1)
        if not ok.any():
            continue
        covered = True
        idx = yy[ok]+j, xx[ok]+i
        change = sample(correction, *xy[ok].T)
        # 공통 모서리에서는 원본에 한 번만 더한다. B 채널은 보존한다.
        pixels = atlas[idx].copy()
        pixels[:, :2] += change[:, :2]
        pixels[:, 3] = np.clip(pixels[:, 3]+change[:, 3], 0, 1)
        result[idx] = pixels
    if not covered:
        raise ValueError("화면과 겹치는 UV 텍셀이 없습니다.")
    return result
