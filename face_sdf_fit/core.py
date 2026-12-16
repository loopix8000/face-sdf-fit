"""방향별 조명 응답을 측정하고 얼굴 SDF 맵 보정량을 구한다."""

import numpy as np
from PIL import Image, ImageFilter

from .geometry import landmarks, register, sample

TRAIN = tuple(range(0, 145, 4))
CHECK = (30, 45, 55, 62, 70, 74, 78, 81, 83, 85, 87, 90, 95, 105)
DIRECTIONS = (1, -1)


def blur(a, radius):
    # 상자 필터를 세 번 적용해 가우스 필터를 근사한다.
    r = max(1, round(radius))
    for _ in range(3):
        for axis in (1, 0):
            a = np.swapaxes(a, 0, axis)
            padded = np.pad(a, ((r+1, r), (0, 0)), mode="edge")
            c = np.cumsum(padded, axis=0, dtype=np.float64)
            a = np.swapaxes((c[2*r+1:] - c[:-2*r-1])/(2*r+1), 0, axis)
    return a.astype(np.float32)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def weighted(values, weight, radius):
    den = blur(weight, radius)
    return blur(values*weight, radius) / np.maximum(.001, den) * smooth(den/.4)


def midpoint(cube):
    """4도 간격 응답에서 마지막 세 표본 평균의 절반을 처음 넘는 각도를 구한다."""
    amplitude = cube[-3:].mean(0)
    mono = np.maximum.accumulate(cube, axis=0)
    j = (mono < amplitude*.5).sum(0).clip(1, len(cube)-1)
    low = np.take_along_axis(mono, (j-1)[None], axis=0)[0]
    high = np.take_along_axis(mono, j[None], axis=0)[0]
    frac = np.clip((amplitude*.5-low)/np.maximum(high-low, .001), 0, 1)
    return (j-1+frac)*4, amplitude


def frame(reader, angle, shape=None):
    im = np.asarray(reader(angle))
    if im.ndim != 3 or im.shape[2] != 4 or im.dtype != np.uint8:
        raise ValueError(f"{angle}° 입력에 uint8 RGBA가 필요합니다.")
    if shape is not None and im.shape[:2] != shape:
        raise ValueError(f"{angle}° 입력 해상도가 다릅니다.")
    return im


def luma(im):
    return im[..., :3] @ np.array([.2126, .7152, .0722], dtype=np.float32)


def suggest(current, reference, confidence, iteration):
    """각도 이동량과 그늘 깊이 잔차를 별도로 추정한다."""
    pa = np.median(current[-3:], axis=0)
    pb = np.median(reference[-3:], axis=0)
    weight = confidence * (pa > 2.4) * (pb > 2.4)
    full = (current[1:] > pa*.90) & (reference[1:] > pb*.90)
    count = full.sum(0)
    depth = ((reference[1:]-current[1:])*full).sum(0) / np.maximum(count, 1)
    depth_weight = weight * smooth(count/6)

    v = np.clip(current / np.maximum(pa, 2.2), 0, 1)
    r = np.clip(reference / np.maximum(pb, 2.2), 0, 1)
    slope = np.maximum(0, (v[2:]-v[:-2])/8)
    dt = ((v-r)[1:-1]*slope).sum(0) / (np.square(slope).sum(0)+.002)
    area = np.clip((v-r).sum(0)*4, -20, 20)
    delta = np.clip(.63*dt + .37*area, -11, 11)
    # 그림자가 들어왔다 다시 빠지는 화소는 전환각 추정에서 제외한다.
    monotone = (np.maximum.accumulate(v, axis=0)-v).max(0) < .25
    angle = weighted(delta, weight*monotone, 2 if iteration == 1 else 1)
    return angle, np.clip(depth, -4, 4), depth_weight


class Analysis:
    """reader(부호가 있는 광원각)에서 피부 RGBA를 읽는다."""

    def __init__(self, reference, target):
        ref, cur = frame(reference, 0), frame(target, 0)
        if ref.shape != cur.shape:
            raise ValueError("두 정면 이미지의 해상도가 다릅니다.")
        self.shape = cur.shape[:2]
        skin, ref_skin = cur[..., 3] > 250, ref[..., 3] > 250
        points, eyes = landmarks(skin)
        self.xy = register(points, landmarks(ref_skin)[0], self.shape)
        common = skin & (sample(ref_skin.astype('f'), *self.xy) > .995)
        valid = Image.fromarray(common.astype('uint8')).filter(ImageFilter.MinFilter(7))
        self.valid = np.asarray(valid) > 0
        self.eyes = {}
        y, x = np.indices(self.shape)
        for sign, (cx, cy, w, h) in zip((-1, 1), eyes):
            inside = ((x-cx)/(1.5*w))**2 + ((y-cy+.65*h)/(2.16*h))**2 < 1
            self.eyes[sign] = inside & self.valid
            if not self.eyes[sign].any():
                raise ValueError("두 얼굴의 눈 주위에서 겹치는 피부를 찾지 못했습니다.")
        self.reference, self.target = reference, target
        self.front = luma(cur), sample(luma(ref), *self.xy)

    def response(self, angle):
        if angle == 0:
            return np.zeros((2, *self.shape), dtype=np.float32)
        a = luma(frame(self.target, angle, self.shape))
        b = sample(luma(frame(self.reference, angle, self.shape)), *self.xy)
        return np.stack([100*(base-now)/np.maximum(base, 50)
                         for base, now in zip(self.front, (a, b))])

    def measure(self, iteration=1, degrees_per_unit=187.5, depth_per_unit=6.25):
        """출력은 학습 지표와 화면 공간에서 계산한 RGBA 보정량이다."""
        if iteration < 1 or not np.isfinite(degrees_per_unit) or degrees_per_unit <= 0:
            raise ValueError("반복 횟수와 각도 배율은 양수여야 합니다.")
        if not np.isfinite(depth_per_unit) or depth_per_unit < 0:
            raise ValueError("깊이 배율은 0 이상이어야 합니다.")
        valid = self.valid
        confidence = valid * smooth((self.front[0]-80)/65) * smooth((self.front[1]-80)/65)
        gain = (.92, .83, .68, .53, .44, .38, .34)[min(6, iteration-1)]
        delta = np.zeros((*self.shape, 4), dtype=np.float32)
        numerator = np.zeros(self.shape)
        denominator = np.zeros(self.shape)
        losses, angles = [], []
        for channel, sign in enumerate(DIRECTIONS):
            stack = np.stack([self.response(sign*d) for d in TRAIN])
            cur, ref = stack[:, 0], stack[:, 1]
            err = np.abs(cur-ref).mean(0)
            t, ta = midpoint(cur)
            g, ga = midpoint(ref)
            for mask in (valid, self.eyes[sign]):
                losses.append(float(err[mask].mean()))
                ok = mask & (ta > 2.5) & (ga > 2.5)
                angles.append(float(abs(t-g)[ok].mean()) if ok.any() else None)
            shift, depth, weight = suggest(cur, ref, confidence, iteration)
            shift *= smooth(blur(valid.astype('f'), 1)/.7)
            delta[..., channel] = shift * gain/degrees_per_unit
            numerator += weight*depth
            denominator += weight
            del cur, ref, stack
        if depth_per_unit:
            depth = weighted(numerator/np.maximum(denominator, .01),
                             np.minimum(denominator, 1), 3 if iteration == 1 else 2)
            delta[..., 3] = depth*smooth(blur(valid.astype('f'), 2)/.7)*gain/depth_per_unit
        metrics = dict(train_pp=np.mean(np.reshape(losses, (2, 2)), axis=0).tolist(),
                       midpoint_deg=angles, skin_pixels=int(valid.sum()))
        return metrics, delta

    def validate(self):
        """독립된 28개 조명에서 차이를 측정한다."""
        rows = []
        for sign in DIRECTIONS:
            for d in CHECK:
                cur, ref = self.response(sign*d)
                error = np.abs(cur-ref)
                rows.append([sign*d, float(error[self.valid].mean()),
                             float(error[self.eyes[sign]].mean())])
        return dict(validation_pp=np.mean(rows, axis=0)[1:].tolist(), angles=rows)
