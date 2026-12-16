"""별도 렌더러나 이미지 없이 재현하는 합성 조명 실험."""

import numpy as np

from .core import smooth


def fixture(size=128):
    y, x = (np.indices((size, size)) + .5) / size * 2 - 1
    skin = (x/.79)**2 + (y/.94)**2 < 1
    skin &= ((abs(x)-.34)/.18)**2 + ((y-.02)/.115)**2 > 1
    base = np.zeros((size, size, 4), dtype=np.float32)
    for c, sign in enumerate((1, -1)):
        base[..., c] = (63 + sign*38*x + y*6)/187.5
    base[..., 2] = .1
    base[..., 3] = .3
    target = base.copy()
    for c, sign in enumerate((1, -1)):
        target[..., c] += (8 + 5*sign*x - 6*y*y)/187.5
    target[..., 3] = .64

    def renderer(texture):
        def read(angle):
            threshold = texture[..., int(angle < 0)] * 187.5
            shade = smooth(.5 + (abs(angle)-threshold)/20)
            value = 224 * (1 - shade * (.10 + .0625*texture[..., 3]))
            return np.stack([value, value*.89, value*.82, skin*255], -1).round().astype('uint8')
        return read

    quad = np.array([[[0, 0], [size, 0], [size, size]],
                     [[size, size], [0, size], [0, 0]]], dtype=np.float32)
    return renderer(target), renderer, base, np.stack([quad, quad])
