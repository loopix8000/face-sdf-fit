"""툰 얼굴 그림자의 방향별 응답 분석."""

from .core import Analysis, CHECK, TRAIN
from .geometry import project


def fit(reference, render, atlas, triangles, *, steps=5, scale=1.0,
        degrees_per_unit=187.5, depth_per_unit=6.25):
    """render(맵)이 각도별 이미지를 읽는 함수를 돌려주는 반복 보정 루프."""
    if steps < 1:
        raise ValueError("steps는 1 이상이어야 합니다.")
    history = []
    current = best = atlas
    chosen = 0
    for i in range(steps+1):
        analysis = Analysis(reference, render(current))
        scores, change = analysis.measure(i+1, degrees_per_unit, depth_per_unit)
        history.append(scores)
        prev, now = history[chosen]['train_pp'], scores['train_pp']
        if i <= 2:
            if sum(now) < sum(prev):
                best, chosen = current, i
        elif now[0] < prev[0] and now[1] <= prev[1]:
            best, chosen = current, i
        if i == steps or (i >= 2 and chosen != i):
            break
        if i >= 3 and prev[0]-now[0] < .004 and prev[1]-now[1] < .008:
            break
        current = project(current, change, triangles, scale)
    # 선택이 끝난 뒤에만 검증 광원을 읽는다.
    before = Analysis(reference, render(atlas)).validate()
    after = Analysis(reference, render(best)).validate()
    return best, dict(history=history, chosen=chosen, before=before, after=after)


__all__ = ['Analysis', 'TRAIN', 'CHECK', 'project', 'fit']
