"""정면 조명 스윕을 분석하는 명령행 도구."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import Analysis, fit, project
from .demo import fixture


def directory(path):
    def read(angle):
        with Image.open(path / f"{angle}.png") as im:
            if "A" not in im.getbands():
                raise ValueError(f"{angle}.png에 알파 채널이 없습니다.")
            return np.array(im.convert("RGBA"))
    return read


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    demo = commands.add_parser("demo", help="합성 얼굴로 반복 보정")
    demo.add_argument("output", type=Path)
    run = commands.add_parser("analyze", help="두 렌더 폴더를 비교하고 보정량 계산")
    for key in ("reference", "target", "output"):
        run.add_argument(key, type=Path)
    run.add_argument("--iteration", type=int, default=1)
    run.add_argument("--atlas", type=Path)
    run.add_argument("--triangles", type=Path)
    run.add_argument("--scale", type=float, default=1.)
    run.add_argument("--degrees-per-unit", type=float, default=187.5)
    run.add_argument("--depth-per-unit", type=float, default=6.25)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("기존 결과를 보호하려면 새 출력 폴더를 지정하세요.")
    try:
        if args.mode == "demo":
            best, report = fit(*fixture())
            outputs = {"best": best}
        else:
            if bool(args.atlas) != bool(args.triangles):
                cli.error("--atlas와 --triangles는 함께 지정하세요.")
            analysis = Analysis(directory(args.reference), directory(args.target))
            report, delta = analysis.measure(args.iteration, args.degrees_per_unit,
                                             args.depth_per_unit)
            report.update(analysis.validate())
            outputs = {"delta": delta, "valid": analysis.valid}
            if args.atlas:
                outputs["candidate"] = project(np.load(args.atlas, allow_pickle=False), delta,
                                               np.load(args.triangles, allow_pickle=False), args.scale)
        args.output.mkdir(parents=True)
        for key, value in outputs.items():
            np.save(args.output / (key+".npy"), value, allow_pickle=False)
        data = json.dumps(report, indent=2, allow_nan=False)
        (args.output / "metrics.json").write_text(data+"\n", encoding="utf-8")
        print("결과 폴더", args.output)
        if args.mode == "demo":
            print("선택한 단계", report["chosen"])
            print("보정 전 검증 오차", report["before"]["validation_pp"])
            report = report["after"]
        print("검증 오차 (%p) · 얼굴, 눈 주위", report["validation_pp"])
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
