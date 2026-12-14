#!/usr/bin/env python3
"""Export dual-platform (rk3588 + rk3576) RKNN models and deterministic RGB inputs."""

import hashlib
import json
import os
import shutil
import sys
import urllib.request

import cv2
from rknn.api import RKNN

ASSETS_ROOT = os.environ.get("OS03_NPU_ASSETS_ROOT", "./npu-assets")
MODELS_DIR = os.environ.get("OS03_MODELS_DIR", "./models")
RKNN_SDK_DIR = os.environ.get("OS03_RKNN_SDK_DIR", "./rknn-sdk")

YOLOV5_ONNX = os.path.join(MODELS_DIR, "yolov5s_relu.onnx")
BUS_JPG_CANDIDATES = [
    os.path.join(ASSETS_ROOT, "bus.jpg"),
    os.path.join(MODELS_DIR, "bus.jpg"),
]
SHUTTLE_JPG = os.path.join(MODELS_DIR, "space_shuttle_224.jpg")
CAL_URL = "https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/yolov5/model/bus.jpg"

RESNET18_SRC = {
    "rk3588": os.path.join(RKNN_SDK_DIR, "rknn-toolkit-lite2/examples/resnet18/resnet18_for_rk3588.rknn"),
    "rk3576": os.path.join(RKNN_SDK_DIR, "rknn-toolkit-lite2/examples/resnet18/resnet18_for_rk3576.rknn"),
}

MOBILENET_SRC = {
    "rk3588": os.path.join(RKNN_SDK_DIR, "rknpu2/examples/rknn_api_demo/model/RK3588/mobilenet_v1.rknn"),
    "rk3576": os.path.join(RKNN_SDK_DIR, "rknpu2/examples/rknn_api_demo/model/RK3576/mobilenet_v1.rknn"),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_or_fetch_bus_jpg() -> str:
    for p in BUS_JPG_CANDIDATES:
        if os.path.exists(p) and os.path.getsize(p) > 10_000:
            return p
    dst = BUS_JPG_CANDIDATES[0]
    urllib.request.urlretrieve(CAL_URL, dst)
    return dst


def export_yolov5s(target_platform: str, out_path: str, dataset_txt: str) -> None:
    rknn = RKNN(verbose=False)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=target_platform,
            quant_img_RGB2BGR=True,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config failed for {target_platform}: {ret}")
        ret = rknn.load_onnx(model=YOLOV5_ONNX)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed for {target_platform}: {ret}")
        ret = rknn.build(do_quantization=True, dataset=dataset_txt)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed for {target_platform}: {ret}")
        ret = rknn.export_rknn(out_path)
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed for {target_platform}: {ret}")
    finally:
        rknn.release()


def export_raw_rgb(img_path: str, width: int, height: int, out_path: str) -> int:
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to read image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    raw = resized.astype("uint8").tobytes()
    expected = width * height * 3
    if len(raw) != expected:
        raise RuntimeError(f"unexpected tensor byte length {len(raw)} != {expected}")
    with open(out_path, "wb") as f:
        f.write(raw)
    return expected


def main() -> int:
    for sub in ("rk3588", "rk3576", "inputs"):
        os.makedirs(os.path.join(ASSETS_ROOT, sub), exist_ok=True)

    bus_jpg = find_or_fetch_bus_jpg()
    dataset_txt = os.path.join(ASSETS_ROOT, "dataset.txt")
    with open(dataset_txt, "w", encoding="utf-8") as f:
        f.write(bus_jpg + "\n")

    records = []

    for plat in ("rk3588", "rk3576"):
        yolo_out = os.path.join(ASSETS_ROOT, plat, f"yolov5s_relu_{plat}.rknn")
        print(f"[export] yolov5s_relu ({plat}) -> {yolo_out}")
        export_yolov5s(plat, yolo_out, dataset_txt)
        records.append(("model", plat, "yolov5s_relu", yolo_out))

        res_out = os.path.join(ASSETS_ROOT, plat, f"resnet18_{plat}.rknn")
        shutil.copy2(RESNET18_SRC[plat], res_out)
        records.append(("model", plat, "resnet18", res_out))

        mob_out = os.path.join(ASSETS_ROOT, plat, f"mobilenet_v1_{plat}.rknn")
        shutil.copy2(MOBILENET_SRC[plat], mob_out)
        records.append(("model", plat, "mobilenet_v1", mob_out))

    bus_bin = os.path.join(ASSETS_ROOT, "inputs", "bus_640x640_rgb.bin")
    export_raw_rgb(bus_jpg, 640, 640, bus_bin)
    records.append(("input", "common", "bus_640x640_rgb", bus_bin))

    shuttle_bin = os.path.join(ASSETS_ROOT, "inputs", "space_shuttle_224x224_rgb.bin")
    export_raw_rgb(SHUTTLE_JPG, 224, 224, shuttle_bin)
    records.append(("input", "common", "space_shuttle_224x224_rgb", shuttle_bin))

    manifest = {"assets": []}
    for kind, plat, name, path in records:
        size = os.path.getsize(path)
        if size <= 0:
            raise RuntimeError(f"empty asset: {path}")
        entry = {
            "kind": kind,
            "platform": plat,
            "name": name,
            "path": path,
            "size_bytes": size,
            "sha256": sha256_file(path),
        }
        manifest["assets"].append(entry)
        print(f"  {kind:5s} {plat:6s} {name:24s} {size:10d} B  sha256={entry['sha256'][:12]}")

    manifest_path = os.path.join(ASSETS_ROOT, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[done] wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
