"""Build a deterministic, stratified 200-person Halpe26 validation subset."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from common import CONFIG, ROOT, find_halpe_annotation, sha256, write_json


BODY_NAMES = [
    "Nose", "LEye", "REye", "LEar", "REar", "LShoulder", "RShoulder",
    "LElbow", "RElbow", "LWrist", "RWrist", "LHip", "RHip", "LKnee",
    "RKnee", "LAnkle", "RAnkle", "Head", "Neck", "Hip", "LBigToe",
    "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel",
]


def stable_rank(annotation_id: int) -> str:
    return hashlib.sha256(f"{CONFIG['seed']}:{annotation_id}".encode()).hexdigest()


def body26(annotation: dict) -> list:
    values = annotation.get("keypoints", [])
    return values[:78] if len(values) >= 78 else []


def is_valid(annotation: dict) -> bool:
    points = body26(annotation)
    bbox = annotation.get("bbox", [])
    if len(points) != 78 or len(bbox) != 4:
        return False
    _, _, width, height = map(float, bbox)
    annotated = sum(points[index + 2] > 0 for index in range(0, 78, 3))
    return bool(
        annotation.get("iscrowd", 0) == 0
        and annotated >= int(CONFIG["minimum_annotated_body_keypoints"])
        and width >= float(CONFIG["minimum_bbox_side"])
        and height >= float(CONFIG["minimum_bbox_side"])
        and width * height >= float(CONFIG["minimum_bbox_area"])
    )


def stratum(annotation: dict, people_per_image: Counter) -> str:
    points = body26(annotation)
    annotated = sum(points[index + 2] > 0 for index in range(0, 78, 3))
    visible = sum(points[index + 2] >= 2 for index in range(0, 78, 3))
    area = float(annotation["bbox"][2]) * float(annotation["bbox"][3])
    crowd = "multi" if people_per_image[annotation["image_id"]] > 1 else "single"
    visibility = "occluded" if visible < 22 or annotated < 24 else "clear"
    size = "small" if area < 128 * 128 else ("medium" if area < 256 * 256 else "large")
    return f"{crowd}-{visibility}-{size}"


def round_robin(groups: dict[str, list], count: int) -> list:
    for values in groups.values():
        values.sort(key=lambda item: stable_rank(int(item["id"])))
    names = sorted(groups)
    selected = []
    cursor = 0
    while len(selected) < count and names:
        name = names[cursor % len(names)]
        if groups[name]:
            selected.append(groups[name].pop(0))
        else:
            names.remove(name)
            cursor -= 1
        cursor += 1
    if len(selected) != count:
        raise RuntimeError(f"Only {len(selected)} valid Halpe instances are available")
    return selected


def download_image(image: dict, destination: Path) -> None:
    target = destination / image["file_name"]
    if target.is_file() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = CONFIG["coco_val_image_base"].rstrip("/") + "/" + image["file_name"]
    request = urllib.request.Request(url, headers={"User-Agent": "halpe200-builder/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as output:
        shutil.copyfileobj(response, output)


def main() -> int:
    annotation_path = find_halpe_annotation(ROOT / "cache" / "halpe_val")
    source = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {int(item["id"]): item for item in source["images"]}
    valid = [item for item in source["annotations"] if is_valid(item)]
    people_per_image = Counter(int(item["image_id"]) for item in valid)
    groups = defaultdict(list)
    for item in valid:
        groups[stratum(item, people_per_image)].append(item)
    selected = round_robin(groups, int(CONFIG["sample_count"]))
    selected.sort(key=lambda item: int(item["id"]))
    selected_images = {int(item["image_id"]): images[int(item["image_id"])] for item in selected}

    output_root = ROOT / "data" / "halpe200"
    image_root = output_root / "images"
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_image, item, image_root) for item in selected_images.values()]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    compact_annotations = []
    selection = []
    for item in selected:
        compact = dict(item)
        compact["keypoints"] = body26(item)
        compact["num_keypoints"] = sum(
            compact["keypoints"][index + 2] > 0 for index in range(0, 78, 3)
        )
        compact_annotations.append(compact)
        selection.append({
            "annotation_id": int(item["id"]),
            "image_id": int(item["image_id"]),
            "file_name": images[int(item["image_id"])]["file_name"],
            "bbox": [float(value) for value in item["bbox"]],
            "stratum": stratum(item, people_per_image),
        })

    category = dict(source.get("categories", [{}])[0])
    category["keypoints"] = BODY_NAMES
    category["skeleton"] = []
    compact_dataset = {
        "info": source.get("info", {}),
        "licenses": source.get("licenses", []),
        "images": sorted(selected_images.values(), key=lambda item: int(item["id"])),
        "annotations": compact_annotations,
        "categories": [category],
    }
    annotation_output = output_root / "annotations_halpe26.json"
    selection_output = output_root / "selected_instances.json"
    write_json(annotation_output, compact_dataset)
    write_json(selection_output, {
        "dataset": CONFIG["dataset_name"], "seed": CONFIG["seed"],
        "sample_count": len(selection), "instances": selection,
    })
    image_manifest = [
        {"file_name": item["file_name"], "sha256": sha256(image_root / item["file_name"])}
        for item in sorted(selected_images.values(), key=lambda value: value["file_name"])
    ]
    manifest = {
        "source_annotation": str(annotation_path),
        "source_annotation_sha256": sha256(annotation_path),
        "selection_sha256": sha256(selection_output),
        "annotation_sha256": sha256(annotation_output),
        "instances": len(selection),
        "unique_images": len(selected_images),
        "strata": dict(sorted(Counter(item["stratum"] for item in selection).items())),
        "images": image_manifest,
    }
    write_json(output_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
