"""Tests for the figures of ``geoai.object_detect``."""

import json
from unittest.mock import patch

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")

from geoai import object_detect

DETECTIONS = [{"box": [2, 2, 10, 10], "label": 1, "score": 0.9}]


@pytest.fixture
def image_paths(tmp_path):
    """Write three small images and return their paths."""
    paths = []
    for i in range(3):
        path = tmp_path / f"image_{i}.png"
        Image.fromarray(np.full((16, 16, 3), 80 * i, dtype=np.uint8)).save(path)
        paths.append(str(path))
    return paths


def test_visualize_multiclass_detections(image_paths, tmp_path):
    output_path = tmp_path / "figure.png"
    object_detect.visualize_multiclass_detections(
        image_paths[0], DETECTIONS, output_path=str(output_path)
    )
    assert output_path.exists()


@pytest.mark.parametrize("n_images", [1, 3])
def test_visualize_coco_annotations(image_paths, tmp_path, n_images):
    coco = {
        "images": [
            {"id": i, "file_name": f"image_{i}.png"} for i in range(len(image_paths))
        ],
        "annotations": [{"image_id": 0, "category_id": 1, "bbox": [2, 2, 8, 8]}],
        "categories": [{"id": 1, "name": "ship"}],
    }
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(json.dumps(coco))
    output_path = tmp_path / "figure.png"
    object_detect.visualize_coco_annotations(
        str(annotations_path),
        str(tmp_path),
        num_samples=n_images,
        output_path=str(output_path),
    )
    assert output_path.exists()


@pytest.mark.parametrize("n_images", [1, 3])
def test_batch_multiclass_detection_figure(image_paths, tmp_path, n_images):
    output_path = tmp_path / "figure.png"
    result = ("detection.tif", 0.1, DETECTIONS)
    with patch.object(object_detect, "multiclass_detection", return_value=result):
        results = object_detect.batch_multiclass_detection(
            image_paths[:n_images],
            output_dir=str(tmp_path / "out"),
            model=object(),
            output_path=str(output_path),
        )
    assert results == [result] * n_images
    assert output_path.exists()
