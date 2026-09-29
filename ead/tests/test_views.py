import numpy as np
import pytest
from PIL import Image

from ead.views import build_local_mean_negative, validate_view_record


@pytest.mark.parametrize('bbox', [(3, 2, 12, 8), (0, 0, 17, 9), (0, 0, 2, 3)])
def test_mask_preserves_outside(bbox, tmp_path):
    rng = np.random.default_rng(12)
    original = rng.integers(0, 255, (9, 17, 3), dtype=np.uint8)
    student = original.copy()
    student[2, 3] = [255, 0, 0]
    negative, meta = build_local_mean_negative(Image.fromarray(original), Image.fromarray(student), bbox)
    outside = np.ones((9, 17), dtype=bool)
    x1, y1, x2, y2 = bbox
    outside[y1:y2, x1:x2] = False
    assert np.array_equal(np.asarray(negative)[outside], student[outside])
    assert negative.size == (17, 9)
    negative.save(tmp_path / 'negative.png')
    assert np.array_equal(np.asarray(Image.open(tmp_path / 'negative.png')), np.asarray(negative))
    assert meta['outside_exact_match']


def test_synthetic_frame_preserved_natural_red_removed():
    original = np.full((20, 20, 3), 50, dtype=np.uint8)
    original[8, 8] = [255, 0, 0]
    student = original.copy()
    student[5, 5] = [255, 0, 0]
    image, meta = build_local_mean_negative(Image.fromarray(original), Image.fromarray(student), [5, 5, 15, 15])
    assert np.asarray(image)[5, 5].tolist() == [255, 0, 0]
    assert np.asarray(image)[8, 8].tolist() == [50, 50, 50]
    assert meta['red_frame_pixels_restored'] == 1


@pytest.mark.parametrize('bbox', [[0, 0, 0, 5], [-1, 0, 5, 5], [0, 0, 30, 5], [1, 2, 3]])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValueError):
        build_local_mean_negative(Image.new('RGB', (20, 20)), Image.new('RGB', (20, 20)), bbox)


def test_record_checks_identity_and_views(tmp_path):
    for name in ('original', 'student', 'crop'):
        Image.new('RGB', (20, 20)).save(tmp_path / f'{name}.png')
    row = {'sample_id': 'a', 'view_sample_id': 'b', 'original_image': 'original.png',
           'images': [{'path': 'student.png'}], 'bbox_images': [{'path': 'crop.png'}], 'bbox': [2, 2, 8, 8]}
    with pytest.raises(ValueError, match='identity'):
        validate_view_record(row, tmp_path)
    row['view_sample_id'] = 'a'
    result = validate_view_record(row, tmp_path)
    assert result['sample_id'] == 'a'
    assert result['images'][0]['path'] == str(tmp_path / 'student.png')
    row['original_image'] = 'missing.png'
    with pytest.raises(FileNotFoundError):
        validate_view_record(row, tmp_path)
