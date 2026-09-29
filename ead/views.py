"""Local-mean counterfactuals. Coordinates are integer, half-open xyxy pixels."""
from pathlib import Path

import numpy as np
from PIL import Image


def validate_bbox(bbox, width, height):
    if len(bbox) != 4:
        raise ValueError('bbox must contain four coordinates')
    x1, y1, x2, y2 = map(int, bbox)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f'invalid bbox {bbox} for {(width, height)}')
    return x1, y1, x2, y2


def build_local_mean_negative(original, student, bbox):
    original = np.asarray(original.convert('RGB'), dtype=np.uint8)
    student = np.asarray(student.convert('RGB'), dtype=np.uint8)
    if original.shape != student.shape:
        raise ValueError('original and student image sizes differ')
    height, width = original.shape[:2]
    x1, y1, x2, y2 = validate_bbox(bbox, width, height)
    margin = max(8, int(round(.2 * min(x2 - x1, y2 - y1))))
    ex1, ey1 = max(0, x1 - margin), max(0, y1 - margin)
    ex2, ey2 = min(width, x2 + margin), min(height, y2 + margin)
    ring = np.zeros((height, width), dtype=bool)
    ring[ey1:ey2, ex1:ex2] = True
    ring[y1:y2, x1:x2] = False
    donor = original[ring]
    fallback = donor.size == 0
    if fallback:
        donor = original.reshape(-1, 3)
    fill = np.rint(donor.astype(np.float64).mean(axis=0)).clip(0, 255).astype(np.uint8)
    diff = np.max(np.abs(student.astype(np.int16) - original.astype(np.int16)), axis=-1)
    frame = ((student[..., 0] >= 160)
             & (student[..., 0].astype(np.int16) - student[..., 1].astype(np.int16) >= 60)
             & (student[..., 0].astype(np.int16) - student[..., 2].astype(np.int16) >= 60)
             & (diff >= 40))
    inside = np.zeros((height, width), dtype=bool)
    inside[y1:y2, x1:x2] = True
    frame &= inside
    negative = student.copy()
    negative[y1:y2, x1:x2] = fill
    negative[frame] = student[frame]
    return Image.fromarray(negative), {
        'bbox': [x1, y1, x2, y2], 'image_size': [width, height], 'margin': margin,
        'donor_ring_bounds': [ex1, ey1, ex2, ey2], 'donor_pixel_count': len(donor),
        'donor_fallback_full_image': fallback, 'fill_rgb': fill.tolist(),
        'red_frame_pixels_restored': int(frame.sum()),
        'filled_pixel_count': int(inside.sum() - frame.sum()),
        'outside_exact_match': bool(np.array_equal(negative[~inside], student[~inside])),
    }


def validate_view_record(record, data_root):
    """Resolve explicit source records; never guess an original image from a red-box view."""
    result = dict(record)
    if record.get('sample_id') is None or str(record['sample_id']).strip() == '':
        raise ValueError('sample_id is required')
    if str(record.get('view_sample_id', record['sample_id'])) != str(record['sample_id']):
        raise ValueError('view/sample identity mismatch')
    root = Path(data_root).resolve()

    def resolve(value):
        path = Path(value)
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as img:
            img.verify()
        return str(path)

    result['original_image'] = resolve(record['original_image'])
    for key in ('images', 'bbox_images'):
        entries = list(record[key])
        if len(entries) != 1 or 'path' not in entries[0]:
            raise ValueError(f'{key} must contain exactly one path image')
        result[key] = [{'path': resolve(entries[0]['path'])}]
    with Image.open(result['images'][0]['path']) as student, Image.open(result['original_image']) as original:
        if student.size != original.size:
            raise ValueError('original and student image sizes differ')
        result['bbox'] = list(validate_bbox(record['bbox'], *student.size))
    return result


def verify_processor_grid(processor, student, negative):
    """Optional real-processor check; image size equality alone is not a runtime test."""
    grid_a = processor.image_processor(images=[student], return_tensors='pt')['image_grid_thw']
    grid_b = processor.image_processor(images=[negative], return_tensors='pt')['image_grid_thw']
    if not grid_a.equal(grid_b):
        raise ValueError('Student/masked visual patch grids differ')
    return grid_a.tolist()
