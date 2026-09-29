"""File names match the upstream eval/prepare_data.py output."""
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

from .answer_protocol import grade_answer, resolve_task

FILES = {
    'vstar': 'vstar.json', 'zoombench': 'zoombench.json',
    'hrbench-4k': 'hr_bench_4k.json', 'hrbench-8k': 'hr_bench_8k.json',
    'mme-realworld-en': 'MME_RealWorld.json', 'mme-realworld-cn': 'MME_RealWorld_CN.json',
    'mmvp': 'mmvp.json', 'cv-bench': 'cv_bench.json', 'mmstar': 'mmstar.json', 'pope': 'POPE.json',
}
FINE = tuple(FILES)[:6]
HOLDOUT = tuple(FILES)[6:]


def engineering_subset(rows, benchmark, limit):
    if not limit:
        return rows
    if benchmark != 'cv-bench':
        return rows[:limit]
    if limit < 2:
        raise ValueError('CV-Bench engineering subset needs at least 2 rows for 2D/3D coverage')
    groups = [[row for row in rows if row.get('type') == kind] for kind in ('2D', '3D')]
    if not all(groups) or sum(map(len, groups)) != len(rows):
        raise ValueError('CV-Bench requires valid 2D and 3D categories')
    return [row for pair in zip_longest(*groups) for row in pair if row is not None][:limit]


def uid(row, benchmark):
    for key in ('sample_uid', 'uid', 'index', 'question_id', 'id'):
        if row.get(key) is not None and str(row[key]) != '':
            return f'{benchmark}:{key}:{row[key]}'
    raw = json.dumps({'benchmark': benchmark, 'images': row.get('images'), 'query': row.get('query')},
                     ensure_ascii=False, sort_keys=True)
    return 'sha1:' + hashlib.sha1(raw.encode()).hexdigest()


def load_benchmark(data_root, benchmark):
    root = Path(data_root).resolve()
    rows = json.loads((root / FILES[benchmark]).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('benchmark must be a nonempty JSON array')
    result, seen = [], set()
    for row in rows:
        if not all(key in row for key in ('query', 'response', 'images')):
            raise ValueError('benchmark rows require query, response, images')
        sample_uid = uid(row, benchmark)
        if sample_uid in seen:
            raise ValueError(f'duplicate sample UID: {sample_uid}')
        seen.add(sample_uid)
        # Validate task/GT independently of any model prediction. Never repair GT.
        kind, options = resolve_task(row, 'mme-realworld' if benchmark == 'mme-realworld-en' else benchmark)
        grade_answer('', row['response'], options, task_type=kind)
        if len(row['images']) != 1 or not isinstance(row['images'][0], str):
            raise ValueError('benchmark requires one full-image path per row')
        image = Path(row['images'][0])
        image = (root / image).resolve() if not image.is_absolute() else image.resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        result.append(dict(row, sample_uid=sample_uid, images=[str(image)]))
    return result
