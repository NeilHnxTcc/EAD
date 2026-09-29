from .benchmarks import FILES, FINE, HOLDOUT


def benchmark_score(benchmark, rows):
    if not rows or any(row.get('judge') not in ('Yes', 'No') for row in rows):
        raise ValueError('incomplete or invalid judging; no score available')
    if benchmark == 'cv-bench':
        groups = [[row for row in rows if row.get('type') == kind] for kind in ('2D', '3D')]
        if not all(groups) or sum(map(len, groups)) != len(rows):
            raise ValueError('CV-Bench requires both 2D and 3D and valid type for every row')
        return sum(100 * sum(row['judge'] == 'Yes' for row in group) / len(group) for group in groups) / 2
    return 100 * sum(row['judge'] == 'Yes' for row in rows) / len(rows)


def aggregate(scores):
    result = dict(scores)
    for name, members in [('Fine-6', FINE), ('Holdout-4', HOLDOUT), ('All-10', tuple(FILES))]:
        if all(key in scores for key in members):
            result[name] = sum(scores[key] for key in members) / len(members)
    return result
