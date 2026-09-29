import pytest

from ead.evaluation.summary import aggregate, benchmark_score


def test_incomplete_result_has_no_all10():
    values = dict.fromkeys(['vstar', 'zoombench', 'hrbench-4k', 'hrbench-8k', 'mme-realworld-cn',
                          'mmvp', 'cv-bench', 'mmstar', 'pope'], 75.)
    summary = aggregate(values)
    assert 'All-10' not in summary and 'Fine-6' not in summary
    assert summary['Holdout-4'] == 75.
    values['mme-realworld-en'] = 85.
    assert aggregate(values)['All-10'] == 76.


def test_cv_is_mean_of_2d_and_3d_not_per_row():
    rows = [{'type': '2D', 'judge': 'Yes'}] * 3 + [{'type': '3D', 'judge': 'No'}]
    assert benchmark_score('cv-bench', rows) == 50.
    with pytest.raises(ValueError):
        benchmark_score('vstar', [{'judge': 'API_ERROR'}])


def test_cv_engineering_selection_covers_both_categories():
    from ead.evaluation.benchmarks import engineering_subset
    rows = [{'sample_uid': str(i), 'type': '2D' if i < 3 else '3D', 'judge': 'Yes'} for i in range(6)]
    subset = engineering_subset(rows, 'cv-bench', 2)
    assert [row['sample_uid'] for row in subset] == ['0', '3']
    assert benchmark_score('cv-bench', subset) == 100.
    assert engineering_subset(rows, 'vstar', 2) == rows[:2]
    assert engineering_subset(rows, 'cv-bench', 0) == rows
    with pytest.raises(ValueError, match='at least 2'):
        engineering_subset(rows, 'cv-bench', 1)
