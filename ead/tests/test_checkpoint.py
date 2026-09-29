import zipfile

import pytest

from ead.checkpoint import audit_checkpoint, commit_latest, expected_files, require_checkpoint


def fake_checkpoint(path, world_size=2):
    for target in expected_files(path, world_size):
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, 'w') as archive:
            archive.writestr('archive/data.pkl', b'synthetic, never unpickled')
    return path


def test_missing_ema_is_not_resumable(tmp_path):
    path = fake_checkpoint(tmp_path / 'global_step_25', 8)
    assert audit_checkpoint(path, 8)['passed']
    (path / 'actor/ema_teacher/model_world_size_8_rank_7.pt').unlink()
    assert not audit_checkpoint(path, 8)['passed']
    with pytest.raises(ValueError):
        require_checkpoint(path, 8)


def test_failed_save_keeps_previous_pointer(tmp_path):
    latest = tmp_path / 'latest_checkpointed_iteration.txt'
    old_pointer = '25'
    latest.write_text(old_pointer)
    path = fake_checkpoint(tmp_path / 'global_step_50')
    (path / 'data.pt').unlink()
    with pytest.raises(ValueError):
        commit_latest(path, 2)
    assert latest.read_text() == old_pointer


def test_world_size_and_symlink_rejected(tmp_path):
    path = fake_checkpoint(tmp_path / 'global_step_65')
    assert not audit_checkpoint(path, 8)['passed']
    link = tmp_path / 'global_step_99'
    link.symlink_to(path, target_is_directory=True)
    assert not audit_checkpoint(link, 2)['passed']
    commit_latest(path, 2)
    assert (tmp_path / 'latest_checkpointed_iteration.txt').read_text() == '65'
