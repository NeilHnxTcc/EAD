"""Non-executing completeness audit; real resume must still be tested on GPUs."""
import json
import os
from pathlib import Path
import re
import zipfile


def expected_files(path, world_size):
    path = Path(path)
    result = [path / 'data.pt']
    for rank in range(world_size):
        for kind in ('model', 'optim', 'extra_state'):
            result.append(path / 'actor' / f'{kind}_world_size_{world_size}_rank_{rank}.pt')
        result.append(path / 'actor/ema_teacher' / f'model_world_size_{world_size}_rank_{rank}.pt')
    return result


def audit_checkpoint(path, world_size=8):
    path = Path(path).absolute()
    problems = []
    if world_size < 1 or not re.fullmatch(r'global_step_[0-9]+', path.name):
        problems.append('invalid checkpoint name or world size')
    if any(parent.is_symlink() for parent in [path, *path.parents]):
        # /tmp itself may be an OS symlink: only reject within the checkpoint tree below.
        if path.is_symlink():
            problems.append('checkpoint root is a symlink')
    for target in expected_files(path, world_size):
        if any(p.is_symlink() for p in (target, *list(target.parents)[:len(target.relative_to(path).parts) - 1])):
            problems.append(f'symlink: {target.relative_to(path)}')
            continue
        if not target.is_file() or target.stat().st_size == 0:
            problems.append(f'missing or empty: {target.relative_to(path)}')
            continue
        try:
            with zipfile.ZipFile(target) as archive:
                if not any(name.endswith('/data.pkl') for name in archive.namelist()):
                    problems.append(f'not a torch archive: {target.relative_to(path)}')
        except (zipfile.BadZipFile, OSError):
            problems.append(f'invalid archive: {target.relative_to(path)}')
    for config_path in (path / 'actor/fsdp_config.json', path / 'actor/ema_teacher/fsdp_config.json'):
        if config_path.is_file() and json.loads(config_path.read_text()).get('world_size') != world_size:
            problems.append(f'world-size mismatch: {config_path.relative_to(path)}')
    return {'passed': not problems, 'problems': problems, 'expected_files': 1 + 4 * world_size,
            'scope': 'file/archive structure only; no unpickling, tensor validation, or real resume'}


def require_checkpoint(path, world_size=8):
    result = audit_checkpoint(path, world_size)
    if not result['passed']:
        raise ValueError('Checkpoint is not complete: ' + '; '.join(result['problems']))
    return result


def commit_latest(path, world_size=8):
    path = Path(path)
    require_checkpoint(path, world_size)
    latest = path.parent / 'latest_checkpointed_iteration.txt'
    if latest.is_symlink():
        raise ValueError('latest checkpoint pointer must not be a symlink')
    temp = path.parent / f'.latest-{os.getpid()}.tmp'
    try:
        with temp.open('x') as stream:
            stream.write(path.name.removeprefix('global_step_'))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, latest)
    finally:
        if temp.exists():
            temp.unlink()
