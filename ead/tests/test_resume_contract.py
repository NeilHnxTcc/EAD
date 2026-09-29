import pytest

from ead.config import training_config
from ead.scripts.train import require_resume_contract


def test_resume_rejects_changed_loss_and_accepts_stop_step_change():
    from omegaconf import OmegaConf
    cfg = training_config('4b', '/model', '/data', '/output')
    saved = {'config': OmegaConf.to_container(cfg, resolve=True), 'data_sha256': 'abc'}
    cfg.trainer.resume_mode = 'resume_path'
    cfg.trainer.resume_from_path = '/output/global_step_25'
    cfg.trainer.ead_verify_stop_step = 26
    require_resume_contract(saved, cfg, 'abc')
    cfg.actor_rollout_ref.actor.loss_agg_mode = 'token-mean'
    with pytest.raises(ValueError, match='config'):
        require_resume_contract(saved, cfg, 'abc')
    with pytest.raises(ValueError):
        require_resume_contract(saved, cfg, 'changed')
