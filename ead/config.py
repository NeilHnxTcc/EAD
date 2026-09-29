"""Compose the pinned upstream config without importing Ray or initializing GPUs."""
from importlib.resources import files
from pathlib import Path

from omegaconf import OmegaConf


def training_config(model_size, model_path, data, output, resume=None):
    from hydra import compose, initialize_config_dir

    if model_size not in ('4b', '9b'):
        raise ValueError('Only 4b and 9b are supported')
    root = Path(__file__).resolve().parent.parent
    with initialize_config_dir(config_dir=str(root / 'verl/trainer/config'), version_base=None):
        cfg = compose(config_name='vopd')
    OmegaConf.set_struct(cfg, False)
    config_dir = files('ead').joinpath('configs')
    cfg = OmegaConf.merge(cfg, OmegaConf.load(config_dir / 'base.yaml'),
                          OmegaConf.load(config_dir / f'{model_size}.yaml'))
    cfg.actor_rollout_ref.model.path = str(model_path)
    cfg.critic.model.path = str(model_path)
    cfg.actor_rollout_ref.model.custom_chat_template_file = str(config_dir / 'perception_chat_template_qwen35.jinja')
    cfg.data.train_files = [str(data)]
    cfg.trainer.default_local_dir = str(output)
    cfg.trainer.rollout_data_dir = str(Path(output) / 'rollouts')
    cfg.trainer.experiment_name = f'ead-force-the-{model_size}'
    cfg.trainer.group_name = cfg.trainer.experiment_name
    cfg.trainer.resume_mode = 'resume_path' if resume else 'disable'
    cfg.trainer.resume_from_path = str(resume) if resume else None
    return cfg


def evaluation_config():
    return OmegaConf.to_container(OmegaConf.load(files('ead') / 'configs/eval.yaml'), resolve=True)
