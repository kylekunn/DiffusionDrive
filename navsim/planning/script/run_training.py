from typing import Tuple
from pathlib import Path
import inspect
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    print(f"Global Seed set to {cfg.seed}")

    print(f"Path where all results are stored: {cfg.output_dir}")

    print("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    print("Initializing loggers")
    swanlab_run = None
    swanlab_module = None
    swanlab_context = {}
    if "swanlab" in cfg and cfg.swanlab.get("enable", False):
        try:
            import swanlab as _swanlab  # type: ignore[import-attr]
        except ImportError as exc:
            raise ImportError(
                "SwanLab support requested but the 'swanlab' package is not installed. "
                "Install it with `pip install swanlab` or disable SwanLab logging."
            ) from exc

        swanlab_module = _swanlab
        swanlab_cfg = OmegaConf.to_container(cfg.swanlab, resolve=True) or {}
        if not isinstance(swanlab_cfg, dict):
            swanlab_cfg = {}

        login_token = swanlab_cfg.get("login_token")
        if login_token:
            _swanlab.login(login_token)

        init_kwargs = swanlab_cfg.get("init", {}) or {}
        if not isinstance(init_kwargs, dict):
            init_kwargs = dict(init_kwargs)

        init_config = init_kwargs.get("config", {}) or {}
        if not isinstance(init_config, dict):
            init_config = dict(init_config)
        init_config.setdefault("seed", cfg.seed)
        init_config.setdefault("batch_size", cfg.dataloader.params.batch_size)
        init_config.setdefault("max_epochs", cfg.trainer.params.max_epochs)
        init_kwargs["config"] = init_config

        try:
            signature = inspect.signature(_swanlab.init)
        except (TypeError, ValueError):
            signature = None

        if signature is not None:
            has_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
            if not has_var_kwargs:
                allowed_keywords = {
                    name
                    for name, param in signature.parameters.items()
                    if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                }
                init_kwargs = {k: v for k, v in init_kwargs.items() if k in allowed_keywords}

        swanlab_run = _swanlab.init(**init_kwargs)
        swanlab_context = {"run": swanlab_run, "module": _swanlab}

    print("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
        swanlab_context=swanlab_context,
    )

    if cfg.use_cache_without_dataset:
        print("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        print("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    print("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    print("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    print("Num validation samples: %d", len(val_data))

    print("Building Trainer")
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())

    print("Starting Training")
    try:
        trainer.fit(
            model=lightning_module,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )
    finally:
        if swanlab_run is not None:
            finish_fn = getattr(swanlab_run, "finish", None)
            if callable(finish_fn):
                finish_fn()
            elif swanlab_module is not None:
                module_finish = getattr(swanlab_module, "finish", None)
                if callable(module_finish):
                    module_finish()


if __name__ == "__main__":
    main()
