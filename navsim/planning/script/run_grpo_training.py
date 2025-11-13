"""
GRPO 训练脚本
使用 GRPO (Group Relative Policy Optimization) 微调 DiffusionDrive 模型
"""

from typing import Tuple
from pathlib import Path
import inspect
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.agents.diffusiondrive.grpo_lightning_module import GRPOLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "grpo_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    构建训练和验证数据集
    
    Args:
        cfg: Hydra 配置
        agent: Agent 接口
        
    Returns:
        train_data, val_data: 训练和验证数据集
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
    GRPO 训练主函数
    
    Args:
        cfg: Hydra 配置
    """
    
    pl.seed_everything(cfg.seed, workers=True)
    print(f"🎲 全局随机种子设置为: {cfg.seed}")
    
    print(f"📁 结果保存路径: {cfg.output_dir}")
    
    # 构建 Agent
    print("🤖 构建 DiffusionDrive Agent...")
    # ✅ 传入 max_epochs 参数，让 scheduler 与训练轮数匹配
    max_epochs = cfg.trainer.params.get('max_epochs', 100)
    agent: AbstractAgent = instantiate(cfg.agent, max_epochs=max_epochs)
    print(f"📅 Scheduler epochs 设置为: {max_epochs}")
    
    # 检查是否需要加载预训练权重
    if cfg.get('pretrained_checkpoint'):
        print(f"📦 加载预训练权重: {cfg.pretrained_checkpoint}")
        import torch
        if torch.cuda.is_available():
            checkpoint = torch.load(cfg.pretrained_checkpoint)
        else:
            checkpoint = torch.load(cfg.pretrained_checkpoint, map_location=torch.device('cpu'))
        
        state_dict = checkpoint['state_dict']
        state_dict = {k.replace('agent.', ''): v for k, v in state_dict.items()}
        agent.load_state_dict(state_dict, strict=False)
        print("✅ 预训练权重加载完成")
    
    # 初始化 SwanLab 日志
    print("📊 初始化日志系统...")
    swanlab_run = None
    swanlab_module = None
    swanlab_context = {}
    
    if "swanlab" in cfg and cfg.swanlab.get("enable", False):
        try:
            import swanlab as _swanlab
        except ImportError as exc:
            raise ImportError(
                "需要安装 SwanLab: pip install swanlab"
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
        
        # 添加 GRPO 配置到日志
        init_config.setdefault("seed", cfg.seed)
        init_config.setdefault("batch_size", cfg.dataloader.params.batch_size)
        init_config.setdefault("max_epochs", cfg.trainer.params.max_epochs)
        init_config.setdefault("grpo_num_samples", cfg.grpo.trainer.num_samples)
        init_config.setdefault("grpo_alpha", cfg.grpo.reward.alpha)
        init_config.setdefault("grpo_beta", cfg.grpo.reward.beta)
        # ✅ 记录更多关键超参
        init_config.setdefault("agent_lr", cfg.agent.lr)
        init_config.setdefault("grpo_temperature", cfg.grpo.trainer.temperature)
        init_config.setdefault("grpo_accumulation_steps", cfg.grpo.trainer.accumulation_steps)
        init_config.setdefault("grpo_clip_grad_norm", cfg.grpo.trainer.clip_grad_norm)
        init_config.setdefault("grpo_use_expert_as_input", cfg.grpo.trainer.use_expert_as_input)
        init_config.setdefault("grpo_lambda_weight", cfg.grpo.reward.lambda_weight)
        init_config.setdefault("grpo_gamma", cfg.grpo.reward.gamma)
        init_config.setdefault("trainer_strategy", cfg.trainer.params.strategy)
        init_config.setdefault("trainer_precision", cfg.trainer.params.precision)
        init_config.setdefault("dataloader_num_workers", cfg.dataloader.params.num_workers)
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
        print("✅ SwanLab 初始化完成")
    
    # ✅ 初始化 WandB 日志
    wandb_context = {}
    
    if "wandb" in cfg and cfg.wandb.get("enable", False):
        try:
            import wandb
        except ImportError as exc:
            print("⚠️  WandB未安装，跳过初始化: pip install wandb")
            wandb = None
        
        if wandb is not None:
            wandb_cfg = OmegaConf.to_container(cfg.wandb, resolve=True) or {}
            if not isinstance(wandb_cfg, dict):
                wandb_cfg = {}
            
            # WandB登录
            api_key = wandb_cfg.get("api_key")
            if api_key:
                wandb.login(key=api_key)
            
            # WandB初始化参数
            init_kwargs = wandb_cfg.get("init", {}) or {}
            if not isinstance(init_kwargs, dict):
                init_kwargs = dict(init_kwargs)
            
            # 添加配置
            wandb_config = init_kwargs.get("config", {}) or {}
            if not isinstance(wandb_config, dict):
                wandb_config = dict(wandb_config)
            
            wandb_config.setdefault("seed", cfg.seed)
            wandb_config.setdefault("batch_size", cfg.dataloader.params.batch_size)
            wandb_config.setdefault("max_epochs", cfg.trainer.params.max_epochs)
            wandb_config.setdefault("grpo_num_samples", cfg.grpo.trainer.num_samples)
            wandb_config.setdefault("grpo_alpha", cfg.grpo.reward.alpha)
            wandb_config.setdefault("grpo_beta", cfg.grpo.reward.beta)
            # ✅ 记录更多关键超参
            wandb_config.setdefault("agent_lr", cfg.agent.lr)
            wandb_config.setdefault("grpo_temperature", cfg.grpo.trainer.temperature)
            wandb_config.setdefault("grpo_accumulation_steps", cfg.grpo.trainer.accumulation_steps)
            wandb_config.setdefault("grpo_clip_grad_norm", cfg.grpo.trainer.clip_grad_norm)
            wandb_config.setdefault("grpo_use_expert_as_input", cfg.grpo.trainer.use_expert_as_input)
            wandb_config.setdefault("grpo_lambda_weight", cfg.grpo.reward.lambda_weight)
            wandb_config.setdefault("grpo_gamma", cfg.grpo.reward.gamma)
            wandb_config.setdefault("trainer_strategy", cfg.trainer.params.strategy)
            wandb_config.setdefault("trainer_precision", cfg.trainer.params.precision)
            wandb_config.setdefault("dataloader_num_workers", cfg.dataloader.params.num_workers)
            init_kwargs["config"] = wandb_config
            
            wandb.init(**init_kwargs)
            wandb_context = {"run": wandb.run}
            print("✅ WandB 初始化完成")
    
    # 构建 GRPO Lightning Module
    print("🎯 构建 GRPO Lightning Module...")
    grpo_config = OmegaConf.to_container(cfg.grpo, resolve=True)
    lightning_module = GRPOLightningModule(
        agent=agent,
        grpo_config=grpo_config,
        swanlab_context=swanlab_context,
        wandb_context=wandb_context,
    )
    
    # 构建数据集
    if cfg.use_cache_without_dataset:
        print("💾 使用缓存数据（不构建 SceneLoader）...")
        assert (
            not cfg.force_cache_computation
        ), "use_cache_without_dataset=True 时必须设置 force_cache_computation=False"
        assert (
            cfg.cache_path is not None
        ), "使用缓存时必须提供 cache_path"
        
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
        print("📊 构建数据集...")
        train_data, val_data = build_datasets(cfg, agent)
    
    # 构建 DataLoader
    print("🔄 构建 DataLoader...")
    
    # ✅ 过拟合实验：限制训练集大小为100条
    debug_train_size = cfg.get('debug_train_size', None)
    if debug_train_size is not None and debug_train_size > 0:
        original_train_size = len(train_data)
        debug_train_size = min(debug_train_size, original_train_size)
        train_data = Subset(train_data, range(debug_train_size))
        print(f"⚠️  过拟合实验模式：训练集 {original_train_size} → {debug_train_size} 条")
    
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    print(f"   训练样本数: {len(train_data)}")
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    print(f"   验证样本数: {len(val_data)}")
    
    # 构建 Trainer
    print("🏋️ 构建 PyTorch Lightning Trainer...")
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())
    
    # 开始训练
    print("\n" + "="*60)
    print("🚀 开始 GRPO 微调训练...")
    print("="*60 + "\n")
    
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
        
        # ✅ 结束 WandB
        if wandb_context:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.finish()
            except:
                pass
    
    print("\n" + "="*60)
    print("✅ GRPO 训练完成!")
    print("="*60)


if __name__ == "__main__":
    main()

