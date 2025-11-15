"""
GRPO Lightning Module
用于 PyTorch Lightning 框架的 GRPO 训练模块
"""

import torch
import pytorch_lightning as pl
from torch import Tensor
from typing import Any, Dict, Optional, Tuple
import math

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.diffusiondrive.grpo_trainer import GRPOTrainer
from navsim.agents.diffusiondrive.grpo_reward_computer import GRPORewardComputer


class GRPOLightningModule(pl.LightningModule):
    """
    GRPO 训练的 PyTorch Lightning 模块
    
    封装 GRPO Trainer 并提供 Lightning 接口
    """
    
    def __init__(
        self,
        agent: AbstractAgent,
        grpo_config: Dict[str, Any],
        swanlab_context: Optional[Dict[str, Any]] = None,
        wandb_context: Optional[Dict[str, Any]] = None
    ):
        """
        初始化 GRPO Lightning Module
        
        Args:
            agent: DiffusionDrive agent
            grpo_config: GRPO 配置字典
            swanlab_context: SwanLab 日志上下文
            wandb_context: WandB 日志上下文
        """
        super().__init__()
        self.agent = agent
        self._swanlab_context = swanlab_context or {}
        self._wandb_context = wandb_context or {}
        
        # 使用手动优化模式，因为 GRPO 需要自定义优化流程
        self.automatic_optimization = False
        
        # 创建奖励计算器
        reward_config = grpo_config.get('reward', {})
        self.reward_computer = GRPORewardComputer(
            alpha=reward_config.get('alpha', 1.0),
            beta=reward_config.get('beta', 0.5),
            lambda_weight=reward_config.get('lambda_weight', 0.3),
            gamma=reward_config.get('gamma', 0.2),
            max_acceleration=reward_config.get('max_acceleration', 4.0),
            max_steering_rate=reward_config.get('max_steering_rate', 0.5),
            max_speed=reward_config.get('max_speed', 15.0),
            dt=reward_config.get('dt', 0.5),
        )
        
        # 创建 GRPO Trainer
        trainer_config = grpo_config.get('trainer', {})
        self.grpo_trainer = GRPOTrainer(
            model=agent,
            reward_computer=self.reward_computer,
            num_samples=trainer_config.get('num_samples', 8),
            clip_grad_norm=trainer_config.get('clip_grad_norm', 1.0),
            temperature=trainer_config.get('temperature', 1.0),
            accumulation_steps=trainer_config.get('accumulation_steps', 1),  # ✅ 梯度累积
            kl_coef=trainer_config.get('kl_coef', 0.0),
        )
        
        # 是否混合标准训练
        self.use_mixed_training = grpo_config.get('use_mixed_training', False)
        self.mixed_training_ratio = grpo_config.get('mixed_training_ratio', 0.5)
    
    def training_step(
        self, 
        batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], 
        batch_idx: int
    ):
        """
        训练步骤（手动优化模式）
        
        Args:
            batch: (features, targets) 元组
            batch_idx: batch 索引
        """
        features, targets = batch
        
        # 获取优化器（手动优化模式）
        optimizer = self.optimizers()
        
        # 执行 GRPO 训练步骤
        # 使用 Lightning 提供的 manual_backward，确保在 DDP 等场景下梯度正确同步
        metrics = self.grpo_trainer.train_step(
            features=features,
            targets=targets,
            optimizer=optimizer,
            backward_fn=self.manual_backward,
        )
        
        # ✅ 添加学习率到 metrics
        if isinstance(optimizer, list):
            current_lr = optimizer[0].param_groups[0]['lr']
        else:
            current_lr = optimizer.param_groups[0]['lr']
        metrics['learning_rate'] = current_lr
        
        # 记录指标
        batch_size = features.get('camera_feature', features.get('image')).shape[0]
        
        # 选择重要指标显示在进度条
        prog_bar_metrics = ['grpo_loss', 'reward_total', 'advantage_mean']
        
        for key, value in metrics.items():
            # Lightning 的 log 可以处理 Tensor，会自动调用 .item()
            self.log(
                f"train/{key}", 
                value, 
                on_step=True, 
                on_epoch=True, 
                prog_bar=(key in prog_bar_metrics),
                sync_dist=True,
                batch_size=batch_size
            )
        
        # SwanLab 记录 - 需要将 Tensor 转换为 float
        swanlab_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                swanlab_metrics[key] = value.item()
            else:
                swanlab_metrics[key] = value
        self._log_to_swanlab(swanlab_metrics, "train")
        
        # ✅ 清晰打印关键指标（每个step一行）
        self._print_training_metrics(batch_idx, metrics)
        
        # 手动优化模式下不需要返回 loss
        # 但可以返回 None 或用于日志的字典
    
    def validation_step(
        self, 
        batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], 
        batch_idx: int
    ):
        """
        验证步骤
        
        Args:
            batch: (features, targets) 元组
            batch_idx: batch 索引
        """
        features, targets = batch
        
        # 使用确定性采样进行验证
        self.agent.eval()
        trajectories, _ = self.grpo_trainer.sample_trajectories(
            features=features,
            deterministic=True
        )
        
        # 计算奖励
        rewards, reward_components = self.reward_computer.compute_rewards(
            trajectories=trajectories,
            expert_trajectory=targets['trajectory'],
            features=features,
            targets=targets,
        )
        
        # 记录验证指标
        batch_size = features.get('camera_feature', features.get('image')).shape[0]
        val_metrics = {
            'reward_similarity': reward_components['similarity'].mean().item(),
            'reward_kinematic': reward_components['kinematic'].mean().item(),
            'reward_traffic': reward_components['traffic'].mean().item(),
            'reward_diversity_penalty': reward_components['diversity_penalty'].mean().item(),
            'reward_total': reward_components['total'].mean().item(),
        }
        
        for key, value in val_metrics.items():
            self.log(
                f"val/{key}", 
                value, 
                on_step=False, 
                on_epoch=True, 
                prog_bar=True, 
                sync_dist=True,
                batch_size=batch_size
            )
        
        # SwanLab 记录
        self._log_to_swanlab(val_metrics, "val")
    
    def configure_optimizers(self):
        """配置优化器"""
        return self.agent.get_optimizers()
    
    def _print_training_metrics(self, batch_idx: int, metrics: Dict[str, any]):
        """
        清晰打印训练指标（每个step一行）
        Args:
            batch_idx: batch索引
            metrics: 指标字典
        """
        # 提取值（处理Tensor）
        def get_value(v):
            if isinstance(v, torch.Tensor):
                return v.item()
            return v
        
        # 当前epoch
        epoch = self.current_epoch
        
        # ✅ 获取当前学习率
        optimizer = self.optimizers()
        if isinstance(optimizer, list):
            optimizer = optimizer[0]
        current_lr = optimizer.param_groups[0]['lr'] if optimizer else 0.0
        
        # 关键指标
        grpo_loss = get_value(metrics.get('grpo_loss', 0))
        base_loss = get_value(metrics.get('base_loss', 0))
        adv_mean = get_value(metrics.get('advantage_mean', 0))
        adv_std = get_value(metrics.get('advantage_std', 0))
        adv_weight = get_value(metrics.get('advantage_weight', 0))
        adv_scale = get_value(metrics.get('advantage_scale', 0))
        
        # 奖励分量
        reward_sim = get_value(metrics.get('reward_similarity', 0))
        reward_kin = get_value(metrics.get('reward_kinematic', 0))
        reward_total = get_value(metrics.get('reward_total', 0))
        
        # K条轨迹信息
        num_traj = get_value(metrics.get('num_trajectories', 0))
        
        # 格式化打印（单行）
        # 计算总epoch与每epoch步数（手动推断）
        total_epochs = getattr(getattr(self, "trainer", None), "max_epochs", 0)
        steps_per_epoch = getattr(self, "_steps_per_epoch", None)
        if steps_per_epoch is None:
            steps_per_epoch = 0
            trainer = getattr(self, "trainer", None)
            if trainer is not None:
                # 1) 优先尝试从训练 DataLoader 推断
                try:
                    # Lightning 内部数据源（兼容性最佳的方式）
                    dl_source = getattr(trainer._data_connector, "_train_dataloader_source", None)
                    if dl_source is not None:
                        dl = dl_source.dataloader()
                        if hasattr(dl, "__len__"):
                            raw_len = len(dl)
                            limit = getattr(trainer, "limit_train_batches", 1.0)
                            if isinstance(limit, float):
                                steps_per_epoch = int(math.ceil(raw_len * float(limit)))
                            elif isinstance(limit, int):
                                steps_per_epoch = min(limit, raw_len)
                            else:
                                steps_per_epoch = raw_len
                except Exception:
                    pass
                # 2) 回退：尝试使用可能存在的属性
                if not steps_per_epoch:
                    steps_per_epoch = int(getattr(trainer, "num_training_batches", 0) or 0)
            setattr(self, "_steps_per_epoch", steps_per_epoch)

        print(f"[E{epoch:02d}/{total_epochs}][Step{batch_idx:04d}/{steps_per_epoch}] Loss: grpo={grpo_loss:7.4f} base={base_loss:7.4f} | "
              f"Adv: mean={adv_mean:+.2e} std={adv_std:6.3f} scale={adv_scale:6.3f} K={num_traj:.0f} | "
              f"Reward: sim={reward_sim:7.3f} kin={reward_kin:7.3f} tot={reward_total:7.3f} | "
              f"LR: {current_lr:.2e}")
    
    def on_train_epoch_end(self):
        """
        每个训练 epoch 结束时调用
        在手动优化模式下，需要手动更新学习率调度器
        """
        # 手动优化模式下需要手动调用学习率调度器
        lr_scheduler = self.lr_schedulers()
        if lr_scheduler is not None:
            lr_scheduler.step()
    
    def _log_to_swanlab(self, metrics: Dict[str, float], logging_prefix: str) -> None:
        """
        记录到 SwanLab 和 WandB
        
        Args:
            metrics: 指标字典
            logging_prefix: 日志前缀
        """
        if not metrics:
            return
        
        # ✅ 记录到 SwanLab
        if self._swanlab_context:
            self._log_to_swanlab_impl(metrics, logging_prefix)
        
        # ✅ 记录到 WandB
        if self._wandb_context:
            self._log_to_wandb_impl(metrics, logging_prefix)
    
    def _log_to_swanlab_impl(self, metrics: Dict[str, float], logging_prefix: str) -> None:
        """
        实际记录到 SwanLab
        
        Args:
            metrics: 指标字典
            logging_prefix: 日志前缀
        """
        trainer = getattr(self, "trainer", None)
        if trainer is not None and hasattr(trainer, "is_global_zero") and not trainer.is_global_zero:
            return
        
        run = self._swanlab_context.get("run")
        module = self._swanlab_context.get("module")
        log_fn = self._swanlab_context.get("log_fn")
        
        payload: Dict[str, float] = {}
        for key, value in metrics.items():
            if value is None:
                continue
            if isinstance(value, (float, int)):
                payload[f"{logging_prefix}/{key}"] = float(value)
            elif hasattr(value, 'item'):
                try:
                    payload[f"{logging_prefix}/{key}"] = float(value.item())
                except (TypeError, ValueError):
                    continue
        
        if not payload:
            return
        
        payload.setdefault("epoch", float(self.current_epoch))
        step_value = int(getattr(self, "global_step", 0))
        
        if callable(log_fn):
            log_fn(payload, step=step_value)
            return
        
        if run is not None:
            log_method = getattr(run, "log", None)
            if callable(log_method):
                log_method(payload, step=step_value)
                return
        
        if module is not None:
            module_log = getattr(module, "log", None)
            if callable(module_log):
                module_log(payload, step=step_value)
    
    def _log_to_wandb_impl(self, metrics: Dict[str, float], logging_prefix: str) -> None:
        """
        实际记录到 WandB
        
        Args:
            metrics: 指标字典
            logging_prefix: 日志前缀
        """
        trainer = getattr(self, "trainer", None)
        if trainer is not None and hasattr(trainer, "is_global_zero") and not trainer.is_global_zero:
            return
        
        try:
            import wandb
            
            # 只在wandb已初始化时记录
            if wandb.run is None:
                return
            
            payload: Dict[str, float] = {}
            for key, value in metrics.items():
                if value is None:
                    continue
                if isinstance(value, (float, int)):
                    payload[f"{logging_prefix}/{key}"] = float(value)
                elif hasattr(value, 'item'):
                    try:
                        payload[f"{logging_prefix}/{key}"] = float(value.item())
                    except (TypeError, ValueError):
                        continue
            
            if not payload:
                return
            
            payload["epoch"] = float(self.current_epoch)
            payload["step"] = int(getattr(self, "global_step", 0))
            
            wandb.log(payload)
        except Exception as e:
            # 静默失败，避免影响训练
            pass

