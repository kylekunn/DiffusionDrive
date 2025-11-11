"""
GRPO (Group Relative Policy Optimization) Trainer
用于端到端自动驾驶模型的开环微调
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from navsim.agents.diffusiondrive.grpo_reward_computer import GRPORewardComputer


class GRPOTrainer:
    """
    GRPO 训练器，实现基于组内相对优势的策略优化
    
    核心流程：
    1. 对每个场景采样 K 条轨迹
    2. 计算每条轨迹的奖励
    3. 计算组内相对优势
    4. 使用优势加权的梯度更新模型
    """
    
    def __init__(
        self,
        model: nn.Module,
        reward_computer: GRPORewardComputer,
        num_samples: int = 8,  # K: 每个场景采样的轨迹数量
        use_expert_as_input: bool = True,  # 是否以专家轨迹为输入生成轨迹
        clip_grad_norm: float = 1.0,  # 梯度裁剪
        temperature: float = 1.0,  # 采样温度
        accumulation_steps: int = 1,  # ✅ 梯度累积步数
    ):
        self.model = model
        self.reward_computer = reward_computer
        self.num_samples = num_samples
        self.use_expert_as_input = use_expert_as_input
        self.clip_grad_norm = clip_grad_norm
        self.temperature = temperature
        self.accumulation_steps = accumulation_steps
        self._accumulation_counter = 0  # 累积计数器
    
    def sample_trajectories(
        self,
        features: Dict[str, torch.Tensor],
        expert_trajectory: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        从扩散模型采样多条轨迹
        
        Args:
            features: 输入特征字典
            expert_trajectory: (bs, T, 3) 专家轨迹（可选，用作扩散输入）
            deterministic: 是否确定性采样
            
        Returns:
            trajectories: (bs, K, T, 3) 采样的轨迹
            sampling_info: 采样过程的信息字典
        """
        bs = features['camera_feature'].shape[0]
        device = features['camera_feature'].device
        
        # 获取模型组件（假设 model 是 TransfuserAgent）
        if hasattr(self.model, '_transfuser_model'):
            transfuser_model = self.model._transfuser_model
        else:
            transfuser_model = self.model
        
        # 采样多条轨迹
        all_trajectories = []
        
        for k in range(self.num_samples):
            # 每次采样都需要重新前向传播（因为有随机噪声）
            traj = self._sample_single_trajectory(
                features=features,
                transfuser_model=transfuser_model,
                expert_trajectory=expert_trajectory if self.use_expert_as_input else None,
                deterministic=deterministic,
                temperature=self.temperature if not deterministic else 0.0
            )
            all_trajectories.append(traj)
        
        # 堆叠所有轨迹
        trajectories = torch.stack(all_trajectories, dim=1)  # (bs, K, T, 3)
        
        sampling_info = {
            'num_samples': self.num_samples,
            'use_expert_input': self.use_expert_as_input,
        }
        
        return trajectories, sampling_info
    
    def _sample_single_trajectory(
        self,
        features: Dict[str, torch.Tensor],
        transfuser_model: nn.Module,
        expert_trajectory: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        采样单条轨迹
        
        Args:
            features: 输入特征字典
            transfuser_model: TransfuserModel 实例
            expert_trajectory: 专家轨迹（可选）
            deterministic: 是否确定性采样
            temperature: 采样温度
            
        Returns:
            trajectory: (bs, T, 3) 单条采样轨迹
        """
        # 直接使用模型的前向传播（测试模式）
        # ✅ 关键修复：每次采样前设置不同的随机种子
        if not deterministic:
            import random
            import time
            # 使用时间戳 + 随机数确保每次都不同
            seed = int(time.time() * 1000000) % (2**32) + random.randint(0, 100000)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        with torch.no_grad():
            outputs = transfuser_model(features, targets=None)
            trajectory = outputs['trajectory']  # (bs, T, 3)
            
            # ✅ 添加额外噪声以增加采样多样性（双重保险）
            if not deterministic and temperature > 0:
                # 位置噪声 (x, y) - 进一步增强强度到1.0米
                position_noise = torch.randn_like(trajectory[..., :2]) * (1.0 * temperature)
                trajectory[..., :2] = trajectory[..., :2] + position_noise
                
                # 航向噪声 (heading) - 增强到0.3弧度（~17度）
                heading_noise = torch.randn_like(trajectory[..., 2:3]) * (0.3 * temperature)
                trajectory[..., 2:3] = trajectory[..., 2:3] + heading_noise
        
        return trajectory
    
    def compute_grpo_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        trajectories: torch.Tensor,
        advantages: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算 GRPO 损失 - 循环forward版本（避免OOM）
        
        循环K次，每次forward一条轨迹，收集所有损失后统一加权
        
        Args:
            features: 输入特征，每个tensor shape (bs, ...)
            targets: 目标（包含专家轨迹），(bs, T, 3)
            trajectories: (bs, K, T, 3) 采样的K条轨迹
            advantages: (bs, K) 优势值
            
        Returns:
            loss: GRPO 损失
            loss_dict: 损失分量字典
        """
        bs, K, T, _ = trajectories.shape
        device = trajectories.device
        
        # ✅ 循环forward K次，避免OOM
        # 关键：先收集所有损失，最后统一backward（避免重复backward问题）
        
        per_sample_losses = []
        
        for k in range(K):
            # 为第k条轨迹准备target
            traj_k = trajectories[:, k, :, :]  # (bs, T, 3)
            
            targets_k = {}
            for key, value in targets.items():
                if key == 'trajectory':
                    targets_k[key] = traj_k
                else:
                    targets_k[key] = value
            
            # Forward得到第k条轨迹的损失
            predictions = self.model.forward(features, targets=targets_k)
            
            # 提取损失
            if 'diffusion_loss' in predictions:
                loss_k = predictions['diffusion_loss']
            elif 'trajectory_loss' in predictions:
                loss_k = predictions['trajectory_loss']
            else:
                # 手动计算L1损失
                pred_traj = predictions['trajectory']
                loss_k = F.l1_loss(pred_traj, traj_k, reduction='mean')
            
            # 如果loss_k是per-sample的，取mean
            if loss_k.dim() > 0:
                loss_k = loss_k.mean()
            
            per_sample_losses.append(loss_k)
        
        # 把K个损失stack成一个tensor: (K,)
        all_losses = torch.stack(per_sample_losses)  # (K,)
        base_loss = all_losses.mean()
        
        # ✅ 用优势加权损失
        # advantages shape: (bs, K)
        # 对于每个batch，我们有K个轨迹，但all_losses是所有batch平均后的
        # 所以我们用advantages的平均来加权
        
        # 简化策略：使用每个k的平均优势作为权重
        advantage_weights = torch.softmax(advantages.mean(dim=0), dim=0)  # (K,)
        
        # 加权损失
        weighted_loss = (advantage_weights * all_losses).sum()
        
        # 计算统计信息
        advantage_std = advantages.std().item()
        advantage_weight = advantages.mean().item()
        
        # loss_dict 中保留 Tensor 类型的 grpo_loss，其他转为 float 用于日志
        loss_dict = {
            'grpo_loss': weighted_loss,  # 保持 Tensor 类型，Lightning 需要
            'base_loss': base_loss.item() if isinstance(base_loss, torch.Tensor) else base_loss,
            'advantage_mean': advantage_weight,
            'advantage_std': advantage_std,
            'advantage_weight': advantage_weight,
            'advantage_scale': (weighted_loss / base_loss).item() if base_loss > 0 else 1.0,
            'num_trajectories': float(K),  # 使用了所有K条轨迹
        }
        
        return weighted_loss, loss_dict
    
    def train_step(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer
    ) -> Dict[str, float]:
        """
        执行一步 GRPO 训练
        
        Args:
            features: 输入特征
            targets: 目标（包含专家轨迹）
            optimizer: 优化器
            
        Returns:
            metrics: 训练指标字典
        """
        # 1. 采样多条轨迹
        self.model.eval()  # 采样时使用 eval 模式
        with torch.no_grad():
            trajectories, sampling_info = self.sample_trajectories(
                features=features,
                expert_trajectory=targets['trajectory'],
                deterministic=False
            )
        
        # ✅ 立即清理显存（采样阶段的中间激活）
        torch.cuda.empty_cache()
        
        # 2. 计算奖励
        expert_trajectory = targets['trajectory']
        rewards, reward_components = self.reward_computer.compute_rewards(
            trajectories=trajectories,
            expert_trajectory=expert_trajectory,
            features=features
        )
        
        # 3. 计算优势
        advantages = self.reward_computer.compute_advantages(rewards)
        
        # 4. 计算 GRPO 损失并更新
        self.model.train()  # 切换到训练模式
        
        # ✅ 梯度累积：只在第一步zero_grad
        if self._accumulation_counter == 0:
            optimizer.zero_grad()
        
        loss, loss_dict = self.compute_grpo_loss(
            features=features,
            targets=targets,
            trajectories=trajectories,
            advantages=advantages
        )
        
        # ✅ 缩放损失以实现梯度累积
        scaled_loss = loss / self.accumulation_steps
        
        # 反向传播
        scaled_loss.backward()
        
        # ✅ 累积计数器
        self._accumulation_counter += 1
        
        # ✅ 只在累积满时才更新参数
        if self._accumulation_counter >= self.accumulation_steps:
            # 梯度裁剪
            if self.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.clip_grad_norm
                )
            
            # 优化器更新
            optimizer.step()
            
            # 重置计数器
            self._accumulation_counter = 0
        
        # 收集指标
        metrics = {
            **loss_dict,
            'reward_similarity': reward_components['similarity'].mean().item(),
            'reward_kinematic': reward_components['kinematic'].mean().item(),
            'reward_traffic': reward_components['traffic'].mean().item(),
            'reward_diversity_penalty': reward_components['diversity_penalty'].mean().item(),
            'reward_total': reward_components['total'].mean().item(),
        }
        
        return metrics

