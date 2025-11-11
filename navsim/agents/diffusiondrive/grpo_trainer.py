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
    ):
        self.model = model
        self.reward_computer = reward_computer
        self.num_samples = num_samples
        self.use_expert_as_input = use_expert_as_input
        self.clip_grad_norm = clip_grad_norm
        self.temperature = temperature
    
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
        计算 GRPO 损失
        
        使用优势加权的去噪损失
        
        Args:
            features: 输入特征
            targets: 目标（包含专家轨迹）
            trajectories: (bs, K, T, 3) 采样的轨迹
            advantages: (bs, K) 优势值
            
        Returns:
            loss: GRPO 损失
            loss_dict: 损失分量字典
        """
        bs, K, T, _ = trajectories.shape
        device = trajectories.device
        
        # ✅ 改进的GRPO策略：选择优势最高的轨迹作为"伪标签"
        # 原策略问题：advantage_mean 理论上就是0，导致加权无效
        
        # 1. 找到每个batch中优势最高的轨迹索引
        best_idx = advantages.argmax(dim=1)  # (bs,)
        
        # 2. 提取最佳轨迹作为"伪专家轨迹"
        best_trajectories = torch.zeros(bs, T, 3, device=device)
        for i in range(bs):
            best_trajectories[i] = trajectories[i, best_idx[i]]
        
        # 3. 使用最佳轨迹引导模型训练
        # 创建一个新的target，用最佳轨迹替换专家轨迹
        mixed_targets = targets.copy() if isinstance(targets, dict) else {}
        for key in targets:
            if key == 'trajectory':
                # 混合专家轨迹和最佳采样轨迹 (0.3专家 + 0.7最佳采样)
                mixed_targets[key] = 0.3 * targets[key] + 0.7 * best_trajectories
            else:
                mixed_targets[key] = targets[key]
        
        # 4. 前向传播
        predictions = self.model.forward(features, targets=mixed_targets)
        
        # 5. 提取基础损失
        if 'diffusion_loss' in predictions:
            base_loss = predictions['diffusion_loss']
        elif 'trajectory_loss' in predictions:
            base_loss = predictions['trajectory_loss']
        else:
            base_loss = F.l1_loss(
                predictions['trajectory'], 
                mixed_targets['trajectory']
            )
        
        # 6. 计算加权系数（基于优势的离散程度）
        # std越大说明轨迹差异越大，训练信号越强
        advantage_std = advantages.std().item()
        advantage_weight = advantages.mean().item()  # 保留用于监控
        
        # 使用 std 来调整损失权重：std大时增强学习
        # std > 3.0 → scale > 1.0 (好的信号，增强学习)
        # std < 2.0 → scale < 1.0 (差的信号，减弱学习)
        advantage_scale = torch.tensor(0.5 + 0.2 * advantage_std, device=device)
        advantage_scale = torch.clamp(advantage_scale, 0.3, 2.0)
        
        weighted_loss = base_loss * advantage_scale
        
        # loss_dict 中保留 Tensor 类型的 grpo_loss，其他转为 float 用于日志
        loss_dict = {
            'grpo_loss': weighted_loss,  # 保持 Tensor 类型，Lightning 需要
            'base_loss': base_loss.item() if isinstance(base_loss, torch.Tensor) else base_loss,
            'advantage_mean': advantages.mean().item(),
            'advantage_std': advantages.std().item(),
            'advantage_weight': advantage_weight,
            'advantage_scale': advantage_scale.item(),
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
        optimizer.zero_grad()
        
        loss, loss_dict = self.compute_grpo_loss(
            features=features,
            targets=targets,
            trajectories=trajectories,
            advantages=advantages
        )
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if self.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.clip_grad_norm
            )
        
        optimizer.step()
        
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

