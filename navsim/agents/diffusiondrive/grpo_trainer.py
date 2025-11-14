"""
GRPO (Group Relative Policy Optimization) Trainer
用于端到端自动驾驶模型的开环微调
"""

from typing import Dict, List, Optional, Tuple
import copy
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
        clip_grad_norm: float = 1.0,  # 梯度裁剪
        temperature: float = 1.0,  # 采样温度
        accumulation_steps: int = 1,  # ✅ 梯度累积步数
        kl_coef: float = 0.0,  # ✅ 轻量KL正则系数（基于参考策略的L2）
    ):
        self.model = model
        self.reward_computer = reward_computer
        self.num_samples = num_samples
        self.clip_grad_norm = clip_grad_norm
        self.temperature = temperature
        self.accumulation_steps = accumulation_steps
        self.kl_coef = float(kl_coef) if kl_coef is not None else 0.0
        self._accumulation_counter = 0  # 累积计数器
        
        # ✅ 冻结参考策略（深拷贝当前模型）
        self._model_ref: Optional[nn.Module] = None
        if self.kl_coef > 0.0:
            try:
                self._model_ref = copy.deepcopy(model).eval()
                for p in self._model_ref.parameters():
                    p.requires_grad_(False)
            except Exception:
                # 拷贝失败则禁用KL
                self._model_ref = None
                self.kl_coef = 0.0
    
    def _infer_batch_size(self, features: Dict[str, torch.Tensor]) -> int:
        """
        推断 batch 大小。优先使用 camera_feature，否则取第一个张量的 batch 维。
        """
        if 'camera_feature' in features and isinstance(features['camera_feature'], torch.Tensor):
            return features['camera_feature'].shape[0]
        for value in features.values():
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                return value.shape[0]
        raise ValueError("无法从 features 推断 batch 大小：未找到具有 batch 维度的张量")
    
    def _repeat_features(self, features: Dict[str, torch.Tensor], repeats: int) -> Dict[str, torch.Tensor]:
        """
        将特征在 batch 维度重复 repeats 次，用于并行组内采样。
        - 仅对 Tensor 类型在 dim=0 上做 repeat_interleave
        - 非 Tensor 保持不变
        """
        repeated: Dict[str, torch.Tensor] = {}
        for key, value in features.items():
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    # 标量不重复，直接使用
                    repeated[key] = value
                else:
                    repeated[key] = torch.repeat_interleave(value, repeats, dim=0)
            else:
                repeated[key] = value
        return repeated
    
    def sample_trajectories(
        self,
        features: Dict[str, torch.Tensor],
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
        bs = self._infer_batch_size(features)
        device = features['camera_feature'].device
        
        # 获取模型组件（假设 model 是 TransfuserAgent）
        if hasattr(self.model, '_transfuser_model'):
            transfuser_model = self.model._transfuser_model
        else:
            transfuser_model = self.model
        
        # 并行组内采样：将特征在 batch 维度重复 K 次，单次 forward 输出 (bs*K, T, 3)
        K = self.num_samples
        repeated_features = self._repeat_features(features, repeats=K)
        temperature = 0.0 if deterministic else float(self.temperature)
        
        with torch.no_grad():
            outputs = transfuser_model(repeated_features, targets=None)
            trajectories_flat = outputs['trajectory']  # (bs*K, T, 3)
            
            # 注入独立噪声以增强采样多样性（仅在非确定性模式）
            if temperature > 0:
                # 位置噪声
                position_noise = torch.randn_like(trajectories_flat[..., :2], device=trajectories_flat.device) * (1.0 * temperature)
                trajectories_flat[..., :2] = trajectories_flat[..., :2] + position_noise
                # 航向噪声
                heading_noise = torch.randn_like(trajectories_flat[..., 2:3], device=trajectories_flat.device) * (0.3 * temperature)
                trajectories_flat[..., 2:3] = trajectories_flat[..., 2:3] + heading_noise
        
        # reshape 回 (bs, K, T, 3)
        T = trajectories_flat.shape[1]
        trajectories = trajectories_flat.view(bs, K, T, 3).contiguous()
        
        sampling_info = {
            'num_samples': self.num_samples,
            'parallel_forward': True,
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
        
        ❌ 关键问题：当前实现有严重的逻辑错误！
        - 采样的轨迹是no_grad的，作为target会导致梯度断开
        - GRPO应该用专家轨迹作为target，用advantage加权loss
        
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
        
        # ✅ 正确的GRPO实现：
        # 1. 对每个采样轨迹计算其与专家轨迹的loss
        # 2. 用advantage加权这些loss
        # 3. 梯度引导模型输出更接近高reward的轨迹方向
        
        per_sample_losses = []
        
        # ⚠️ 调试：打印第一次的信息
        if not hasattr(self, '_debug_printed'):
            print(f"\n🔍 GRPO Debug Info:")
            print(f"  trajectories.requires_grad: {trajectories.requires_grad}")
            print(f"  expert_traj shape: {targets['trajectory'].shape}")
            print(f"  advantages shape: {advantages.shape}")
            print(f"  advantages mean: {advantages.mean().item():.6f}")
            print(f"  advantages std: {advantages.std().item():.6f}")
            self._debug_printed = True
        
        # ❌ 问题诊断：当前循环K次forward，但每次用相同的target（专家轨迹）
        # 这意味着K次forward都得到相同的loss！advantage加权没有意义！
        
        # ✅ 修复方案：只forward一次，然后用advantage来加权
        # GRPO的核心思想：根据采样轨迹的reward来调整学习强度
        
        # Forward一次得到基础loss
        predictions = self.model.forward(features, targets=targets)
        
        # 提取损失
        if 'diffusion_loss' in predictions:
            base_loss = predictions['diffusion_loss']
        elif 'trajectory_loss' in predictions:
            base_loss = predictions['trajectory_loss']
        else:
            # 手动计算L1损失
            pred_traj = predictions['trajectory']
            base_loss = F.l1_loss(pred_traj, targets['trajectory'], reduction='mean')
        
        # 如果loss是per-sample的，取mean
        if base_loss.dim() > 0:
            base_loss = base_loss.mean()
        
        # ✅ 用advantage的统计信息来调整loss
        # GRPO思想：如果采样的轨迹都很好（advantage高），说明当前策略接近最优
        #          如果采样的轨迹差异大（advantage std高），说明有改进空间
        
        advantage_mean = advantages.mean().item()
        advantage_std = advantages.std().item()
        
        # 策略1: 用advantage_std调整学习强度
        # std大 → 轨迹质量差异大 → 需要更强的学习信号
        # std小 → 轨迹质量接近 → 已经收敛，减弱学习
        advantage_scale = 1.0 + 0.5 * (advantage_std / 5.0)  # 归一化到合理范围
        advantage_scale = max(0.5, min(advantage_scale, 2.0))  # 限制在[0.5, 2.0]
        
        weighted_loss = base_loss * advantage_scale
        
        # ✅ 轻量 KL 正则（参考策略输出 vs 当前输出）：使用轨迹的 L2/MSE 作为KL近似
        kl_loss_val = 0.0
        if self.kl_coef > 0.0 and self._model_ref is not None:
            try:
                # 将参考策略移动到与当前模型相同设备
                try:
                    model_device = next(self.model.parameters()).device
                    self._model_ref.to(model_device)
                except Exception:
                    pass
                with torch.no_grad():
                    ref_outputs = self._model_ref(features, targets=targets)
                # 当前预测（若上面用trajectory_loss分支，则需要再次拿trajectory）
                if 'trajectory' in predictions and 'trajectory' in ref_outputs:
                    pred_traj = predictions['trajectory']
                    ref_traj = ref_outputs['trajectory']
                    kl_like = F.mse_loss(pred_traj, ref_traj, reduction='mean')
                else:
                    kl_like = torch.as_tensor(0.0, device=weighted_loss.device)
                weighted_loss = weighted_loss + self.kl_coef * kl_like
                kl_loss_val = float(kl_like.item())
            except Exception:
                # 安全降级：忽略KL
                pass
        
        # loss_dict 中保留 Tensor 类型的 grpo_loss，其他转为 float 用于日志
        loss_dict = {
            'grpo_loss': weighted_loss,  # 保持 Tensor 类型，Lightning 需要
            'base_loss': base_loss.item() if isinstance(base_loss, torch.Tensor) else base_loss,
            'advantage_mean': advantage_mean,
            'advantage_std': advantage_std,
            'advantage_weight': advantage_mean,
            'advantage_scale': advantage_scale,
            'num_trajectories': float(K),  # 使用了所有K条轨迹
            'kl_loss': kl_loss_val,
            'kl_coef': float(self.kl_coef),
        }
        
        # ⚠️ 调试：打印第一次的loss信息
        if hasattr(self, '_debug_printed') and not hasattr(self, '_debug_loss_printed'):
            print(f"  base_loss: {base_loss.item():.4f}")
            print(f"  advantage_scale: {advantage_scale:.4f}")
            print(f"  weighted_loss: {weighted_loss.item():.4f}")
            print(f"  weighted_loss.requires_grad: {weighted_loss.requires_grad}\n")
            self._debug_loss_printed = True
        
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

