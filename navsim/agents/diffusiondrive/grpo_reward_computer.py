"""
GRPO 奖励计算模块
用于计算轨迹的多维度奖励，包括：
1. 与专家轨迹的相似度（FDE/ADE）
2. 运动学可行性
3. 交规合规性
4. 终点离散度（多样性惩罚）
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GRPORewardComputer(nn.Module):
    """计算 GRPO 训练中的轨迹奖励"""
    
    def __init__(
        self,
        alpha: float = 1.0,  # 专家轨迹相似度权重
        beta: float = 0.5,   # 运动学可行性权重
        lambda_weight: float = 0.3,  # 交规合规性权重
        gamma: float = 0.2,  # 终点离散度权重（多样性惩罚）
        max_acceleration: float = 4.0,  # 最大加速度 m/s^2
        max_steering_rate: float = 0.5,  # 最大转向角速率 rad/s
        max_speed: float = 15.0,  # 最大速度 m/s
        dt: float = 0.5,  # 时间步长
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.lambda_weight = lambda_weight
        self.gamma = gamma
        self.max_acceleration = max_acceleration
        self.max_steering_rate = max_steering_rate
        self.max_speed = max_speed
        self.dt = dt
    
    def compute_similarity_reward(
        self, 
        trajectories: torch.Tensor, 
        expert_trajectory: torch.Tensor
    ) -> torch.Tensor:
        """
        计算与专家轨迹的相似度奖励
        Args:
            trajectories: (bs, K, T, 3) - K条采样轨迹，T个时间步，(x, y, heading)
            expert_trajectory: (bs, T, 3) - 专家轨迹
        Returns:
            rewards: (bs, K) - 相似度奖励
        """
        bs, K, T, _ = trajectories.shape
        
        # 扩展专家轨迹维度以匹配采样轨迹
        expert_traj_expanded = expert_trajectory.unsqueeze(1).expand(bs, K, T, 3)
        
        # 计算 ADE (Average Displacement Error)
        position_diff = trajectories[..., :2] - expert_traj_expanded[..., :2]
        ade = torch.norm(position_diff, dim=-1).mean(dim=-1)  # (bs, K)
        
        # 计算 FDE (Final Displacement Error)
        fde = torch.norm(
            trajectories[:, :, -1, :2] - expert_trajectory[:, -1, :2].unsqueeze(1),
            dim=-1
        )  # (bs, K)
        
        # 计算航向误差
        heading_diff = torch.abs(
            trajectories[..., 2] - expert_traj_expanded[..., 2]
        )
        # 归一化到 [-pi, pi]
        heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff))
        heading_error = torch.abs(heading_diff).mean(dim=-1)  # (bs, K)
        
        # 组合奖励：距离越小，奖励越高（负误差作为奖励）
        # 使用指数衰减使奖励更平滑
        similarity_reward = -0.5 * ade - 0.5 * fde - 0.2 * heading_error
        
        return similarity_reward
    
    def compute_kinematic_feasibility(
        self, 
        trajectories: torch.Tensor
    ) -> torch.Tensor:
        """
        计算运动学可行性奖励
        Args:
            trajectories: (bs, K, T, 3) - K条采样轨迹
        Returns:
            rewards: (bs, K) - 运动学可行性奖励
        """
        bs, K, T, _ = trajectories.shape
        
        # 计算速度
        positions = trajectories[..., :2]  # (bs, K, T, 2)
        velocities = torch.diff(positions, dim=2) / self.dt  # (bs, K, T-1, 2)
        speeds = torch.norm(velocities, dim=-1)  # (bs, K, T-1)
        
        # 计算加速度
        accelerations = torch.diff(speeds, dim=2) / self.dt  # (bs, K, T-2)
        
        # 惩罚超速
        speed_violation = torch.clamp(speeds - self.max_speed, min=0.0)
        speed_penalty = speed_violation.mean(dim=-1)  # (bs, K)
        
        # 惩罚过大加速度
        accel_violation = torch.clamp(
            torch.abs(accelerations) - self.max_acceleration, 
            min=0.0
        )
        accel_penalty = accel_violation.mean(dim=-1)  # (bs, K)
        
        # 惩罚急转弯（通过曲率估计）
        heading_changes = torch.diff(trajectories[..., 2], dim=2)  # (bs, K, T-1)
        # 归一化到 [-pi, pi]
        heading_changes = torch.atan2(
            torch.sin(heading_changes), 
            torch.cos(heading_changes)
        )
        steering_rate = torch.abs(heading_changes) / self.dt
        steering_violation = torch.clamp(
            steering_rate - self.max_steering_rate, 
            min=0.0
        )
        steering_penalty = steering_violation.mean(dim=-1)  # (bs, K)
        
        # 组合运动学可行性奖励（惩罚违反约束）
        kinematic_reward = -(speed_penalty + accel_penalty + steering_penalty)
        
        return kinematic_reward
    
    def compute_traffic_rule_reward(
        self, 
        trajectories: torch.Tensor,
        features: Dict[str, torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算交规合规性奖励
        Args:
            trajectories: (bs, K, T, 3) - K条采样轨迹
            features: 可选的场景特征，包含车道信息等
        Returns:
            rewards: (bs, K) - 交规合规性奖励
        """
        bs, K, T, _ = trajectories.shape
        
        # 基础奖励：鼓励平滑驾驶
        positions = trajectories[..., :2]
        
        # 1. 路径平滑度：惩罚急剧变化
        curvature = self._compute_curvature(positions)  # (bs, K, T-2)
        smoothness_penalty = torch.abs(curvature).mean(dim=-1)  # (bs, K)
        
        # 2. 前向进度：鼓励向前行驶
        forward_progress = positions[:, :, -1, 0] - positions[:, :, 0, 0]  # (bs, K)
        # 归一化并限制在合理范围
        forward_reward = torch.tanh(forward_progress / 10.0)
        
        # 3. 横向偏移：惩罚过大的横向移动（假设主要沿 x 轴行驶）
        lateral_deviation = torch.abs(positions[:, :, :, 1]).mean(dim=-1)  # (bs, K)
        lateral_penalty = torch.tanh(lateral_deviation / 2.0)
        
        # 组合交规奖励
        traffic_reward = (
            forward_reward 
            - 0.5 * smoothness_penalty 
            - 0.3 * lateral_penalty
        )
        
        return traffic_reward
    
    def compute_endpoint_diversity_penalty(
        self, 
        trajectories: torch.Tensor
    ) -> torch.Tensor:
        """
        计算终点离散度惩罚（鼓励生成多样但不过于分散的轨迹）
        Args:
            trajectories: (bs, K, T, 3) - K条采样轨迹
        Returns:
            penalty: (bs, K) - 终点离散度惩罚
        """
        bs, K, T, _ = trajectories.shape
        
        # 提取终点位置
        endpoints = trajectories[:, :, -1, :2]  # (bs, K, 2)
        
        # 计算每条轨迹终点到组内所有终点的平均距离
        # 扩展维度进行两两比较
        endpoints_i = endpoints.unsqueeze(2)  # (bs, K, 1, 2)
        endpoints_j = endpoints.unsqueeze(1)  # (bs, 1, K, 2)
        
        # 计算两两距离
        pairwise_distances = torch.norm(
            endpoints_i - endpoints_j, 
            dim=-1
        )  # (bs, K, K)
        
        # 计算每条轨迹到其他轨迹的平均距离
        # 排除自己（对角线）
        mask = ~torch.eye(K, dtype=torch.bool, device=trajectories.device)
        mask = mask.unsqueeze(0).expand(bs, K, K)
        
        avg_distances = (pairwise_distances * mask).sum(dim=-1) / (K - 1)  # (bs, K)
        
        # 惩罚：终点过于分散的轨迹
        # 使用方差作为离散度度量
        diversity_penalty = -avg_distances
        
        return diversity_penalty
    
    def _compute_curvature(self, positions: torch.Tensor) -> torch.Tensor:
        """
        计算轨迹曲率
        Args:
            positions: (bs, K, T, 2)
        Returns:
            curvature: (bs, K, T-2)
        """
        # 使用三点法估计曲率
        p1 = positions[:, :, :-2, :]  # (bs, K, T-2, 2)
        p2 = positions[:, :, 1:-1, :]
        p3 = positions[:, :, 2:, :]
        
        # 计算向量
        v1 = p2 - p1
        v2 = p3 - p2
        
        # 计算角度变化（叉积）
        cross_product = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
        
        # 归一化
        v1_norm = torch.norm(v1, dim=-1) + 1e-6
        v2_norm = torch.norm(v2, dim=-1) + 1e-6
        
        curvature = cross_product / (v1_norm * v2_norm)
        
        return curvature
    
    def compute_rewards(
        self,
        trajectories: torch.Tensor,
        expert_trajectory: torch.Tensor,
        features: Dict[str, torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算完整的 GRPO 奖励
        Args:
            trajectories: (bs, K, T, 3) - K条采样轨迹
            expert_trajectory: (bs, T, 3) - 专家轨迹
            features: 可选的场景特征
        Returns:
            total_rewards: (bs, K) - 总奖励
            reward_components: 各个奖励分量的字典
        """
        # 计算各个奖励分量
        similarity_reward = self.compute_similarity_reward(
            trajectories, expert_trajectory
        )
        kinematic_reward = self.compute_kinematic_feasibility(trajectories)
        traffic_reward = self.compute_traffic_rule_reward(trajectories, features)
        diversity_penalty = self.compute_endpoint_diversity_penalty(trajectories)
        
        # 组合总奖励
        total_rewards = (
            self.alpha * similarity_reward +
            self.beta * kinematic_reward +
            self.lambda_weight * traffic_reward +
            self.gamma * diversity_penalty
        )
        
        # 返回分量用于记录
        reward_components = {
            'similarity': similarity_reward,
            'kinematic': kinematic_reward,
            'traffic': traffic_reward,
            'diversity_penalty': diversity_penalty,
            'total': total_rewards
        }
        
        return total_rewards, reward_components
    
    def compute_advantages(
        self,
        rewards: torch.Tensor
    ) -> torch.Tensor:
        """
        计算组内相对优势
        Args:
            rewards: (bs, K) - K条轨迹的奖励
        Returns:
            advantages: (bs, K) - 优势值（已做标准化与裁剪）
        """
        # 1) 组内中心化：A(τk) = R(τk) - mean(R)
        mean_rewards = rewards.mean(dim=1, keepdim=True)  # (bs, 1)
        advantages = rewards - mean_rewards  # (bs, K)

        # 2) 每个 batch 内按标准差归一化，避免数值尺度过大或过小
        std_rewards = rewards.std(dim=1, keepdim=True)
        std_rewards = std_rewards + 1e-8
        advantages = advantages / std_rewards

        # 3) 裁剪优势，避免极端样本主导训练
        adv_clip = 5.0
        advantages = torch.clamp(advantages, -adv_clip, adv_clip)

        return advantages

