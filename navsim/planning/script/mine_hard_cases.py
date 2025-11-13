#!/usr/bin/env python3
"""
离线难例挖掘脚本
基于预训练模型对缓存数据集进行难例打分与筛选，将挑选出的样本复制到新的缓存目录，便于通过修改 CACHE_PATH 进行难例微调。
"""

from typing import Dict, Any, List, Tuple
from pathlib import Path
import os
import json
import shutil
import math
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import instantiate
from tqdm import tqdm

from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import CacheOnlyDataset
from navsim.agents.diffusiondrive.grpo_reward_computer import GRPORewardComputer


CONFIG_PATH = "config/training"
CONFIG_NAME = "hard_mining"


def _repeat_features(features: Dict[str, torch.Tensor], repeats: int) -> Dict[str, torch.Tensor]:
    repeated: Dict[str, torch.Tensor] = {}
    for k, v in features.items():
        if isinstance(v, torch.Tensor) and v.dim() > 0:
            repeated[k] = torch.repeat_interleave(v, repeats, dim=0)
        else:
            repeated[k] = v
    return repeated


@torch.no_grad()
def sample_trajectories_parallel(
    agent: AbstractAgent,
    features: Dict[str, torch.Tensor],
    num_samples: int,
    temperature: float = 2.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    使用并行方式对每个条件采样 K 条轨迹。
    Args:
        agent: 预测模型（TransfuserAgent）
        features: batched 特征 (B, ...)
        num_samples: K
        temperature: 采样噪声强度（仅用于为轨迹注入噪声，生成多样性）
    Returns:
        trajectories: (B, K, T, 3)
    """
    device = next(agent.parameters()).device
    K = int(num_samples)
    repeated = _repeat_features(features, repeats=K)
    amp_ctx = torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda", dtype=amp_dtype)
    with amp_ctx:
        outputs = agent(repeated, targets=None)  # (B*K, ...)
    traj = outputs["trajectory"]  # (B*K, T, 3)
    if temperature > 0:
        pos_noise = torch.randn_like(traj[..., :2], device=traj.device) * (1.0 * temperature)
        head_noise = torch.randn_like(traj[..., 2:3], device=traj.device) * (0.3 * temperature)
        traj[..., :2] = traj[..., :2] + pos_noise
        traj[..., 2:3] = traj[..., 2:3] + head_noise
    B = features["status_feature"].shape[0] if "status_feature" in features else list(features.values())[0].shape[0]
    T = traj.shape[1]
    return traj.view(B, K, T, 3).contiguous()


def compute_hardness_and_type(
    reward_components: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, List[str]]:
    """
    基于奖励分量计算难度分数与难例类型标签。
    分数：hardness = - mean(total_reward, dim=K)
    类型：由哪一项惩罚/误差贡献最大决定（similarity/kinematic/traffic/uncertainty）
    """
    # (B, K)
    similarity = reward_components["similarity"]
    kinematic = reward_components["kinematic"]
    traffic = reward_components["traffic"]
    diversity_penalty = reward_components["diversity_penalty"]  # 该项是负的平均距离，数值越小（更负）代表更分散
    total = reward_components["total"]

    # 硬度分数：总奖励越低越难
    hardness = -total.mean(dim=1)  # (B,)

    # 类型归因：看哪个“负向贡献”最大
    # 这里用负号将“惩罚大”转换为正的贡献值以比较
    contrib_sim = -similarity.mean(dim=1)          # ADE/FDE差
    contrib_kin = -kinematic.mean(dim=1)          # 运动学约束差
    contrib_trf = -traffic.mean(dim=1)            # 规则/平滑等差
    contrib_unc = -diversity_penalty.mean(dim=1)  # 采样离散度大（越分散越难）

    contribs = torch.stack([contrib_sim, contrib_kin, contrib_trf, contrib_unc], dim=1)  # (B, 4)
    idx = torch.argmax(contribs, dim=1).tolist()
    mapping = ["similarity", "kinematic", "traffic", "uncertainty"]
    types = [mapping[i] for i in idx]
    return hardness, types


def copy_selected_tokens(
    dataset: CacheOnlyDataset,
    selected_tokens: List[str],
    dest_cache_root: Path,
) -> None:
    """
    将选中的 token 的缓存样本复制到新的缓存目录（保持原有 <log>/<token> 结构）
    """
    dest_cache_root.mkdir(parents=True, exist_ok=True)
    # 通过 dataset 的内部映射拿到 token 的源路径
    valid_paths = dataset._valid_cache_paths  # type: ignore[attr-defined]
    for token in tqdm(selected_tokens, desc="Copy hard samples"):
        src_token_path: Path = valid_paths[token]
        log_name = src_token_path.parent.name
        dst_dir = dest_cache_root / log_name / token
        dst_dir.mkdir(parents=True, exist_ok=True)
        # 复制所有 .gz 文件
        for f in src_token_path.glob("*.gz"):
            shutil.copy2(str(f), str(dst_dir / f.name))


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    运行流程：
    1) 加载预训练 agent 与缓存数据集
    2) 批量并行采样K条轨迹，计算奖励分量
    3) 计算难度分数与类型，筛选Top难例
    4) 复制到新的缓存目录，并保存挖掘报告
    """
    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 优化推理能力
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # 读取挖掘相关参数（可通过 +mining.xxx 覆盖）
    mining_cfg = OmegaConf.to_container(cfg.get("mining", {}), resolve=True) or {}
    if not isinstance(mining_cfg, dict):
        mining_cfg = dict(mining_cfg)

    output_cache_path = mining_cfg.get("output_cache_path", None)
    if output_cache_path is None:
        # 默认放到原 cache 旁边
        output_cache_path = str(Path(cfg.cache_path).with_name(Path(cfg.cache_path).name + "_mined"))
    output_cache_path = str(output_cache_path)

    num_samples = int(mining_cfg.get("num_samples", cfg.grpo.trainer.num_samples))
    temperature = float(mining_cfg.get("temperature", cfg.grpo.trainer.temperature))
    batch_size = int(mining_cfg.get("batch_size", cfg.dataloader.params.batch_size))
    num_workers = int(mining_cfg.get("num_workers", cfg.dataloader.params.num_workers))
    top_percent = float(mining_cfg.get("top_percent", 0.1))  # 取最难的前10%
    max_samples = int(mining_cfg.get("max_samples", 0))  # 可选：最多保留多少条（0表示不限制）
    autocast_enable = bool(mining_cfg.get("autocast_enable", True))
    autocast_dtype_str = str(mining_cfg.get("autocast_dtype", "float16")).lower()
    autocast_dtype = torch.bfloat16 if autocast_dtype_str in ("bf16", "bfloat16") else torch.float16

    print(f"[Mining] cache_path={cfg.cache_path}")
    print(f"[Mining] output_cache_path={output_cache_path}")
    print(f"[Mining] K={num_samples}, temperature={temperature}, bs={batch_size}, workers={num_workers}")
    print(f"[Mining] top_percent={top_percent}, max_samples={max_samples}")
    print(f"[Mining] autocast={autocast_enable}, dtype={autocast_dtype_str}")

    # 1) 构建 Agent 并加载预训练权重
    max_epochs = cfg.trainer.params.get('max_epochs', 100)
    agent: AbstractAgent = instantiate(cfg.agent, max_epochs=max_epochs)
    agent = agent.to(device)
    agent.eval()
    if cfg.get('pretrained_checkpoint'):
        print(f"[Mining] 加载预训练权重: {cfg.pretrained_checkpoint}")
        checkpoint = torch.load(cfg.pretrained_checkpoint, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint)
        state_dict = {k.replace('agent.', ''): v for k, v in state_dict.items()}
        agent.load_state_dict(state_dict, strict=False)
        print("[Mining] 预训练权重加载完成")

    # 2) 构建数据集（缓存直读）
    train_logs = cfg.train_logs
    dataset = CacheOnlyDataset(
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=train_logs,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg.dataloader.params.get("pin_memory", True),
        prefetch_factor=cfg.dataloader.params.get("prefetch_factor", 2),
        persistent_workers=True if num_workers and num_workers > 0 else False,
        drop_last=False,
    )

    # 3) 奖励计算器（沿用 GRPO 的定义）
    rew_cfg = cfg.grpo.reward
    reward_computer = GRPORewardComputer(
        alpha=rew_cfg.alpha,
        beta=rew_cfg.beta,
        lambda_weight=rew_cfg.lambda_weight,
        gamma=rew_cfg.gamma,
        max_acceleration=rew_cfg.max_acceleration,
        max_steering_rate=rew_cfg.max_steering_rate,
        max_speed=rew_cfg.max_speed,
        dt=rew_cfg.dt,
    ).to(device)
    reward_computer.eval()

    # 4) 遍历数据计算难度分数
    tokens: List[str] = dataset.tokens  # 按顺序与 DataLoader（shuffle=False）一致
    all_scores: List[float] = []
    all_types: List[str] = []
    all_tokens: List[str] = []
    progress = tqdm(total=len(dataset), desc="Scoring hardness")
    seen = 0
    for batch_idx, (features, targets) in enumerate(dataloader):
        # 将 batch 切到设备
        features = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in features.items()}
        targets = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in targets.items()}

        # 推理加速：inference_mode + autocast
        with torch.inference_mode():
            amp_ctx = torch.cuda.amp.autocast(enabled=autocast_enable and device.type == "cuda", dtype=autocast_dtype)
            with amp_ctx:
                # 采样 K 条轨迹 (B, K, T, 3)
                trajectories = sample_trajectories_parallel(
                    agent=agent,
                    features=features,
                    num_samples=num_samples,
                    temperature=temperature,
                    use_amp=autocast_enable,
                    amp_dtype=autocast_dtype,
                )

                # 计算奖励分量
                rewards, reward_components = reward_computer.compute_rewards(
                    trajectories=trajectories,
                    expert_trajectory=targets["trajectory"],
                    features=features,
                )
        # 计算难度与类型
        hardness, types = compute_hardness_and_type(reward_components)

        bsz = trajectories.shape[0]
        batch_tokens = tokens[seen: seen + bsz]
        seen += bsz
        all_scores.extend(hardness.detach().cpu().tolist())
        all_types.extend(types)
        all_tokens.extend(batch_tokens)
        progress.update(bsz)
    progress.close()

    # 5) 选择 Top 难例
    num_total = len(all_tokens)
    keep = max(1, int(math.ceil(num_total * top_percent)))
    if max_samples and max_samples > 0:
        keep = min(keep, max_samples)

    order = sorted(range(num_total), key=lambda i: all_scores[i], reverse=True)
    selected_idx = order[:keep]
    selected_tokens = [all_tokens[i] for i in selected_idx]
    selected_scores = [all_scores[i] for i in selected_idx]
    selected_types = [all_types[i] for i in selected_idx]

    # 6) 复制样本到新缓存目录
    dest_cache_root = Path(output_cache_path)
    copy_selected_tokens(dataset, selected_tokens, dest_cache_root)

    # 7) 保存挖掘报告
    summary = []
    for tok, sc, ty in zip(selected_tokens, selected_scores, selected_types):
        summary.append({"token": tok, "hardness": float(sc), "type": ty})
    report_dir = dest_cache_root / "_mining_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "source_cache_path": str(cfg.cache_path),
            "output_cache_path": str(output_cache_path),
            "num_total": num_total,
            "num_selected": len(selected_tokens),
            "top_percent": top_percent,
            "num_samples_per_case": num_samples,
            "temperature": temperature,
            "batch_size": batch_size,
            "selected": summary,
        }, f, ensure_ascii=False, indent=2)

    print(f"[Mining] 完成！已将 {len(selected_tokens)}/{num_total} 条难例复制到: {output_cache_path}")
    print(f"[Mining] 报告路径: {report_dir / 'summary.json'}")


if __name__ == "__main__":
    main()


