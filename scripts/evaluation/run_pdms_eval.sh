#!/bin/bash

# 设置环境变量
RESNET_MODEL_PATH="/home/kun/code/DiffusionDrive/data/resnet34.a1_in1k/pytorch_model.bin"
KMEANS_PATH="/home/kun/code/DiffusionDrive/data/kmeans_navsim_traj_20.npy"
export OPENSCENE_DATA_ROOT="/home/kun/code/DiffusionDrive/data"
export NAVSIM_EXP_ROOT="/home/kun/code/DiffusionDrive/experiments"
CACHE_PATH="/home/kun/code/DiffusionDrive/data/cache_mined"
MAP_ROOT="/home/kun/code/DiffusionDrive/data/maps"

# 预训练模型路径（必须提供）
# 这是标准训练得到的模型，将作为 GRPO 微调的起点
# PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/data/checkpoints/diffusiondrive_navsim_88p1_PDMS"
PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/experiments/grpo_diffusiondrive_2025.11.16.08.21.03/2025.11.16.08.21.19/lightning_logs/version_0/checkpoints/epoch5-step532.ckpt"
# PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/data/checkpoints/my_ckpt"  # 预训练from scrach
# PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/data/checkpoints/epoch5-step532.ckpt"  # grpo_diffusiondrive_2025.11.15.19.27.03

# 抑制 OpenSSL 3.x legacy provider 警告
export PYTHONWARNINGS="ignore::UserWarning"

mkdir -p $NAVSIM_EXP_ROOT
export NUPLAN_MAPS_ROOT="$MAP_ROOT"

# 切换到项目根目录
cd /home/kun/code/DiffusionDrive

python navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=diffusiondrive_agent \
        worker=ray_distributed \
        agent.checkpoint_path=$PRETRAINED_CHECKPOINT \
        agent.config.bkb_path="$RESNET_MODEL_PATH" \
        agent.config.plan_anchor_path="$KMEANS_PATH" \
        experiment_name=diffusiondrive_agent_eval