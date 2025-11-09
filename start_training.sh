#!/bin/bash

# 设置环境变量
RESNET_MODEL_PATH="/home/kun/code/DiffusionDrive/data/resnet34.a1_in1k/pytorch_model.bin"
KMEANS_PATH="/home/kun/code/DiffusionDrive/data/kmeans_navsim_traj_20.npy"
export OPENSCENE_DATA_ROOT="/home/kun/code/DiffusionDrive/data"
export NAVSIM_EXP_ROOT="/home/kun/code/DiffusionDrive/experiments"
CACHE_PATH="/home/kun/code/DiffusionDrive/data/cache"
MAP_ROOT="/home/kun/code/DiffusionDrive/data/maps"

# 抑制 OpenSSL 3.x legacy provider 警告（不影响功能）
export PYTHONWARNINGS="ignore::UserWarning"

mkdir -p $NAVSIM_EXP_ROOT

export NUPLAN_MAPS_ROOT="$MAP_ROOT"

# 切换到项目根目录
cd /home/kun/code/DiffusionDrive

# 使用 conda run 在 carla 环境中执行训练命令
# 不使用缓存：设置 use_cache_without_dataset=False 和 cache_path=null
echo "开始训练（不使用缓存，实时计算特征）..."
python navsim/planning/script/run_training.py \
    agent=diffusiondrive_agent \
    experiment_name=training_diffusiondrive_agent \
    train_test_split=navtrain \
    split=trainval \
    trainer.params.max_epochs=100 \
    cache_path=null \
    use_cache_without_dataset=False \
    force_cache_computation=False \
    agent.config.bkb_path="$RESNET_MODEL_PATH" \
    agent.config.plan_anchor_path="$KMEANS_PATH"
