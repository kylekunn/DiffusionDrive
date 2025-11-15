#!/bin/bash

# GRPO 微调训练脚本
# 用于基于 GRPO (Group Relative Policy Optimization) 微调 DiffusionDrive 模型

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
PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/data/checkpoints/my_ckpt"
# PRETRAINED_CHECKPOINT="/home/kun/code/DiffusionDrive/data/checkpoints/my_ckpt"

# 抑制 OpenSSL 3.x legacy provider 警告
export PYTHONWARNINGS="ignore::UserWarning"

mkdir -p $NAVSIM_EXP_ROOT
export NUPLAN_MAPS_ROOT="$MAP_ROOT"

# 切换到项目根目录
cd /home/kun/code/DiffusionDrive

# 生成时间戳
DATETIME=$(date +%Y.%m.%d.%H.%M.%S)

echo "=========================================="
echo "🚀 开始 GRPO 微调训练"
echo "=========================================="
echo "预训练模型: $PRETRAINED_CHECKPOINT"
echo "缓存路径: $CACHE_PATH"
echo "实验时间: $DATETIME"
echo "=========================================="

# 检查预训练模型是否存在
if [ ! -f "$PRETRAINED_CHECKPOINT" ]; then
    echo "❌ 错误: 预训练模型不存在: $PRETRAINED_CHECKPOINT"
    echo "请先运行标准训练脚本 (start_training.sh) 获得预训练模型"
    exit 1
fi

# 检查缓存是否存在
if [ ! -d "$CACHE_PATH" ] || [ -z "$(ls -A "$CACHE_PATH" 2>/dev/null)" ]; then
    echo "⚠️  警告: 缓存目录不存在或为空: $CACHE_PATH"
    echo "GRPO 训练需要预先缓存的数据"
    echo "请先运行数据缓存脚本或标准训练脚本生成缓存"
    exit 1
fi

# 执行 GRPO 训练
HYDRA_FULL_ERROR=1 python -u navsim/planning/script/run_grpo_training.py \
    agent=diffusiondrive_agent \
    experiment_name=grpo_diffusiondrive_$DATETIME \
    train_test_split=navtrain \
    split=trainval \
    cache_path="$CACHE_PATH" \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    agent.config.bkb_path="$RESNET_MODEL_PATH" \
    agent.config.plan_anchor_path="$KMEANS_PATH" \
    agent.lr=0.0001 \
    pretrained_checkpoint="$PRETRAINED_CHECKPOINT" \
    swanlab.enable=True \
    swanlab.init.project="DiffusionDrive-GRPO" \
    swanlab.init.run_name="grpo_$DATETIME" \
    swanlab.init.experiment_name="grpo_$DATETIME" \
    wandb.enable=True \
    wandb.init.name="grpo_$DATETIME" \
    grpo.reward.alpha=2.0 \
    grpo.reward.beta=1.0 \
    grpo.reward.lambda_weight=0.5 \
    grpo.reward.gamma=0.5 \
    grpo.trainer.temperature=2.0 \
    grpo.trainer.clip_grad_norm=1.0 \
    grpo.trainer.kl_coef=0.1 \
    grpo.trainer.num_samples=6 \
    dataloader.params.batch_size=6 \
    dataloader.params.num_workers=8 \
    grpo.trainer.accumulation_steps=16 \
    trainer.params.limit_val_batches=0 \
    trainer.params.strategy=ddp \
    trainer.params.precision=32 \
    trainer.params.max_epochs=50
    # 过拟合实验
    # trainer.params.max_epochs=200 \
    # +debug_train_size=100 \
    # grpo.trainer.kl_coef=0.0 \
    # grpo.trainer.num_samples=1 

if [ $? -eq 0 ]; then
    echo "=========================================="
    echo "✅ GRPO 微调训练完成！"
    echo "实验路径: $NAVSIM_EXP_ROOT/grpo_diffusiondrive_$DATETIME"
    echo "=========================================="
else
    echo "=========================================="
    echo "❌ GRPO 训练失败，请检查日志"
    echo "=========================================="
    exit 1
fi

