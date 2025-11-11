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

# # 预处理：缓存数据集特征
# if [ ! -d "$CACHE_PATH" ] || [ -z "$(ls -A "$CACHE_PATH" 2>/dev/null)" ]; then
#     echo "=========================================="
#     echo "缓存目录不存在或为空，开始执行 run_dataset_caching.py..."
#     echo "缓存路径: $CACHE_PATH"
#     echo "=========================================="

#     python -u navsim/planning/script/run_dataset_caching.py \
#         agent=diffusiondrive_agent \
#         experiment_name=training_diffusiondrive_agent \
#         train_test_split=navtrain \
#         cache_path="$CACHE_PATH" \
#         force_cache_computation=True \
#         agent.config.bkb_path="$RESNET_MODEL_PATH" \
#         agent.config.plan_anchor_path="$KMEANS_PATH"

#     if [ $? -ne 0 ]; then
#         echo "错误: 数据集缓存失败，请检查日志后重试。"
#         exit 1
#     fi

#     echo "=========================================="
#     echo "数据集缓存完成！"
#     echo "=========================================="
# else
#     echo "=========================================="
#     echo "检测到已有缓存，跳过 run_dataset_caching.py。"
#     echo "缓存路径: $CACHE_PATH"
#     echo "=========================================="
# fi

# 使用 python 在当前环境中执行训练命令（使用缓存）
# if [ "$ENABLE_SWANLAB" = "1" ]; then
#     PYTHON_ARGS+=("swanlab.enable=True")
#     PYTHON_ARGS+=("swanlab.init.project=$SWANLAB_PROJECT")
#     if [ -n "$SWANLAB_RUN_NAME" ]; then
#         PYTHON_ARGS+=("swanlab.init.run_name=$SWANLAB_RUN_NAME")
#     fi
#     if [ -n "$SWANLAB_EXPERIMENT_NAME" ]; then
#         PYTHON_ARGS+=("swanlab.init.experiment_name=$SWANLAB_EXPERIMENT_NAME")
#     fi
# fi
DATETIME=$(date +%Y.%m.%d.%H.%M.%S)
echo "开始训练（使用缓存特征）..."
python -u navsim/planning/script/run_training.py \
    agent=diffusiondrive_agent \
    experiment_name=training_diffusiondrive_agent_$DATETIME \
    train_test_split=navtrain \
    split=trainval \
    trainer.params.max_epochs=100 \
    cache_path="$CACHE_PATH" \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    agent.config.bkb_path="$RESNET_MODEL_PATH" \
    agent.config.plan_anchor_path="$KMEANS_PATH" \
    swanlab.enable=True \
    swanlab.init.project=DiffusionDrive \
    swanlab.init.run_name=training_diffusiondrive_agent_$DATETIME \
    swanlab.init.experiment_name=training_diffusiondrive_agent_$DATETIME
    # agent.checkpoint_path=/home/kun/code/DiffusionDrive/data/checkpoints/diffusiondrive_navsim_88p1_PDMS
