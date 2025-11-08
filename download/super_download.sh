#!/bin/bash
# 检测 tmux 是否安装
if ! command -v tmux &> /dev/null; then
    echo "tmux could not be found. Please install tmux to continue."
    exit 1
fi

# 创建临时下载目录
mkdir -p ./tmp_download


# 创建新的 tmux 会话
SESSION_NAME="download_session"
tmux new-session -d -s "$SESSION_NAME" -n "main_window"

# 定义函数：下载文件到 ./tmp_download
download_file_in_pane() {
    pane_target=$1
    url=$2
    filename=$3
    tmux send-keys -t "$pane_target" "echo Downloading $url as $filename...; aria2c -x 16 -s 16 -j 8 -d ./tmp_download -o '$filename' '$url'" C-m
}

# 定义函数：解压并同步数据
extract_and_sync_in_pane() {
    tar_file=$1
    folder_name=$2

    # 当前逻辑：解压并保留 .tgz
    tmux send-keys -t "$SESSION_NAME" "echo 'Extracting $tar_file...'; tar -xzf '$tar_file' -C ./tmp_download" C-m

    # 同步解压后的文件到 trainval_sensor_blobs/trainval
    tmux send-keys -t "$SESSION_NAME" "echo Syncing files from $folder_name to trainval_sensor_blobs/trainval...; rsync -rv ./tmp_download/$folder_name/ ./trainval_sensor_blobs/trainval" C-m

    # 清理临时解压目录
    tmux send-keys -t "$SESSION_NAME" "echo Cleaning up $folder_name...; rm -rf ./tmp_download/$folder_name" C-m
}

# 定义函数：处理单个 split（下载 current 与 history）
process_split_in_pane() {
    split=$1
    current_pane=$2

    file_name_current="navtrain_current_${split}.tgz"
    file_name_history="navtrain_history_${split}.tgz"

    # 下载 current 包
    download_file_in_pane "$current_pane" "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_current_${split}.tgz" "$file_name_current"
    
    # 水平分屏，新面板处理 history 包
    history_pane=$(tmux split-window -h -t "$current_pane" -P -F "#{pane_id}")
    
    # 下载 history 包
    download_file_in_pane "$history_pane" "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_history_${split}.tgz" "$file_name_history"
    
    # 返回新创建的 history 面板，作为下一个 split 的起始面板
    echo "$history_pane"
}

# # 新建窗口处理 OpenScene 元数据
# tmux new-window -t "$SESSION_NAME" -n "openscene"

# download_file_in_pane "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz" "openscene_metadata_trainval.tgz"

# # 解压并保留 openscene_metadata_trainval.tgz
# # tmux send-keys -t "$SESSION_NAME" "echo 'Extracting OpenScene metadata...'; tar -xzf ./tmp_download/openscene_metadata_trainval.tgz -C ./tmp_download; mv ./tmp_download/openscene-v1.1/meta_datas trainval_navsim_logs; rm -rf ./tmp_download/openscene-v1.1" C-m

# # 创建目标目录
# mkdir -p trainval_sensor_blobs/trainval

# 创建目标目录
mkdir -p trainval_sensor_blobs/trainval

# 获取初始窗口和面板ID
WINDOW_NAME="main_window"
current_pane=$(tmux list-panes -t "$SESSION_NAME:$WINDOW_NAME" -F "#{pane_id}" | head -n 1)

# 循环处理 split 1..4，所有面板都在同一个窗口
# 建议每次下载 8 个文件（4个current，4个history），太多可能容易崩掉
# 手动替换{}中的内容 1..4/ 5..8/ ....../ 29..32
for split in {1..4}; do
    # 处理当前 split，返回新创建的 history 面板
    current_pane=$(process_split_in_pane "$split" "$current_pane")
    
    # 如果是最后一个 split，不需要再分割，否则为下一个 split 准备面板
    if [ $split -lt 4 ]; then
        # 垂直分割，为下一个 split 创建新面板
        current_pane=$(tmux split-window -v -t "$current_pane" -P -F "#{pane_id}")
    fi
done

# 调整布局，使所有面板均匀分布
tmux select-layout -t "$SESSION_NAME:$WINDOW_NAME" tiled

# 附着到 tmux 会话，实时查看执行情况
tmux attach-session -t "$SESSION_NAME"

