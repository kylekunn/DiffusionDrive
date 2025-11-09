#!/bin/bash

# 不使用 set -e，因为我们手动处理错误和重试

# 检查 aria2c 是否安装
if ! command -v aria2c &> /dev/null; then
    echo "错误: aria2c 未安装，请先安装 aria2c"
    echo "安装方法: sudo apt-get install aria2 或 conda install -c conda-forge aria2"
    exit 1
fi

# 创建临时下载目录
mkdir -p ./tmp_download
mkdir -p trainval_sensor_blobs/trainval

# 检查文件是否已存在且完整
check_file_exists() {
    file_path=$1
    min_size_mb=1  # 最小文件大小（MB），小于此值认为文件不完整
    
    if [ ! -f "$file_path" ]; then
        return 1  # 文件不存在
    fi
    
    # 检查文件大小
    file_size=$(stat -f%z "$file_path" 2>/dev/null || stat -c%s "$file_path" 2>/dev/null)
    if [ -z "$file_size" ] || [ "$file_size" -eq 0 ]; then
        echo "文件大小为0，需要重新下载"
        return 1
    fi
    
    # 转换为MB并检查
    file_size_mb=$((file_size / 1024 / 1024))
    if [ "$file_size_mb" -lt "$min_size_mb" ]; then
        echo "文件大小异常（${file_size_mb}MB < ${min_size_mb}MB），需要重新下载"
        return 1
    fi
    
    # 尝试测试解压以验证文件完整性（只检查，不解压）
    if tar -tzf "$file_path" >/dev/null 2>&1; then
        echo "文件已存在且完整（${file_size_mb}MB）: $(basename "$file_path")"
        return 0
    else
        echo "文件存在但可能损坏（无法解压），需要重新下载"
        return 1
    fi
}

# 下载函数，带重试机制
download_file() {
    url=$1
    filename=$2
    output_path="./tmp_download/$filename"
    max_retries=5
    retry_count=0
    
    # 检查文件是否已存在且完整
    if check_file_exists "$output_path"; then
        return 0
    fi
    
    # 如果文件存在但不完整，删除它
    if [ -f "$output_path" ]; then
        echo "删除不完整的文件: $filename"
        rm -f "$output_path"
    fi
    
    while [ $retry_count -lt $max_retries ]; do
        echo "[尝试 $((retry_count + 1))/$max_retries] 下载: $filename"
        
        # 使用 aria2c 下载
        if aria2c --auto-file-renaming=false --check-certificate=false \
            -x 16 -s 64 -j 8 -d ./tmp_download -o "$filename" "$url" 2>&1; then
            # 验证下载的文件
            if check_file_exists "$output_path"; then
                echo "✓ 下载成功: $filename"
                return 0
            else
                echo "下载的文件验证失败，删除并重试..."
                rm -f "$output_path"
            fi
        else
            rm -f "$output_path"
        fi
        
        retry_count=$((retry_count + 1))
        if [ $retry_count -lt $max_retries ]; then
            echo "✗ 下载失败，等待 10 秒后重试..."
            sleep 10
        fi
    done
    
    echo "✗ 下载失败（已重试 $max_retries 次）: $filename"
    return 1
}

# 解压并同步函数
extract_and_sync() {
    tar_file=$1
    folder_name=$2
    
    if [ ! -f "$tar_file" ]; then
        echo "错误: 文件不存在: $tar_file"
        return 1
    fi
    
    echo "解压: $tar_file"
    if ! tar -xzf "$tar_file" -C ./tmp_download; then
        echo "错误: 解压失败: $tar_file"
        return 1
    fi
    
    echo "同步文件从 $folder_name 到 trainval_sensor_blobs/trainval..."
    if [ -d "./tmp_download/$folder_name" ]; then
        rsync -rv "./tmp_download/$folder_name/" ./trainval_sensor_blobs/trainval
        echo "清理: $folder_name"
        rm -rf "./tmp_download/$folder_name"
    else
        echo "警告: 目录不存在: ./tmp_download/$folder_name"
    fi
    
    # 删除压缩包以节省空间
    rm -f "$tar_file"
    return 0
}

# 主下载循环，带自动重启机制
download_all_files() {
    failed_count=0
    total_files=64  # 32个current + 32个history
    completed_files=0
    
    echo "=== 开始下载 NAVSIM 数据集 ==="
    echo "总共需要下载: $total_files 个文件"
    echo ""
    
    # 下载所有 current 文件
    for split in {1..32}; do
        file_name="navtrain_current_${split}.tgz"
        url="https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_current_${split}.tgz"
        
        if download_file "$url" "$file_name"; then
            completed_files=$((completed_files + 1))
        else
            failed_count=$((failed_count + 1))
        fi
        echo "[进度: $completed_files/$total_files]"
        echo ""
    done
    
    # 下载所有 history 文件
    for split in {1..32}; do
        file_name="navtrain_history_${split}.tgz"
        url="https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_history_${split}.tgz"
        
        if download_file "$url" "$file_name"; then
            completed_files=$((completed_files + 1))
        else
            failed_count=$((failed_count + 1))
        fi
        echo "[进度: $completed_files/$total_files]"
        echo ""
    done
    
    # 返回结果
    if [ $failed_count -gt 0 ]; then
        echo "失败的文件数量: $failed_count"
        return 1
    else
        echo "所有文件下载完成！"
        return 0
    fi
}

# 解压所有已下载的文件
extract_all_files() {
    echo ""
    echo "=== 开始解压文件 ==="
    
    # # 解压 current 文件
    # for split in {2..32}; do
    #     file_name="navtrain_current_${split}.tgz"
    #     tar_file="./tmp_download/$file_name"
        
    #     if [ -f "$tar_file" ]; then
    #         extract_and_sync "$tar_file" "navtrain_current_${split}"
    #     fi
    # done
    
    # 解压 history 文件
    for split in {2..32}; do
        file_name="navtrain_history_${split}.tgz"
        tar_file="./tmp_download/$file_name"
        
        if [ -f "$tar_file" ]; then
            extract_and_sync "$tar_file" "navtrain_history_${split}"
        fi
    done
    
    echo "所有文件解压完成！"
}

# 主循环：如果下载失败，自动重启
# while true; do
#     if download_all_files; then
#         echo ""
#         echo "=== 所有文件下载成功！==="
#         break
#     else
#         echo ""
#         echo "=== 部分文件下载失败，10秒后自动重试 ==="
#         sleep 10
#         echo "重新开始下载..."
#         echo ""
#     fi
# done

# 解压所有文件
extract_all_files

# 清理临时目录
# rm -rf ./tmp_download

echo ""
echo "=== 下载和解压全部完成！==="
