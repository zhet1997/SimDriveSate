#!/bin/bash

# SimDriveSate 包重装脚本（高级版）
# 支持指定 Python 环境，用于卸载并重新安装 simdrivesate 包

set -e  # 遇到错误时退出

# 默认参数
PYTHON_CMD=""
FORCE_REINSTALL=false
CLEAN_CACHE=true
VERBOSE=false

# 帮助信息
show_help() {
    echo "SimDriveSate 包重装脚本（高级版）"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -p, --python PATH     指定 Python 解释器路径"
    echo "  -f, --force           强制重新安装（即使包未安装）"
    echo "  -c, --no-clean        不清理 pip 缓存"
    echo "  -v, --verbose         显示详细输出"
    echo "  -h, --help            显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  $0                                    # 使用默认 Python"
    echo "  $0 -p /data/wqn/env/dit3d_backup/bin/python  # 使用指定环境"
    echo "  $0 -f -v                             # 强制重装并显示详细信息"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--python)
            PYTHON_CMD="$2"
            shift 2
            ;;
        -f|--force)
            FORCE_REINSTALL=true
            shift
            ;;
        -c|--no-clean)
            CLEAN_CACHE=false
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "未知选项: $1"
            show_help
            exit 1
            ;;
    esac
done

echo "============================================================"
echo "SimDriveSate 包重装脚本（高级版）"
echo "============================================================"

# 检查是否在正确的目录中
if [ ! -f "setup.py" ] || [ ! -f "simdrivesate/__init__.py" ]; then
    echo "❌ 错误: 请在 SimDriveSate 项目根目录中运行此脚本"
    echo "   当前目录: $(pwd)"
    echo "   请确保存在 setup.py 和 simdrivesate/ 目录"
    exit 1
fi

echo "✓ 当前目录: $(pwd)"
echo "✓ 检测到 setup.py 和 simdrivesate/ 目录"

# 确定 Python 解释器
if [ -z "$PYTHON_CMD" ]; then
    echo ""
    echo "1. 自动检测 Python 环境..."
    if command -v python3 &> /dev/null; then
        PYTHON_CMD="python3"
    elif command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        echo "❌ 错误: 未找到 Python 解释器"
        echo "   请使用 -p 参数指定 Python 路径"
        exit 1
    fi
else
    echo ""
    echo "1. 使用指定的 Python 环境..."
    if [ ! -f "$PYTHON_CMD" ]; then
        echo "❌ 错误: 指定的 Python 解释器不存在: $PYTHON_CMD"
        exit 1
    fi
fi

echo "✓ 使用 Python 解释器: $PYTHON_CMD"
echo "✓ Python 版本: $($PYTHON_CMD --version)"

# 检查 pip
echo ""
echo "2. 检查 pip..."
if ! $PYTHON_CMD -m pip --version &> /dev/null; then
    echo "❌ 错误: pip 不可用"
    exit 1
fi
echo "✓ pip 可用"

# 检查包是否已安装
echo ""
echo "3. 检查现有安装..."
PACKAGE_INSTALLED=false
if $PYTHON_CMD -m pip show simdrivesate &> /dev/null; then
    PACKAGE_INSTALLED=true
    echo "✓ 发现已安装的 simdrivesate 包"
    if [ "$VERBOSE" = true ]; then
        echo "   安装信息:"
        $PYTHON_CMD -m pip show simdrivesate | sed 's/^/   /'
    fi
else
    echo "✓ 未发现已安装的 simdrivesate 包"
fi

# 卸载现有包
if [ "$PACKAGE_INSTALLED" = true ] || [ "$FORCE_REINSTALL" = true ]; then
    echo ""
    echo "4. 卸载现有的 simdrivesate 包..."
    if [ "$PACKAGE_INSTALLED" = true ]; then
        echo "   正在卸载..."
        $PYTHON_CMD -m pip uninstall simdrivesate -y
        echo "   ✓ 卸载完成"
    else
        echo "   ✓ 包未安装，跳过卸载"
    fi
else
    echo ""
    echo "4. 跳过卸载（包未安装且未强制重装）"
fi

# 清理缓存
if [ "$CLEAN_CACHE" = true ]; then
    echo ""
    echo "5. 清理缓存..."
    if [ "$VERBOSE" = true ]; then
        $PYTHON_CMD -m pip cache purge
    else
        $PYTHON_CMD -m pip cache purge 2>/dev/null || true
    fi
    echo "   ✓ 缓存清理完成"
else
    echo ""
    echo "5. 跳过缓存清理"
fi

# 重新安装包
echo ""
echo "6. 重新安装 simdrivesate 包..."
echo "   正在以开发模式安装..."

if [ "$VERBOSE" = true ]; then
    $PYTHON_CMD -m pip install -e . -v
else
    $PYTHON_CMD -m pip install -e .
fi

if [ $? -eq 0 ]; then
    echo "   ✓ 安装成功"
else
    echo "   ❌ 安装失败"
    exit 1
fi

# 验证安装
echo ""
echo "7. 验证安装..."
if $PYTHON_CMD -c "import simdrivesate; print(f'版本: {simdrivesate.__version__}')" 2>/dev/null; then
    echo "   ✓ 包导入成功"
else
    echo "   ❌ 包导入失败"
    exit 1
fi

# 显示安装信息
echo ""
echo "8. 安装信息..."
$PYTHON_CMD -m pip show simdrivesate

echo ""
echo "============================================================"
echo "✅ SimDriveSate 包重装完成！"
echo "============================================================"
echo ""
echo "使用说明:"
echo "- 现在可以修改代码，修改后会自动生效（无需重新安装）"
echo "- 要测试包，可以运行: $PYTHON_CMD -c \"import simdrivesate; print('导入成功')\""
echo "- 要运行示例脚本，可以运行: $PYTHON_CMD examples/dataset_generation.py --help"
echo ""
echo "注意事项:"
echo "- 这是开发模式安装，代码修改会立即生效"
echo "- 如果需要完全重新安装，请删除 .egg-info 目录后重新运行此脚本"
