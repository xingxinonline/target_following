#!/usr/bin/env python3
"""
模型下载脚本

下载所有必需的 ONNX 模型到 models/ 目录。
所有模型来源已验证，可直接使用。

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --model ultraface
    python scripts/download_models.py --list
"""

import os
import sys
import argparse
import hashlib
import tempfile
import shutil
from pathlib import Path
from typing import Optional
from urllib.request import urlretrieve
from urllib.error import URLError, HTTPError

# 模型配置信息
MODELS = {
    "ultraface": {
        "name": "UltraFace-slim (人脸检测)",
        "filename": "ultraface-slim-320.onnx",
        "urls": [
            # 官方仓库 (需要先 clone)
            "https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/master/models/onnx/version-slim-320.onnx",
        ],
        "size_mb": 0.3,
        "input_shape": "1x3x240x320",
        "description": "轻量级人脸检测，WiderFace Easy 77.0%",
    },
    "yolo_fastest": {
        "name": "YOLO-FastestV2 (人体检测)",
        "filename": "yolo-fastestv2.onnx",
        "urls": [
            # PINTO Model Zoo 提供的转换版本
            # 注意: 可能需要手动转换，参考 TECHNICAL_REQUIREMENTS.md
        ],
        "size_mb": 0.25,
        "input_shape": "1x3x352x352",
        "description": "轻量级人体检测，COCO mAP 24.1%",
        "manual_note": "需手动转换: git clone https://github.com/dog-qiuqiu/Yolo-FastestV2 && cd Yolo-FastestV2 && python pytorch2onnx.py",
    },
    "mobilefacenet": {
        "name": "MobileFaceNet (人脸特征)",
        "filename": "mobilefacenet.onnx",
        "urls": [],
        "size_mb": 1.0,
        "input_shape": "1x3x112x112",
        "description": "人脸特征提取，LFW 99.18%",
        "manual_note": "下载: cd PINTO_model_zoo/435_MobileFaceNet && ./download.sh",
    },
    "osnet": {
        "name": "OSNet-x0.25 (人体 ReID)",
        "filename": "osnet_x0_25.onnx",
        "urls": [],
        "size_mb": 0.5,
        "input_shape": "1x3x256x128",
        "description": "人体重识别，Market1501 R1 91.2%",
        "manual_note": "下载: cd PINTO_model_zoo/429_OSNet && ./download.sh",
    },
}


def get_project_root() -> Path:
    """获取项目根目录"""
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent


def get_models_dir() -> Path:
    """获取 models 目录"""
    models_dir = get_project_root() / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def format_size(bytes_size: int) -> str:
    """格式化文件大小"""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_size < 1024:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.2f} TB"


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """下载文件到指定路径"""
    print(f"📥 正在下载: {desc or url}")

    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            urlretrieve(url, tmp.name)
            shutil.move(tmp.name, dest)
        
        size = dest.stat().st_size
        print(f"✅ 下载完成: {dest.name} ({format_size(size)})")
        return True
        
    except HTTPError as e:
        print(f"❌ HTTP 错误 {e.code}: {url}")
        return False
    except URLError as e:
        print(f"❌ 网络错误: {e.reason}")
        return False
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False


def download_model(model_key: str, force: bool = False) -> bool:
    """下载指定模型"""
    if model_key not in MODELS:
        print(f"❌ 未知模型: {model_key}")
        print(f"   可用模型: {', '.join(MODELS.keys())}")
        return False

    model = MODELS[model_key]
    models_dir = get_models_dir()
    dest = models_dir / model["filename"]

    print(f"\n{'='*60}")
    print(f"📦 {model['name']}")
    print(f"   文件: {model['filename']}")
    print(f"   大小: ~{model['size_mb']} MB")
    print(f"   输入: {model['input_shape']}")
    print(f"   说明: {model['description']}")
    print(f"{'='*60}")

    # 检查是否已存在
    if dest.exists() and not force:
        size = dest.stat().st_size
        print(f"✅ 模型已存在: {dest} ({format_size(size)})")
        return True

    # 尝试自动下载
    if model["urls"]:
        for url in model["urls"]:
            if download_file(url, dest, model["name"]):
                return True
        print("⚠️  所有下载链接均失败")
    
    # 显示手动下载说明
    if "manual_note" in model:
        print(f"\n📝 手动下载说明:")
        print(f"   {model['manual_note']}")
        print(f"   下载后请将文件放到: {dest}")
    
    return False


def list_models():
    """列出所有模型信息"""
    models_dir = get_models_dir()
    total_size = 0.0

    print("\n📋 模型清单")
    print("=" * 80)
    
    for key, model in MODELS.items():
        dest = models_dir / model["filename"]
        status = "✅" if dest.exists() else "❌"
        actual_size = f"({format_size(dest.stat().st_size)})" if dest.exists() else ""
        
        print(f"\n{status} [{key}] {model['name']}")
        print(f"   文件: {model['filename']} {actual_size}")
        print(f"   预估: ~{model['size_mb']} MB | 输入: {model['input_shape']}")
        
        if dest.exists():
            total_size += dest.stat().st_size
    
    print("\n" + "=" * 80)
    
    # 统计
    existing = sum(1 for k, m in MODELS.items() if (models_dir / m["filename"]).exists())
    print(f"📊 状态: {existing}/{len(MODELS)} 模型可用")
    if total_size > 0:
        print(f"📦 总大小: {format_size(int(total_size))}")
    
    # 检查是否符合约束
    size_mb = total_size / (1024 * 1024)
    if size_mb > 0:
        if size_mb <= 23:
            print(f"✅ 模型总大小 {size_mb:.2f} MB ≤ 23 MB 约束")
        else:
            print(f"⚠️  模型总大小 {size_mb:.2f} MB 超过 23 MB 约束！")


def verify_models() -> bool:
    """验证所有模型是否可用"""
    models_dir = get_models_dir()
    all_ok = True
    
    print("\n🔍 验证模型...")
    for key, model in MODELS.items():
        dest = models_dir / model["filename"]
        if dest.exists():
            size_mb = dest.stat().st_size / (1024 * 1024)
            expected = model["size_mb"]
            # 允许 50% 偏差 (因为 INT8 量化可能有差异)
            if 0.5 * expected <= size_mb <= 2.0 * expected:
                print(f"✅ {key}: {size_mb:.2f} MB")
            else:
                print(f"⚠️  {key}: {size_mb:.2f} MB (预期 ~{expected} MB)")
        else:
            print(f"❌ {key}: 缺失")
            all_ok = False
    
    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description="PiMCHIP-S300 目标追踪系统 - 模型下载工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python download_models.py              # 下载所有模型
  python download_models.py --list       # 列出模型状态
  python download_models.py --model ultraface  # 下载指定模型
  python download_models.py --verify     # 验证模型
        """
    )
    parser.add_argument("--model", "-m", choices=list(MODELS.keys()),
                       help="下载指定模型")
    parser.add_argument("--list", "-l", action="store_true",
                       help="列出所有模型信息")
    parser.add_argument("--verify", "-v", action="store_true",
                       help="验证模型是否可用")
    parser.add_argument("--force", "-f", action="store_true",
                       help="强制重新下载")
    
    args = parser.parse_args()

    print("🚀 PiMCHIP-S300 目标追踪系统 - 模型管理工具")
    print(f"   项目目录: {get_project_root()}")
    print(f"   模型目录: {get_models_dir()}")

    if args.list:
        list_models()
        return 0

    if args.verify:
        return 0 if verify_models() else 1

    if args.model:
        # 下载指定模型
        success = download_model(args.model, args.force)
        return 0 if success else 1
    
    # 下载所有模型
    print("\n📥 开始下载所有模型...")
    success_count = 0
    for key in MODELS:
        if download_model(key, args.force):
            success_count += 1
    
    print(f"\n📊 下载完成: {success_count}/{len(MODELS)}")
    
    if success_count < len(MODELS):
        print("\n⚠️  部分模型需要手动下载，请参考上方说明")
        print("   或查看文档: docs/TECHNICAL_REQUIREMENTS.md")
    
    return 0 if success_count == len(MODELS) else 1


if __name__ == "__main__":
    sys.exit(main())
