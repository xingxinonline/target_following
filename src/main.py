"""
主入口模块
"""

import argparse
from typing import Optional

from src.utils.config import load_config
from src.utils.logger import setup_logger


def main(config_path: Optional[str] = None):
    """
    主函数。
    
    Args:
        config_path: 配置文件路径
    """
    # 加载配置
    if config_path:
        config = load_config(config_path)
    else:
        config = {}
    
    # 设置日志
    log_config = config.get('logging', {})
    logger = setup_logger(
        name="tracker",
        level=log_config.get('level', 'INFO'),
        log_file=log_config.get('file'),
        format_string=log_config.get('format')
    )
    
    logger.info("PiMCHIP-S300 多模态目标追踪系统 v1.0")
    logger.info(f"配置加载完成: {config_path}")
    
    # TODO: 实现主循环
    logger.info("系统初始化完成")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PiMCHIP-S300 多模态目标追踪系统"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="配置文件路径"
    )
    
    args = parser.parse_args()
    main(args.config)
