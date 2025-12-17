"""
配置加载工具
"""

from typing import Any, Dict, Optional
from pathlib import Path
import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载 YAML 配置文件。
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def get_nested(config: Dict, *keys, default: Any = None) -> Any:
    """
    获取嵌套配置值。
    
    Args:
        config: 配置字典
        *keys: 键路径
        default: 默认值
        
    Returns:
        配置值
    """
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    递归合并配置（override 覆盖 base）。
    
    Args:
        base: 基础配置
        override: 覆盖配置
        
    Returns:
        合并后的配置
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


class Config:
    """配置类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置。
        
        Args:
            config_path: 可选的配置文件路径
        """
        self._config = {}
        
        if config_path:
            self.load(config_path)
    
    def load(self, config_path: str):
        """加载配置文件"""
        self._config = load_config(config_path)
    
    def get(self, *keys, default: Any = None) -> Any:
        """获取配置值"""
        return get_nested(self._config, *keys, default=default)
    
    def __getitem__(self, key: str) -> Any:
        return self._config.get(key)
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return self._config.copy()
