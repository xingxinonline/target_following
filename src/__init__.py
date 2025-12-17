"""PiMCHIP-S300 多模态目标追踪系统"""
from src.tracker import MultiModalTracker
from src.data_types import Detection, Track, TrackState, TrackOutput

__version__ = "1.0.0"
__all__ = ['MultiModalTracker', 'Detection', 'Track', 'TrackState', 'TrackOutput']
