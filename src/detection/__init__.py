"""检测模块"""

from src.detection.ultraface import UltraFaceDetector
from src.detection.yolo_fastest import YOLOFastestDetector

__all__ = ["UltraFaceDetector", "YOLOFastestDetector"]
