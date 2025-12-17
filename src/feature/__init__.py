"""特征提取模块"""
from src.feature.face_encoder import FaceEncoder
from src.feature.body_encoder import BodyEncoder
from src.feature.traditional import TraditionalFeatureExtractor

__all__ = ['FaceEncoder', 'BodyEncoder', 'TraditionalFeatureExtractor']
