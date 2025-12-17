"""pytest 配置和共享 fixtures"""
import numpy as np
import pytest
from pathlib import Path


@pytest.fixture
def sample_image():
    """生成测试用 640x480 RGB 图像"""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_gray_image():
    """生成测试用 640x480 灰度图像"""
    return np.random.randint(0, 255, (480, 640), dtype=np.uint8)


@pytest.fixture
def sample_face_crop():
    """生成测试用 112x112 人脸裁剪"""
    return np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)


@pytest.fixture
def sample_body_crop():
    """生成测试用 256x128 人体裁剪"""
    return np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)


@pytest.fixture
def sample_bbox():
    """生成有效边界框 [x1, y1, x2, y2]"""
    return np.array([100, 50, 200, 300], dtype=np.float32)


@pytest.fixture
def sample_face_bbox():
    """生成有效人脸边界框"""
    return np.array([120, 60, 180, 140], dtype=np.float32)


@pytest.fixture
def sample_body_bbox():
    """生成有效人体边界框"""
    return np.array([80, 40, 220, 420], dtype=np.float32)


@pytest.fixture
def sample_detections():
    """生成多个检测结果"""
    return [
        np.array([100, 50, 200, 300, 0.9], dtype=np.float32),
        np.array([300, 100, 400, 350, 0.85], dtype=np.float32),
        np.array([500, 80, 600, 380, 0.75], dtype=np.float32),
    ]


@pytest.fixture
def sample_face_embedding():
    """生成 128-d 人脸特征向量"""
    vec = np.random.randn(128).astype(np.float32)
    return vec / np.linalg.norm(vec)


@pytest.fixture
def sample_body_embedding():
    """生成 256-d 人体特征向量"""
    vec = np.random.randn(256).astype(np.float32)
    return vec / np.linalg.norm(vec)


@pytest.fixture
def sample_config():
    """返回测试配置"""
    return {
        'detector': {
            'face': {
                'input_size': [320, 240],
                'confidence_threshold': 0.7,
                'nms_threshold': 0.3,
            },
            'body': {
                'input_size': [320, 320],
                'confidence_threshold': 0.5,
                'nms_threshold': 0.45,
            },
        },
        'quality': {
            'face': {
                'weights': {'geometry': 0.35, 'clarity': 0.35, 'occlusion': 0.30},
                'min_size': 32,
            },
            'body': {
                'weights': {
                    'area_ratio': 0.25,
                    'completeness': 0.40,
                    'blur': 0.20,
                    'aspect_ratio': 0.15,
                },
            },
        },
        'feature': {
            'face': {'embedding_dim': 128},
            'body': {'embedding_dim': 256},
            'traditional': {
                'color_bins': 16,
                'lbp_points': 8,
                'lbp_radius': 1,
            },
        },
        'tracking': {
            'cascade': {
                'level1_threshold': 0.30,
                'level2_threshold': 0.50,
                'level3_threshold': 0.70,
                'min_face_quality': 0.7,
            },
            'kalman': {
                'gating_threshold': 9.488,
            },
            'manager': {
                'confirm_frames': 5,
                'short_term_lost': 15,
                'long_term_lost': 30,
            },
        },
    }


@pytest.fixture
def project_root():
    """返回项目根目录"""
    return Path(__file__).parent.parent


@pytest.fixture
def models_dir(project_root):
    """返回模型目录"""
    return project_root / 'models'
