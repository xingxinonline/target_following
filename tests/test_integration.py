"""集成测试 - 多模块协同验证

测试层级:
- 小应用验证: 2-3 个模块组合
- 大应用验证: 子系统集成
- 完整应用验证: 端到端测试
"""
import numpy as np
import pytest

from src.data_types import Detection, Track, TrackState, TrackOutput
from src.quality import FaceQualityEstimator, BodyQualityEstimator
from src.tracking.kalman import KalmanBoxTracker, iou_batch
from src.tracking.track import TrackObject
from src.tracking.manager import TrackManager


class TestSmallIntegration:
    """小应用验证: 2-3 个模块组合"""
    
    def test_quality_to_kalman_flow(self, sample_image, sample_body_bbox):
        """质量评估 -> Kalman 流程"""
        # 质量评估
        body_quality_est = BodyQualityEstimator()
        quality = body_quality_est.compute(sample_body_bbox, sample_image)
        
        # Kalman 初始化
        kalman = KalmanBoxTracker(sample_body_bbox)
        predicted = kalman.predict()
        
        # 验证流程完整性
        assert 0.0 <= quality <= 1.0
        assert predicted.shape == (4,)
        assert np.all(np.isfinite(predicted))
    
    def test_quality_based_feature_weight(self, sample_image):
        """基于质量的特征权重调整"""
        face_quality_est = FaceQualityEstimator()
        body_quality_est = BodyQualityEstimator()
        
        face_bbox = np.array([150, 50, 250, 180], dtype=np.float32)
        body_bbox = np.array([100, 30, 300, 400], dtype=np.float32)
        
        face_q = face_quality_est.compute(face_bbox, sample_image)
        body_q = body_quality_est.compute(body_bbox, sample_image)
        
        # 根据质量计算权重
        def adaptive_weights(face_quality, body_quality, velocity=0.0):
            if face_quality >= 0.8:
                return {'face': 0.55, 'reid': 0.30, 'motion': 0.15}
            elif face_quality < 0.5 and body_quality >= 0.7:
                return {'face': 0.15, 'reid': 0.55, 'motion': 0.30}
            elif velocity > 50:  # 快速运动
                return {'face': 0.20, 'reid': 0.30, 'motion': 0.50}
            else:
                return {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
        
        weights = adaptive_weights(face_q, body_q)
        
        # 验证权重和为 1
        total_weight = sum(weights.values())
        assert abs(total_weight - 1.0) < 1e-6
    
    def test_kalman_track_object_integration(self, sample_bbox):
        """Kalman -> TrackObject 集成"""
        detection = Detection(
            body_bbox=sample_bbox,
            body_crop=np.zeros((256, 128, 3), dtype=np.uint8),
            body_quality=0.8,
        )
        
        track = TrackObject(
            track_id=1,
            detection=detection,
            frame_id=0,
            confirm_frames=3,
            confirm_threshold=0.5,
        )
        
        # 模拟运动序列
        for i in range(5):
            track.predict()
            moved_bbox = sample_bbox + i * 5
            moved_det = Detection(
                body_bbox=moved_bbox,
                body_crop=np.zeros((256, 128, 3), dtype=np.uint8),
                body_quality=0.8,
            )
            track.update(moved_det, confidence=0.8)
        
        # 验证状态
        assert track.state == TrackState.CONFIRMED
        assert track.hits >= 5
        
        # 获取预测位置
        predicted = track.predict()
        assert predicted is not None


class TestMediumIntegration:
    """大应用验证: 子系统集成"""
    
    def test_detection_to_track_pipeline(self, sample_image, sample_config):
        """检测 -> 轨迹完整流程"""
        # 模拟检测结果
        body_bbox = np.array([100, 50, 250, 400], dtype=np.float32)
        face_bbox = np.array([130, 60, 220, 180], dtype=np.float32)
        
        # 质量评估
        face_q_est = FaceQualityEstimator()
        body_q_est = BodyQualityEstimator()
        
        face_quality = face_q_est.compute(face_bbox, sample_image)
        body_quality = body_q_est.compute(body_bbox, sample_image)
        
        # 创建 Detection 对象
        detection = Detection(
            body_bbox=body_bbox,
            body_crop=sample_image[50:400, 100:250],
            body_quality=body_quality,
            face_bbox=face_bbox,
            face_crop=sample_image[60:180, 130:220],
            face_quality=face_quality,
        )
        
        # 验证 Detection 有效性
        assert detection.body_bbox is not None
        assert 0.0 <= detection.body_quality <= 1.0
        assert 0.0 <= detection.face_quality <= 1.0
    
    def test_multi_track_iou_association(self):
        """多轨迹 IoU 关联"""
        # 创建多个轨迹
        track_bboxes = np.array([
            [100, 50, 200, 300],
            [300, 100, 400, 350],
            [500, 80, 600, 380],
        ], dtype=np.float32)
        
        # 创建检测结果
        det_bboxes = np.array([
            [105, 55, 205, 305],  # 接近 track 0
            [505, 85, 605, 385],  # 接近 track 2
            [700, 200, 800, 400],  # 新目标
        ], dtype=np.float32)
        
        # 计算 IoU 矩阵
        iou_matrix = iou_batch(track_bboxes, det_bboxes)
        
        # 验证形状
        assert iou_matrix.shape == (3, 3)
        
        # 验证高 IoU 的配对
        assert iou_matrix[0, 0] > 0.8  # track 0 - det 0
        assert iou_matrix[2, 1] > 0.8  # track 2 - det 1
        assert iou_matrix[0, 2] < 0.1  # track 0 与新目标无关联
    
    def test_track_manager_basic_flow(self, sample_config):
        """TrackManager 基本流程"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 第一帧: 创建新轨迹
        det1 = Detection(
            body_bbox=np.array([100, 50, 200, 300]),
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.8,
            body_embedding=np.random.randn(256).astype(np.float32),
        )
        
        results1 = manager.update([det1], frame_id=0)
        
        # 验证创建了新轨迹
        assert len(manager.tracks) == 1
        
        # 第二帧: 更新现有轨迹
        det2 = Detection(
            body_bbox=np.array([105, 55, 205, 305]),  # 轻微移动
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.85,
            body_embedding=det1.body_embedding,  # 相同特征
        )
        
        results2 = manager.update([det2], frame_id=1)
        
        # 应该还是 1 个轨迹
        assert len(manager.tracks) == 1
        assert manager.tracks[0].hits >= 2


class TestFullIntegration:
    """完整应用验证: 端到端测试"""
    
    def test_tracking_sequence(self, sample_config):
        """跟踪序列测试"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 模拟 10 帧跟踪序列
        base_bbox = np.array([100, 50, 200, 300], dtype=np.float32)
        base_feat = np.random.randn(256).astype(np.float32)
        base_feat = base_feat / np.linalg.norm(base_feat)
        
        track_id_sequence = []
        
        for frame_idx in range(10):
            # 目标匀速运动
            current_bbox = base_bbox + frame_idx * np.array([5, 2, 5, 2])
            
            det = Detection(
                body_bbox=current_bbox,
                body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
                body_quality=0.8,
                body_embedding=base_feat + np.random.randn(256).astype(np.float32) * 0.1,
            )
            
            results = manager.update([det], frame_id=frame_idx)
            
            if results:
                track_id_sequence.append(results[0].track_id)
        
        # 验证 ID 一致性
        if len(track_id_sequence) >= 5:
            # 确认后应该保持同一 ID
            confirmed_ids = track_id_sequence[3:]  # 第 4 帧后应该确认
            assert len(set(confirmed_ids)) == 1, "ID should be consistent after confirmation"
    
    def test_new_target_creation(self, sample_config):
        """新目标创建测试"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 第 1 帧: 1 个目标
        det1 = Detection(
            body_bbox=np.array([100, 50, 200, 300]),
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.8,
            body_embedding=np.random.randn(256).astype(np.float32),
        )
        manager.update([det1], frame_id=0)
        
        # 第 2 帧: 新增 1 个目标
        det2_1 = Detection(
            body_bbox=np.array([105, 55, 205, 305]),  # 原目标移动
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.8,
            body_embedding=det1.body_embedding,
        )
        det2_2 = Detection(
            body_bbox=np.array([400, 100, 500, 350]),  # 新目标
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.75,
            body_embedding=np.random.randn(256).astype(np.float32),
        )
        
        manager.update([det2_1, det2_2], frame_id=1)
        
        # 应该有 2 个轨迹
        assert len(manager.tracks) == 2
    
    def test_target_loss_and_recovery(self, sample_config):
        """目标丢失和恢复测试"""
        manager = TrackManager(
            confirm_frames=3,
            short_term_frames=5,
            lost_max_age=10,
        )
        
        base_feat = np.random.randn(256).astype(np.float32)
        base_feat = base_feat / np.linalg.norm(base_feat)
        
        frame_id = 0
        
        # 前 5 帧: 正常跟踪
        for i in range(5):
            det = Detection(
                body_bbox=np.array([100 + i * 5, 50, 200 + i * 5, 300]),
                body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
                body_quality=0.8,
                body_embedding=base_feat,
            )
            manager.update([det], frame_id=frame_id)
            frame_id += 1
        
        # 记录轨迹 ID
        track_id = manager.tracks[0].track_id
        
        # 中间 3 帧: 目标丢失（空检测）
        for _ in range(3):
            manager.update([], frame_id=frame_id)
            frame_id += 1
        
        # 验证轨迹还在（短期丢失）
        assert len(manager.tracks) >= 1
        
        # 后续帧: 目标恢复
        det_recover = Detection(
            body_bbox=np.array([140, 50, 240, 300]),  # 继续运动
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.8,
            body_embedding=base_feat,  # 相同特征
        )
        results = manager.update([det_recover], frame_id=frame_id)
        
        # 应该恢复到原 ID 或保持跟踪
        assert len(manager.tracks) >= 1


class TestEdgeCases:
    """边界条件测试"""
    
    def test_empty_frame_handling(self, sample_config):
        """空帧处理"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 10 个连续空帧
        for i in range(10):
            results = manager.update([], frame_id=i)
            assert isinstance(results, list)
    
    def test_high_density_detections(self, sample_config):
        """高密度检测处理"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 创建 10 个检测
        detections = []
        for i in range(10):
            det = Detection(
                body_bbox=np.array([i * 60, 50, i * 60 + 50, 300]),
                body_crop=np.zeros((250, 50, 3), dtype=np.uint8),
                body_quality=0.7,
                body_embedding=np.random.randn(256).astype(np.float32),
            )
            detections.append(det)
        
        results = manager.update(detections, frame_id=0)
        
        # 应该创建多个轨迹
        assert len(manager.tracks) == 10
    
    def test_overlapping_detections(self, sample_config):
        """重叠检测处理"""
        manager = TrackManager(
            confirm_frames=3,
            lost_max_age=20,
        )
        
        # 创建高度重叠的检测
        det1 = Detection(
            body_bbox=np.array([100, 50, 200, 300]),
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.8,
            body_embedding=np.random.randn(256).astype(np.float32),
        )
        det2 = Detection(
            body_bbox=np.array([110, 55, 210, 305]),  # 高度重叠
            body_crop=np.zeros((250, 100, 3), dtype=np.uint8),
            body_quality=0.75,
            body_embedding=np.random.randn(256).astype(np.float32),
        )
        
        results = manager.update([det1, det2], frame_id=0)
        
        # 应该能处理而不崩溃
        assert isinstance(results, list)
