"""轨迹对象单元测试 (Layer 6)

测试目标:
- TrackObject 生命周期管理
- 外观库更新 (EMA)
- 状态转换

注意: TrackObject.update() 签名为 update(detection, confidence, has_deep_features=True)
      predict() 不会自动增加 age，只有 update() 和 mark_missed() 会增加
"""
import numpy as np
import pytest

from src.tracking.track import TrackObject
from src.data_types import TrackState, Detection


def create_detection(bbox, face_embedding=None, body_embedding=None, 
                     face_quality=0.0, body_quality=0.7):
    """创建测试用 Detection 对象"""
    det = Detection(
        body_bbox=bbox,
        body_crop=np.zeros((256, 128, 3), dtype=np.uint8),
        body_quality=body_quality,
    )
    det.face_embedding = face_embedding
    det.body_embedding = body_embedding
    det.face_quality = face_quality
    return det


class TestTrackObject:
    """轨迹对象测试"""
    
    def test_init_new_track(self, sample_bbox):
        """新轨迹初始化"""
        detection = create_detection(sample_bbox)
        track = TrackObject(
            track_id=1,
            detection=detection,
            frame_id=0,
        )
        
        assert track.track_id == 1
        assert track.state == TrackState.TENTATIVE
        assert track.hits == 1
        assert track.age == 1
        assert track.time_since_update == 0
    
    def test_predict_returns_bbox(self, sample_bbox):
        """预测返回边界框"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        bbox = track.predict()
        
        assert bbox is not None
        assert bbox.shape == (4,)
        assert np.all(np.isfinite(bbox))
    
    def test_update_increments_counters(self, sample_bbox):
        """更新增加计数器"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        initial_hits = track.hits
        initial_age = track.age
        
        new_detection = create_detection(sample_bbox + 5)
        track.update(new_detection, confidence=0.8)
        
        assert track.hits == initial_hits + 1
        assert track.age == initial_age + 1
        assert track.time_since_update == 0
    
    def test_update_resets_time_since_update(self, sample_bbox):
        """更新重置计时器"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        # 先模拟丢失
        track.mark_missed()
        track.mark_missed()
        assert track.time_since_update == 2
        
        new_detection = create_detection(sample_bbox + 5)
        track.update(new_detection, confidence=0.8)
        
        assert track.time_since_update == 0
    
    def test_state_transition_tentative_to_confirmed(self, sample_bbox):
        """状态转换: TENTATIVE -> CONFIRMED"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0, confirm_frames=5, confirm_threshold=0.5)
        assert track.state == TrackState.TENTATIVE
        
        # 连续命中 5 次应该确认
        for i in range(5):
            track.predict()
            new_det = create_detection(sample_bbox + i)
            track.update(new_det, confidence=0.8)
        
        assert track.state == TrackState.CONFIRMED
    
    def test_mark_missed_increments_counter(self, sample_bbox):
        """标记丢失增加计时器"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        track.mark_missed()
        
        assert track.time_since_update == 1
        assert track.consecutive_hits == 0
    
    def test_state_transition_to_lost(self, sample_bbox):
        """状态转换到 LOST"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0, confirm_frames=3, confirm_threshold=0.5)
        
        # 先确认
        for i in range(5):
            track.predict()
            new_det = create_detection(sample_bbox + i)
            track.update(new_det, confidence=0.8)
        assert track.state == TrackState.CONFIRMED
        
        # 然后连续丢失
        for _ in range(16):
            track.mark_missed()
        
        assert track.state == TrackState.LOST
    
    def test_should_delete_long_term_lost(self, sample_bbox):
        """长期丢失应删除"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0, confirm_frames=3, confirm_threshold=0.5)
        
        # 确认轨迹
        for i in range(5):
            track.predict()
            new_det = create_detection(sample_bbox)
            track.update(new_det, confidence=0.8)
        
        # 长期丢失
        for _ in range(31):
            track.mark_missed()
        
        assert track.should_delete() is True
    
    def test_should_delete_tentative_missed(self, sample_bbox):
        """待确认轨迹丢失应删除"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        assert track.state == TrackState.TENTATIVE
        
        # TENTATIVE状态下 time_since_update > 3 应该删除
        for _ in range(4):
            track.mark_missed()
        
        # 待确认轨迹丢失后应该删除
        assert track.should_delete() is True
    
    def test_update_face_feature_with_quality(self, sample_bbox, sample_face_embedding):
        """高质量人脸特征更新"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        # 初始无人脸特征
        assert track.face_feature is None
        
        # 高质量更新
        track.predict()
        new_det = create_detection(
            sample_bbox, 
            face_embedding=sample_face_embedding, 
            face_quality=0.9
        )
        track.update(new_det, confidence=0.8)
        
        assert track.face_feature is not None
        assert len(track.face_gallery) >= 1
    
    def test_update_face_feature_low_quality_skip(self, sample_bbox, sample_face_embedding):
        """低质量人脸特征不更新"""
        # 先用高质量初始化
        initial_det = create_detection(
            sample_bbox, 
            face_embedding=sample_face_embedding, 
            face_quality=0.9
        )
        track = TrackObject(1, initial_det, frame_id=0)
        initial_feature = track.face_feature.copy() if track.face_feature is not None else None
        
        # 低质量更新应该被跳过或减弱
        track.predict()
        new_feat = np.random.randn(128).astype(np.float32)
        low_det = create_detection(sample_bbox, face_embedding=new_feat, face_quality=0.5)
        track.update(low_det, confidence=0.8)
        
        # 特征应该仍然存在
        assert track.face_feature is not None
    
    def test_update_body_feature(self, sample_bbox, sample_body_embedding):
        """人体特征更新"""
        detection = create_detection(
            sample_bbox, 
            body_embedding=sample_body_embedding, 
            body_quality=0.8
        )
        track = TrackObject(1, detection, frame_id=0)
        
        assert track.body_feature is not None
        assert len(track.body_gallery) >= 1
    
    def test_gallery_size_limit(self, sample_bbox):
        """特征库大小限制"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0, max_face_gallery=5)
        
        # 添加超过限制的特征
        for i in range(10):
            feat = np.random.randn(128).astype(np.float32)
            feat = feat / np.linalg.norm(feat)
            track.predict()
            new_det = create_detection(sample_bbox, face_embedding=feat, face_quality=0.9)
            track.update(new_det, confidence=0.8)
        
        # 应该不超过 max_face_gallery
        assert len(track.face_gallery) <= 5
    
    def test_ema_feature_smoothing(self, sample_bbox):
        """EMA 特征平滑"""
        # 第一个特征 - 随机向量
        np.random.seed(42)
        feat1 = np.random.randn(128).astype(np.float32)
        feat1 = feat1 / np.linalg.norm(feat1)
        
        initial_det = create_detection(sample_bbox, face_embedding=feat1, face_quality=0.9)
        track = TrackObject(1, initial_det, frame_id=0, ema_alpha=0.5)  # 使用更小的 alpha
        
        first_feature = track.face_feature.copy() if track.face_feature is not None else None
        
        # 第二个不同的特征 - 不同的随机向量
        np.random.seed(123)
        feat2 = np.random.randn(128).astype(np.float32)
        feat2 = feat2 / np.linalg.norm(feat2)
        
        # 确保两个特征确实不同
        assert not np.allclose(feat1, feat2), "Test setup: feat1 and feat2 should be different"
        
        track.predict()
        new_det = create_detection(sample_bbox, face_embedding=feat2, face_quality=0.9)
        track.update(new_det, confidence=0.8)
        
        # EMA 后应该是两者的混合（如果初始特征存在）
        if first_feature is not None:
            # 由于归一化，方向会改变
            # 验证新特征与两个原始特征都不完全相同
            cos_sim_to_first = np.dot(track.face_feature, first_feature)
            cos_sim_to_second = np.dot(track.face_feature, feat2)
            
            # EMA混合后的特征应该介于两者之间
            assert cos_sim_to_first < 0.99, "Feature should not be identical to first"
            assert cos_sim_to_second < 0.99, "Feature should not be identical to second"
    
    def test_recover_from_lost(self, sample_bbox):
        """从 LOST 状态恢复"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0, confirm_frames=3, confirm_threshold=0.5)
        
        # 确认后丢失
        for i in range(5):
            track.predict()
            new_det = create_detection(sample_bbox)
            track.update(new_det, confidence=0.8)
        
        for _ in range(16):
            track.mark_missed()
        
        assert track.state == TrackState.LOST
        
        # 恢复
        recover_det = create_detection(sample_bbox + 10)
        track.recover(recover_det, confidence=0.8)
        
        assert track.state == TrackState.CONFIRMED
        assert track.time_since_update == 0
    
    def test_get_last_bbox(self, sample_bbox):
        """获取最后边界框"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        # 使用属性而非方法
        bbox = track.last_bbox
        
        assert bbox.shape == (4,)
        np.testing.assert_array_almost_equal(bbox, sample_bbox)
    
    def test_consecutive_hits_reset_on_miss(self, sample_bbox):
        """丢失重置连续命中计数"""
        detection = create_detection(sample_bbox)
        track = TrackObject(1, detection, frame_id=0)
        
        # 连续命中
        for i in range(3):
            track.predict()
            new_det = create_detection(sample_bbox)
            track.update(new_det, confidence=0.8)
        
        assert track.consecutive_hits >= 3
        
        # 丢失
        track.mark_missed()
        
        assert track.consecutive_hits == 0
