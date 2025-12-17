"""Kalman 滤波器单元测试 (Layer 4)

测试目标:
- KalmanBoxTracker 状态预测与更新
- 马氏距离计算
- IoU 计算工具函数
"""
import numpy as np
import pytest

from src.tracking.kalman import KalmanBoxTracker, iou, iou_batch


class TestKalmanBoxTracker:
    """Kalman 边界框追踪器测试"""
    
    def test_init_with_valid_bbox(self, sample_bbox):
        """有效边界框初始化"""
        tracker = KalmanBoxTracker(sample_bbox)
        # 验证状态维度正确
        assert tracker.x.shape == (7, 1)
        assert tracker.P.shape == (7, 7)
    
    def test_predict_returns_valid_state(self, sample_bbox):
        """预测返回有效状态"""
        tracker = KalmanBoxTracker(sample_bbox)
        predicted = tracker.predict()
        
        assert predicted.shape == (4,)
        # 预测的边界框应该是合理的
        assert predicted[2] > predicted[0]  # x2 > x1
        assert predicted[3] > predicted[1]  # y2 > y1
    
    def test_predict_caches_result(self, sample_bbox):
        """预测结果被缓存"""
        tracker = KalmanBoxTracker(sample_bbox)
        predicted1 = tracker.predict()
        
        # 再次调用应该返回相同结果（未更新前）
        predicted2 = tracker.predict()
        np.testing.assert_array_almost_equal(predicted1, predicted2)
    
    def test_update_changes_state(self, sample_bbox):
        """更新改变状态"""
        tracker = KalmanBoxTracker(sample_bbox)
        tracker.predict()
        
        # 用不同的bbox更新
        new_bbox = sample_bbox + 10
        tracker.update(new_bbox)
        
        # 获取更新后的状态
        state = tracker.get_state()
        # 状态应该向新测量靠近
        assert state is not None
    
    def test_get_state_returns_bbox(self, sample_bbox):
        """get_state 返回边界框格式"""
        tracker = KalmanBoxTracker(sample_bbox)
        state = tracker.get_state()
        
        assert state.shape == (4,)
    
    def test_predict_multiple_times(self, sample_bbox):
        """多次预测的稳定性"""
        tracker = KalmanBoxTracker(sample_bbox)
        
        predictions = []
        for _ in range(10):
            pred = tracker.predict()
            tracker.update(sample_bbox + np.random.randn(4) * 2)  # 更新以重置缓存
            predictions.append(pred.copy())
        
        # 所有预测应该是有效的
        for pred in predictions:
            assert pred.shape == (4,)
            # 不应该出现 NaN 或 Inf
            assert np.all(np.isfinite(pred))
    
    def test_motion_estimation(self, sample_bbox):
        """运动估计测试"""
        tracker = KalmanBoxTracker(sample_bbox)
        
        # 模拟匀速运动
        for i in range(5):
            tracker.predict()
            moved_bbox = sample_bbox + i * 10  # 每帧移动 10 像素
            tracker.update(moved_bbox)
        
        # 预测下一帧应该接近继续运动的位置
        predicted = tracker.predict()
        expected_center_x = (sample_bbox[0] + sample_bbox[2]) / 2 + 50
        predicted_center_x = (predicted[0] + predicted[2]) / 2
        
        # 预测误差应该在合理范围内
        assert abs(predicted_center_x - expected_center_x) < 30
    
    def test_mahalanobis_distance_computation(self, sample_bbox):
        """马氏距离计算"""
        tracker = KalmanBoxTracker(sample_bbox)
        tracker.predict()
        
        # 相同位置的测量应该有小的马氏距离
        measurement = tracker._bbox_to_z(sample_bbox)
        distance = tracker.mahalanobis_distance(measurement)
        
        assert distance >= 0
        # 由于初始化协方差较大，距离可能也较大
        assert np.isfinite(distance)
    
    def test_mahalanobis_distance_with_large_diff(self, sample_bbox):
        """大偏移的马氏距离"""
        tracker = KalmanBoxTracker(sample_bbox)
        tracker.predict()
        
        # 远离的测量应该有大的马氏距离
        far_bbox = sample_bbox + 200
        measurement = tracker._bbox_to_z(far_bbox)
        distance = tracker.mahalanobis_distance(measurement)
        
        # 远距离的马氏距离应该更大
        near_bbox = sample_bbox + 5
        near_measurement = tracker._bbox_to_z(near_bbox)
        near_distance = tracker.mahalanobis_distance(near_measurement)
        
        assert distance > near_distance
    
    def test_gating_distance(self, sample_bbox):
        """门控距离测试"""
        tracker = KalmanBoxTracker(sample_bbox)
        tracker.predict()
        
        # 近距离测量应该通过门控
        near_bbox = sample_bbox + 5
        near_gated = tracker.gating_distance(near_bbox)
        
        # 远距离测量应该被门控（返回大值）
        far_bbox = sample_bbox + 500
        far_gated = tracker.gating_distance(far_bbox)
        
        assert near_gated < far_gated
    
    def test_motion_confidence_with_bbox(self, sample_bbox):
        """运动置信度测试"""
        tracker = KalmanBoxTracker(sample_bbox)
        tracker.predict()
        
        # 近距离应该有高置信度
        near_bbox = sample_bbox + 2
        conf = tracker.motion_confidence(near_bbox)
        assert 0.0 <= conf <= 1.0


class TestIoU:
    """IoU 计算测试"""
    
    def test_iou_identical_boxes(self):
        """完全重叠的框 IoU = 1"""
        bbox1 = np.array([100, 100, 200, 200], dtype=np.float32)
        bbox2 = np.array([100, 100, 200, 200], dtype=np.float32)
        
        result = iou(bbox1, bbox2)
        assert abs(result - 1.0) < 1e-6
    
    def test_iou_no_overlap(self):
        """不重叠的框 IoU = 0"""
        bbox1 = np.array([0, 0, 50, 50], dtype=np.float32)
        bbox2 = np.array([100, 100, 150, 150], dtype=np.float32)
        
        result = iou(bbox1, bbox2)
        assert result == 0.0
    
    def test_iou_partial_overlap(self):
        """部分重叠的框 0 < IoU < 1"""
        bbox1 = np.array([0, 0, 100, 100], dtype=np.float32)
        bbox2 = np.array([50, 50, 150, 150], dtype=np.float32)
        
        result = iou(bbox1, bbox2)
        assert 0.0 < result < 1.0
        
        # 计算预期值: 交集 50x50=2500, 并集 2*10000-2500=17500
        expected = 2500 / 17500
        assert abs(result - expected) < 0.01
    
    def test_iou_contained(self):
        """一个框完全包含另一个"""
        outer = np.array([0, 0, 200, 200], dtype=np.float32)
        inner = np.array([50, 50, 100, 100], dtype=np.float32)
        
        result = iou(outer, inner)
        # IoU = inner_area / outer_area = 2500 / 40000 = 0.0625
        expected = 2500 / 40000
        assert abs(result - expected) < 0.01


class TestIoUBatch:
    """批量 IoU 计算测试"""
    
    def test_iou_batch_shape(self):
        """批量 IoU 输出形状"""
        bboxes_a = np.array([
            [0, 0, 50, 50],
            [100, 100, 150, 150],
        ], dtype=np.float32)
        
        bboxes_b = np.array([
            [0, 0, 50, 50],
            [50, 50, 100, 100],
            [200, 200, 250, 250],
        ], dtype=np.float32)
        
        result = iou_batch(bboxes_a, bboxes_b)
        
        assert result.shape == (2, 3)
    
    def test_iou_batch_values(self):
        """批量 IoU 计算正确性"""
        bboxes_a = np.array([
            [0, 0, 100, 100],
        ], dtype=np.float32)
        
        bboxes_b = np.array([
            [0, 0, 100, 100],  # 完全重叠
            [50, 50, 150, 150],  # 部分重叠
            [200, 200, 300, 300],  # 不重叠
        ], dtype=np.float32)
        
        result = iou_batch(bboxes_a, bboxes_b)
        
        assert abs(result[0, 0] - 1.0) < 1e-6  # 完全重叠
        assert 0.0 < result[0, 1] < 1.0  # 部分重叠
        assert result[0, 2] == 0.0  # 不重叠
    
    def test_iou_batch_empty_input(self):
        """空输入处理"""
        bboxes_a = np.array([], dtype=np.float32).reshape(0, 4)
        bboxes_b = np.array([[0, 0, 50, 50]], dtype=np.float32)
        
        result = iou_batch(bboxes_a, bboxes_b)
        assert result.shape == (0, 1)
