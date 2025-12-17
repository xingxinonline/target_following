"""多模态目标追踪器主模块"""
from typing import List, Optional, Tuple, Dict, Any
import numpy as np

from src.data_types import Detection, TrackOutput, FaceDetection, BodyDetection
from src.detector import FaceDetector, BodyDetector
from src.quality import FaceQualityEstimator, BodyQualityEstimator
from src.feature import FaceEncoder, BodyEncoder, TraditionalFeatureExtractor
from src.tracking import TrackManager
from src.tracking.kalman import iou


class MultiModalTracker:
    """
    多模态目标追踪器
    
    六层流水线架构:
    - Layer 1: 检测 (人脸 + 人体)
    - Layer 2: 质量评估
    - Layer 3: 特征提取 (深度 + 传统)
    - Layer 4-6: 轨迹预测 + 匹配 + 管理 (由TrackManager处理)
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        # 检测器配置
        face_detector_path: str = "models/ultraface_rfb_320.onnx",
        body_detector_path: str = "models/yolo_fastestv2.onnx",
        face_conf_threshold: float = 0.7,
        body_conf_threshold: float = 0.5,
        # 特征提取器配置
        face_encoder_path: str = "models/mobilefacenet.onnx",
        body_encoder_path: str = "models/osnet_x0_25.onnx",
        # 深度特征执行间隔
        deep_feature_interval: int = 2,
        # 最低质量阈值
        min_face_quality_for_embedding: float = 0.5,
    ):
        """
        初始化多模态追踪器
        
        Args:
            config: 配置字典 (可选，会覆盖其他参数)
            face_detector_path: 人脸检测模型路径
            body_detector_path: 人体检测模型路径
            face_conf_threshold: 人脸置信度阈值
            body_conf_threshold: 人体置信度阈值
            face_encoder_path: 人脸特征模型路径
            body_encoder_path: 人体特征模型路径
            deep_feature_interval: 深度特征执行间隔
            min_face_quality_for_embedding: 提取人脸特征的最低质量
        """
        # 解析配置
        if config:
            self._apply_config(config)
        
        self.deep_feature_interval = deep_feature_interval
        self.min_face_quality_for_embedding = min_face_quality_for_embedding
        
        # Layer 1: 检测器
        self.face_detector = FaceDetector(
            model_path=face_detector_path,
            confidence_threshold=face_conf_threshold,
        )
        self.body_detector = BodyDetector(
            model_path=body_detector_path,
            confidence_threshold=body_conf_threshold,
        )
        
        # Layer 2: 质量评估器
        self.face_quality = FaceQualityEstimator()
        self.body_quality = BodyQualityEstimator()
        
        # Layer 3: 特征提取器
        self.face_encoder = FaceEncoder(model_path=face_encoder_path)
        self.body_encoder = BodyEncoder(model_path=body_encoder_path)
        self.trad_extractor = TraditionalFeatureExtractor()
        
        # Layer 4-6: 轨迹管理器
        self.track_manager = TrackManager()
        
        # 状态
        self.frame_count = 0
    
    def _apply_config(self, config: Dict[str, Any]) -> None:
        """应用配置"""
        # TODO: 从配置文件加载参数
        pass
    
    def process_frame(self, frame: np.ndarray) -> List[TrackOutput]:
        """
        处理单帧图像
        
        Args:
            frame: 输入图像 (H, W, 3), RGB format
            
        Returns:
            追踪输出列表
        """
        self.frame_count += 1
        image_size = (frame.shape[0], frame.shape[1])  # (H, W)
        
        # ========== Layer 1: 检测 ==========
        face_dets = self.face_detector.detect(frame)
        body_dets = self.body_detector.detect(frame)
        
        # 人脸-人体关联
        associations = self._associate_face_body(face_dets, body_dets)
        
        # ========== Layer 2-3: 质量评估 + 特征提取 ==========
        detections = []
        need_deep_update = (self.frame_count % self.deep_feature_interval == 0)
        
        for body_det, face_det in associations:
            det = self._create_detection(
                frame, body_det, face_det, image_size, need_deep_update
            )
            detections.append(det)
        
        # ========== Layer 4-6: 轨迹更新 ==========
        active_tracks = self.track_manager.update(
            detections,
            self.frame_count,
            need_deep_update
        )
        
        # ========== 输出 ==========
        return self.track_manager.get_outputs()
    
    def _associate_face_body(
        self,
        face_dets: List[FaceDetection],
        body_dets: List[BodyDetection]
    ) -> List[Tuple[BodyDetection, Optional[FaceDetection]]]:
        """
        人脸-人体关联
        
        基于IoU和位置约束
        """
        associations = []
        used_faces = set()
        
        for body in body_dets:
            best_face = None
            best_iou = 0.3  # 最小IoU阈值
            
            for i, face in enumerate(face_dets):
                if i in used_faces:
                    continue
                
                # 检查人脸是否在人体框上半部分
                if not self._face_in_upper_body(face.bbox, body.bbox):
                    continue
                
                # 计算IoU (人脸与人体框的IoU)
                face_iou = iou(face.bbox, body.bbox)
                if face_iou > best_iou:
                    best_iou = face_iou
                    best_face = (i, face)
            
            if best_face:
                used_faces.add(best_face[0])
                associations.append((body, best_face[1]))
            else:
                associations.append((body, None))
        
        return associations
    
    def _face_in_upper_body(
        self,
        face_bbox: np.ndarray,
        body_bbox: np.ndarray
    ) -> bool:
        """检查人脸是否在人体上半部分"""
        face_cy = (face_bbox[1] + face_bbox[3]) / 2
        body_y1, body_y2 = body_bbox[1], body_bbox[3]
        body_mid_y = (body_y1 + body_y2) / 2
        
        # 人脸中心应该在人体上半部分
        return face_cy < body_mid_y
    
    def _create_detection(
        self,
        frame: np.ndarray,
        body_det: BodyDetection,
        face_det: Optional[FaceDetection],
        image_size: Tuple[int, int],
        need_deep_features: bool
    ) -> Detection:
        """创建检测对象"""
        # 裁剪人体
        body_crop = self._crop(frame, body_det.bbox)
        
        # 人体质量
        body_q, _ = self.body_quality.compute(
            body_crop, body_det.bbox, image_size
        )
        
        # 初始化Detection
        det = Detection(
            body_bbox=body_det.bbox,
            body_crop=body_crop,
            body_quality=body_q,
        )
        
        # 人脸处理
        if face_det is not None:
            face_crop = self._crop(frame, face_det.bbox)
            face_q, _ = self.face_quality.compute(
                face_crop, face_det.landmarks, face_det.bbox
            )
            det.face_bbox = face_det.bbox
            det.face_crop = face_crop
            det.face_quality = face_q
            det.face_landmarks = face_det.landmarks
        
        # 传统特征 (每帧)
        color_feat, lbp_feat, geo_feat = self.trad_extractor.extract_all(
            body_crop, body_det.bbox, image_size
        )
        det.color_feat = color_feat
        det.lbp_feat = lbp_feat
        det.geo_feat = geo_feat
        
        # 深度特征 (隔帧)
        if need_deep_features:
            det.body_embedding = self.body_encoder.extract(body_crop)
            
            if (det.face_crop is not None and
                det.face_quality >= self.min_face_quality_for_embedding):
                det.face_embedding = self.face_encoder.extract(det.face_crop)
        
        # 融合特征
        det.fused_feature = self._fuse_features(det)
        
        return det
    
    def _crop(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """裁剪图像区域"""
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))
        
        return frame[y1:y2, x1:x2].copy()
    
    def _fuse_features(self, det: Detection) -> np.ndarray:
        """融合特征"""
        # 传统特征归一化拼接
        trad_parts = []
        if det.color_feat is not None:
            trad_parts.append(0.50 * det.color_feat)
        if det.lbp_feat is not None:
            trad_parts.append(0.30 * det.lbp_feat)
        if det.geo_feat is not None:
            trad_parts.append(0.20 * det.geo_feat)
        
        if not trad_parts:
            return np.zeros(72, dtype=np.float32)  # 48+16+8
        
        trad = np.concatenate(trad_parts)
        trad_norm = np.linalg.norm(trad)
        if trad_norm > 0:
            trad = trad / trad_norm
        
        # 深度特征融合
        if det.body_embedding is not None:
            if det.face_embedding is not None:
                deep = np.concatenate([det.face_embedding, det.body_embedding])
            else:
                deep = np.concatenate([np.zeros(128), det.body_embedding])
            
            deep_norm = np.linalg.norm(deep)
            if deep_norm > 0:
                deep = deep / deep_norm
            
            fused = np.concatenate([0.6 * deep, 0.4 * trad])
        else:
            fused = trad
        
        # 最终归一化
        fused_norm = np.linalg.norm(fused)
        if fused_norm > 0:
            fused = fused / fused_norm
        
        return fused.astype(np.float32)
    
    def reset(self) -> None:
        """重置追踪器"""
        self.frame_count = 0
        self.track_manager.reset()
