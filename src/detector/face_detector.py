"""人脸检测器模块 - UltraFace封装"""
from typing import List, Optional, Tuple
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from src.data_types import FaceDetection


class FaceDetector:
    """
    UltraFace人脸检测器
    
    模型: UltraFace-RFB-320
    输入: 320×240, RGB, normalized
    输出: face_bboxes with landmarks
    """
    
    def __init__(
        self,
        model_path: str = "models/ultraface_rfb_320.onnx",
        input_size: Tuple[int, int] = (320, 240),
        confidence_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        mean: Tuple[float, ...] = (127.0, 127.0, 127.0),
        std: Tuple[float, ...] = (128.0, 128.0, 128.0),
    ):
        """
        初始化人脸检测器
        
        Args:
            model_path: ONNX模型路径
            input_size: 输入尺寸 (width, height)
            confidence_threshold: 置信度阈值
            nms_threshold: NMS IoU阈值
            mean: 归一化均值
            std: 归一化标准差
        """
        self.model_path = model_path
        self.input_size = input_size  # (W, H)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.output_names: List[str] = []
        
        self._load_model()
    
    def _load_model(self) -> None:
        """加载ONNX模型"""
        if ort is None:
            raise ImportError("onnxruntime is required for FaceDetector")
        
        try:
            # 优先使用CPU，避免设备冲突
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(
                self.model_path, 
                providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        except Exception as e:
            print(f"Warning: Failed to load face detector model: {e}")
            self.session = None
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理图像
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            预处理后的tensor (1, 3, H, W)
        """
        import cv2
        
        # Resize
        resized = cv2.resize(image, self.input_size)
        
        # Normalize: (x - mean) / std
        normalized = (resized.astype(np.float32) - self.mean) / self.std
        
        # HWC -> CHW -> NCHW
        tensor = normalized.transpose(2, 0, 1)
        tensor = np.expand_dims(tensor, axis=0)
        
        return tensor.astype(np.float32)
    
    def postprocess(
        self,
        outputs: List[np.ndarray],
        original_size: Tuple[int, int]
    ) -> List[FaceDetection]:
        """
        后处理检测结果
        
        Args:
            outputs: 模型输出
            original_size: 原始图像尺寸 (width, height)
            
        Returns:
            人脸检测结果列表
        """
        # UltraFace输出格式: [scores, boxes]
        # scores: (1, N, 2) - background/face
        # boxes: (1, N, 4) - normalized xyxy
        
        if len(outputs) < 2:
            return []
        
        scores = outputs[0]  # (1, N, 2)
        boxes = outputs[1]   # (1, N, 4)
        
        # 获取人脸置信度
        confidences = scores[0, :, 1]  # (N,)
        
        # 筛选高置信度检测
        mask = confidences > self.confidence_threshold
        filtered_boxes = boxes[0, mask]  # (M, 4)
        filtered_scores = confidences[mask]  # (M,)
        
        if len(filtered_boxes) == 0:
            return []
        
        # 转换到原始图像坐标
        orig_w, orig_h = original_size
        filtered_boxes[:, [0, 2]] *= orig_w
        filtered_boxes[:, [1, 3]] *= orig_h
        
        # NMS
        keep_indices = self._nms(filtered_boxes, filtered_scores, self.nms_threshold)
        
        # 构建结果
        detections = []
        for idx in keep_indices:
            det = FaceDetection(
                bbox=filtered_boxes[idx].astype(np.float32),
                confidence=float(filtered_scores[idx]),
                landmarks=None  # UltraFace基础版无关键点
            )
            detections.append(det)
        
        return detections
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        threshold: float
    ) -> List[int]:
        """
        非极大值抑制
        
        Args:
            boxes: 边界框 (N, 4) xyxy format
            scores: 置信度 (N,)
            threshold: IoU阈值
            
        Returns:
            保留的索引列表
        """
        if len(boxes) == 0:
            return []
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # 计算IoU
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            # 保留IoU小于阈值的
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def detect(self, image: np.ndarray) -> List[FaceDetection]:
        """
        检测图像中的人脸
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            人脸检测结果列表
        """
        if self.session is None:
            return []
        
        original_size = (image.shape[1], image.shape[0])  # (W, H)
        
        # 预处理
        input_tensor = self.preprocess(image)
        
        # 推理
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        
        # 后处理
        detections = self.postprocess(outputs, original_size)
        
        return detections
    
    def __call__(self, image: np.ndarray) -> List[FaceDetection]:
        """允许直接调用实例"""
        return self.detect(image)
