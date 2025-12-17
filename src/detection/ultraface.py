"""
UltraFace 人脸检测器

基于 MobileNet-0.25 的轻量级人脸检测模型。
输入分辨率: 320x240
输出: 人脸边界框 + 置信度
"""

from typing import List, Tuple, Optional
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class UltraFaceDetector:
    """UltraFace 人脸检测器"""
    
    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (320, 240),
        confidence_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        num_threads: int = 2
    ):
        """
        初始化 UltraFace 检测器。
        
        Args:
            model_path: ONNX 模型路径
            input_size: 输入尺寸 (width, height)
            confidence_threshold: 置信度阈值
            nms_threshold: NMS 阈值
            num_threads: 推理线程数
        """
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        
        # 初始化 ONNX Runtime
        if ort is not None:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = num_threads
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=['CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
        else:
            self.session = None
            
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理。
        
        Args:
            image: 输入图像 (H, W, C), BGR 格式
            
        Returns:
            预处理后的张量 (1, C, H, W)
        """
        import cv2
        
        # 调整尺寸
        resized = cv2.resize(image, self.input_size)
        
        # BGR -> RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # 归一化
        normalized = (rgb.astype(np.float32) - 127.0) / 128.0
        
        # HWC -> CHW
        transposed = normalized.transpose(2, 0, 1)
        
        # 添加 batch 维度
        return np.expand_dims(transposed, axis=0)
    
    def detect(self, image: np.ndarray) -> List[Tuple[np.ndarray, float]]:
        """
        检测人脸。
        
        Args:
            image: 输入图像 (H, W, C), BGR 格式
            
        Returns:
            检测结果列表 [(bbox, score), ...]
            bbox: [x1, y1, x2, y2] 归一化坐标
        """
        if self.session is None:
            return []
            
        h, w = image.shape[:2]
        
        # 预处理
        input_tensor = self.preprocess(image)
        
        # 推理
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 解析输出
        # 假设输出格式: [scores, boxes]
        scores = outputs[0]  # (1, num_anchors, 2)
        boxes = outputs[1]   # (1, num_anchors, 4)
        
        # 过滤低置信度
        confidences = scores[0, :, 1]
        mask = confidences > self.confidence_threshold
        
        filtered_boxes = boxes[0, mask]
        filtered_scores = confidences[mask]
        
        if len(filtered_boxes) == 0:
            return []
        
        # NMS
        indices = self._nms(filtered_boxes, filtered_scores, self.nms_threshold)
        
        results = []
        for idx in indices:
            bbox = filtered_boxes[idx]
            score = filtered_scores[idx]
            
            # 转换为像素坐标
            x1 = int(bbox[0] * w)
            y1 = int(bbox[1] * h)
            x2 = int(bbox[2] * w)
            y2 = int(bbox[3] * h)
            
            results.append((np.array([x1, y1, x2, y2]), float(score)))
            
        return results
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        threshold: float
    ) -> List[int]:
        """
        非极大值抑制。
        
        Args:
            boxes: 边界框 (N, 4)
            scores: 置信度 (N,)
            threshold: IoU 阈值
            
        Returns:
            保留的索引列表
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
                
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
            
        return keep
