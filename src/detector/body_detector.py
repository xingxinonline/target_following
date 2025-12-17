"""人体检测器模块 - YOLO-FastestV2封装"""
from typing import List, Optional, Tuple
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from src.data_types import BodyDetection


class BodyDetector:
    """
    YOLO-FastestV2人体检测器
    
    模型: YOLO-FastestV2
    输入: 320×320, RGB, scaled to [0, 1]
    输出: body_bboxes
    """
    
    def __init__(
        self,
        model_path: str = "models/yolo_fastestv2.onnx",
        input_size: Tuple[int, int] = (320, 320),
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.45,
        class_filter: List[int] = None,
    ):
        """
        初始化人体检测器
        
        Args:
            model_path: ONNX模型路径
            input_size: 输入尺寸 (width, height)
            confidence_threshold: 置信度阈值
            nms_threshold: NMS IoU阈值
            class_filter: 类别过滤，默认[0]表示只检测人
        """
        self.model_path = model_path
        self.input_size = input_size  # (W, H)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.class_filter = class_filter if class_filter is not None else [0]
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.output_names: List[str] = []
        
        self._load_model()
    
    def _load_model(self) -> None:
        """加载ONNX模型"""
        if ort is None:
            raise ImportError("onnxruntime is required for BodyDetector")
        
        try:
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        except Exception as e:
            print(f"Warning: Failed to load body detector model: {e}")
            self.session = None
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        预处理图像
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            - 预处理后的tensor (1, 3, H, W)
            - x方向缩放比例
            - y方向缩放比例
        """
        import cv2
        
        orig_h, orig_w = image.shape[:2]
        target_w, target_h = self.input_size
        
        # Resize (保持比例，用letterbox填充)
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # 创建letterbox图像
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        
        # Normalize to [0, 1]
        normalized = padded.astype(np.float32) / 255.0
        
        # HWC -> CHW -> NCHW
        tensor = normalized.transpose(2, 0, 1)
        tensor = np.expand_dims(tensor, axis=0)
        
        # 返回缩放信息用于后处理
        return tensor.astype(np.float32), scale, (pad_x, pad_y)
    
    def postprocess(
        self,
        outputs: List[np.ndarray],
        original_size: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int]
    ) -> List[BodyDetection]:
        """
        后处理检测结果
        
        Args:
            outputs: 模型输出
            original_size: 原始图像尺寸 (width, height)
            scale: 缩放比例
            pad: padding偏移 (pad_x, pad_y)
            
        Returns:
            人体检测结果列表
        """
        # YOLO输出格式可能因模型而异
        # 假设输出为 (1, N, 6) - [x1, y1, x2, y2, confidence, class_id]
        # 或 (1, N, 5+num_classes) - [x, y, w, h, obj_conf, class_probs...]
        
        if len(outputs) == 0 or outputs[0] is None:
            return []
        
        predictions = outputs[0]
        if predictions.ndim == 3:
            predictions = predictions[0]  # Remove batch dimension
        
        if len(predictions) == 0:
            return []
        
        orig_w, orig_h = original_size
        pad_x, pad_y = pad
        
        detections = []
        
        for pred in predictions:
            if len(pred) >= 6:
                # 格式: [x1, y1, x2, y2, confidence, class_id]
                x1, y1, x2, y2, conf, class_id = pred[:6]
            elif len(pred) >= 5:
                # 格式: [cx, cy, w, h, confidence] + class_probs
                cx, cy, w, h = pred[:4]
                obj_conf = pred[4]
                
                if len(pred) > 5:
                    class_probs = pred[5:]
                    class_id = np.argmax(class_probs)
                    conf = obj_conf * class_probs[class_id]
                else:
                    class_id = 0
                    conf = obj_conf
                
                # 转换为xyxy
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
            else:
                continue
            
            # 置信度过滤
            if conf < self.confidence_threshold:
                continue
            
            # 类别过滤
            if int(class_id) not in self.class_filter:
                continue
            
            # 转换回原始图像坐标
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale
            
            # 裁剪到图像边界
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))
            
            # 检查有效性
            if x2 <= x1 or y2 <= y1:
                continue
            
            detections.append(BodyDetection(
                bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                confidence=float(conf)
            ))
        
        # NMS
        if len(detections) > 1:
            detections = self._apply_nms(detections)
        
        return detections
    
    def _apply_nms(self, detections: List[BodyDetection]) -> List[BodyDetection]:
        """应用NMS"""
        if len(detections) == 0:
            return []
        
        boxes = np.array([d.bbox for d in detections])
        scores = np.array([d.confidence for d in detections])
        
        keep = self._nms(boxes, scores, self.nms_threshold)
        
        return [detections[i] for i in keep]
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        threshold: float
    ) -> List[int]:
        """非极大值抑制"""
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
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def detect(self, image: np.ndarray) -> List[BodyDetection]:
        """
        检测图像中的人体
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            人体检测结果列表
        """
        if self.session is None:
            return []
        
        original_size = (image.shape[1], image.shape[0])  # (W, H)
        
        # 预处理
        input_tensor, scale, pad = self.preprocess(image)
        
        # 推理
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        
        # 后处理
        detections = self.postprocess(outputs, original_size, scale, pad)
        
        return detections
    
    def __call__(self, image: np.ndarray) -> List[BodyDetection]:
        """允许直接调用实例"""
        return self.detect(image)
