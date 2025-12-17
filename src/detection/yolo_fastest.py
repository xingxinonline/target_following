"""
YOLO-FastestV2 人体检测器

轻量级人体检测模型。
输入分辨率: 320x320
输出: 人体边界框 + 置信度 + 类别
"""

from typing import List, Tuple, Optional
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class YOLOFastestDetector:
    """YOLO-FastestV2 人体检测器"""
    
    # 类别 ID
    PERSON_CLASS_ID = 0
    
    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (320, 320),
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        num_threads: int = 2
    ):
        """
        初始化 YOLO-FastestV2 检测器。
        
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
            
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        图像预处理（保持宽高比的 letterbox）。
        
        Args:
            image: 输入图像 (H, W, C), BGR 格式
            
        Returns:
            - 预处理后的张量 (1, C, H, W)
            - x 方向缩放比例
            - y 方向缩放比例
        """
        import cv2
        
        h, w = image.shape[:2]
        target_w, target_h = self.input_size
        
        # 计算缩放比例
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 缩放图像
        resized = cv2.resize(image, (new_w, new_h))
        
        # 创建 letterbox
        canvas = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
        
        # 计算偏移
        dx = (target_w - new_w) // 2
        dy = (target_h - new_h) // 2
        
        canvas[dy:dy+new_h, dx:dx+new_w] = resized
        
        # BGR -> RGB
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        
        # 归一化到 [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # HWC -> CHW
        transposed = normalized.transpose(2, 0, 1)
        
        # 添加 batch 维度
        input_tensor = np.expand_dims(transposed, axis=0)
        
        # 返回缩放信息用于坐标还原
        return input_tensor, scale, (dx, dy)
    
    def detect(self, image: np.ndarray) -> List[Tuple[np.ndarray, float]]:
        """
        检测人体。
        
        Args:
            image: 输入图像 (H, W, C), BGR 格式
            
        Returns:
            检测结果列表 [(bbox, score), ...]
            bbox: [x1, y1, x2, y2] 像素坐标
        """
        if self.session is None:
            return []
            
        h, w = image.shape[:2]
        
        # 预处理
        input_tensor, scale, (dx, dy) = self.preprocess(image)
        
        # 推理
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 解析输出
        # 假设输出格式: (1, num_detections, 85) 或 (1, num_detections, 6)
        predictions = outputs[0][0]  # (num_detections, ...)
        
        results = []
        boxes_for_nms = []
        scores_for_nms = []
        
        for pred in predictions:
            if len(pred) >= 6:
                # 格式: [x, y, w, h, obj_conf, class_conf...]
                cx, cy, bw, bh = pred[:4]
                obj_conf = pred[4]
                
                # 获取人体类别置信度
                if len(pred) > 5:
                    class_conf = pred[5 + self.PERSON_CLASS_ID] if len(pred) > 5 + self.PERSON_CLASS_ID else pred[5]
                else:
                    class_conf = 1.0
                    
                score = obj_conf * class_conf
                
                if score < self.confidence_threshold:
                    continue
                
                # 转换为角点坐标
                x1 = (cx - bw / 2 - dx) / scale
                y1 = (cy - bh / 2 - dy) / scale
                x2 = (cx + bw / 2 - dx) / scale
                y2 = (cy + bh / 2 - dy) / scale
                
                # 裁剪到图像边界
                x1 = max(0, min(w, x1))
                y1 = max(0, min(h, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))
                
                boxes_for_nms.append([x1, y1, x2, y2])
                scores_for_nms.append(score)
        
        if len(boxes_for_nms) == 0:
            return []
        
        boxes_for_nms = np.array(boxes_for_nms)
        scores_for_nms = np.array(scores_for_nms)
        
        # NMS
        indices = self._nms(boxes_for_nms, scores_for_nms, self.nms_threshold)
        
        for idx in indices:
            bbox = boxes_for_nms[idx].astype(np.int32)
            score = scores_for_nms[idx]
            results.append((bbox, float(score)))
            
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
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
            
        return keep
