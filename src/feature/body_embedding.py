"""
OSNet-x0.25 人体特征提取

输出 256 维人体 ReID embedding。
"""

from typing import Optional
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class BodyEmbedding:
    """OSNet-x0.25 人体特征提取器"""
    
    def __init__(
        self,
        model_path: str,
        embedding_dim: int = 256,
        input_size: tuple = (128, 256),  # (width, height)
        num_threads: int = 2
    ):
        """
        初始化人体特征提取器。
        
        Args:
            model_path: ONNX 模型路径
            embedding_dim: 特征维度
            input_size: 输入尺寸 (width, height)
            num_threads: 推理线程数
        """
        self.embedding_dim = embedding_dim
        self.input_size = input_size
        
        # ImageNet 归一化参数
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        if ort is not None:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = num_threads
            
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=['CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
        else:
            self.session = None
            
    def preprocess(self, body_image: np.ndarray) -> np.ndarray:
        """
        人体图像预处理。
        
        Args:
            body_image: 人体图像 (H, W, C), BGR 格式
            
        Returns:
            预处理后的张量 (1, C, H, W)
        """
        import cv2
        
        # 调整尺寸
        resized = cv2.resize(body_image, self.input_size)
        
        # BGR -> RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # 归一化到 [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # ImageNet 归一化
        normalized = (normalized - self.mean) / self.std
        
        # HWC -> CHW
        transposed = normalized.transpose(2, 0, 1)
        
        return np.expand_dims(transposed, axis=0)
    
    def extract(self, body_image: np.ndarray) -> Optional[np.ndarray]:
        """
        提取人体特征向量。
        
        Args:
            body_image: 人体图像 (H, W, C), BGR 格式
            
        Returns:
            256 维特征向量，归一化到单位长度
        """
        if self.session is None:
            return None
            
        # 预处理
        input_tensor = self.preprocess(body_image)
        
        # 推理
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 获取 embedding
        embedding = outputs[0][0]
        
        # L2 归一化
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        return embedding
    
    def compute_distance(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        计算两个特征向量的欧氏距离。
        
        Args:
            embedding1: 特征向量 1
            embedding2: 特征向量 2
            
        Returns:
            欧氏距离
        """
        return float(np.linalg.norm(embedding1 - embedding2))
    
    def compute_cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        计算两个特征向量的余弦相似度。
        
        Args:
            embedding1: 特征向量 1
            embedding2: 特征向量 2
            
        Returns:
            余弦相似度 [-1, 1]
        """
        return float(np.dot(embedding1, embedding2))
