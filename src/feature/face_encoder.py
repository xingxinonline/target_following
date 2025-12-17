"""人脸特征提取模块 - MobileFaceNet封装"""
from typing import Optional, Tuple
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class FaceEncoder:
    """
    MobileFaceNet人脸特征提取器
    
    模型: MobileFaceNet
    输入: 112×112, RGB, normalized
    输出: 128-d L2归一化特征向量
    """
    
    def __init__(
        self,
        model_path: str = "models/mobilefacenet.onnx",
        input_size: Tuple[int, int] = (112, 112),
        output_dim: int = 128,
        mean: Tuple[float, ...] = (127.5, 127.5, 127.5),
        std: Tuple[float, ...] = (127.5, 127.5, 127.5),
        l2_normalize: bool = True,
    ):
        """
        初始化人脸特征提取器
        
        Args:
            model_path: ONNX模型路径
            input_size: 输入尺寸 (width, height)
            output_dim: 输出特征维度
            mean: 归一化均值
            std: 归一化标准差
            l2_normalize: 是否L2归一化输出
        """
        self.model_path = model_path
        self.input_size = input_size
        self.output_dim = output_dim
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.l2_normalize = l2_normalize
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        
        self._load_model()
    
    def _load_model(self) -> None:
        """加载ONNX模型"""
        if ort is None:
            raise ImportError("onnxruntime is required for FaceEncoder")
        
        try:
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            print(f"Warning: Failed to load face encoder model: {e}")
            self.session = None
    
    def preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """
        预处理人脸图像
        
        Args:
            face_crop: 人脸裁剪图像 (H, W, 3), RGB format
            
        Returns:
            预处理后的tensor (1, 3, 112, 112)
        """
        import cv2
        
        # Resize
        resized = cv2.resize(face_crop, self.input_size)
        
        # Normalize
        normalized = (resized.astype(np.float32) - self.mean) / self.std
        
        # HWC -> CHW -> NCHW
        tensor = normalized.transpose(2, 0, 1)
        tensor = np.expand_dims(tensor, axis=0)
        
        return tensor.astype(np.float32)
    
    def extract(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        提取人脸特征
        
        Args:
            face_crop: 人脸裁剪图像 (H, W, 3), RGB format
            
        Returns:
            128-d特征向量，失败返回None
        """
        if self.session is None:
            return None
        
        try:
            # 预处理
            input_tensor = self.preprocess(face_crop)
            
            # 推理
            output = self.session.run(None, {self.input_name: input_tensor})
            
            # 后处理
            embedding = output[0].flatten()
            
            # L2归一化
            if self.l2_normalize:
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
            
            return embedding.astype(np.float32)
        except Exception as e:
            print(f"Warning: Face encoding failed: {e}")
            return None
    
    def extract_batch(self, face_crops: list) -> list:
        """
        批量提取人脸特征
        
        Args:
            face_crops: 人脸裁剪图像列表
            
        Returns:
            特征向量列表
        """
        return [self.extract(crop) for crop in face_crops]
    
    def __call__(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """允许直接调用"""
        return self.extract(face_crop)
