"""人体特征提取模块 - OSNet封装"""
from typing import Optional, Tuple
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class BodyEncoder:
    """
    OSNet-x0.25人体ReID特征提取器
    
    模型: OSNet-x0.25
    输入: 256×128 (H×W), RGB, ImageNet normalized
    输出: 256-d L2归一化特征向量
    """
    
    def __init__(
        self,
        model_path: str = "models/osnet_x0_25.onnx",
        input_size: Tuple[int, int] = (256, 128),  # (H, W)
        output_dim: int = 256,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
        l2_normalize: bool = True,
    ):
        """
        初始化人体特征提取器
        
        Args:
            model_path: ONNX模型路径
            input_size: 输入尺寸 (height, width)
            output_dim: 输出特征维度
            mean: ImageNet归一化均值
            std: ImageNet归一化标准差
            l2_normalize: 是否L2归一化输出
        """
        self.model_path = model_path
        self.input_size = input_size  # (H, W)
        self.output_dim = output_dim
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.l2_normalize = l2_normalize
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        
        self._load_model()
    
    def _load_model(self) -> None:
        """加载ONNX模型"""
        if ort is None:
            raise ImportError("onnxruntime is required for BodyEncoder")
        
        try:
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            print(f"Warning: Failed to load body encoder model: {e}")
            self.session = None
    
    def preprocess(self, body_crop: np.ndarray) -> np.ndarray:
        """
        预处理人体图像
        
        Args:
            body_crop: 人体裁剪图像 (H, W, 3), RGB format
            
        Returns:
            预处理后的tensor (1, 3, 256, 128)
        """
        import cv2
        
        # Resize to (H, W) = (256, 128)
        target_h, target_w = self.input_size
        resized = cv2.resize(body_crop, (target_w, target_h))
        
        # 转换到[0, 1]并应用ImageNet归一化
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - self.mean) / self.std
        
        # HWC -> CHW -> NCHW
        tensor = normalized.transpose(2, 0, 1)
        tensor = np.expand_dims(tensor, axis=0)
        
        return tensor.astype(np.float32)
    
    def extract(self, body_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        提取人体特征
        
        Args:
            body_crop: 人体裁剪图像 (H, W, 3), RGB format
            
        Returns:
            256-d特征向量，失败返回None
        """
        if self.session is None:
            return None
        
        try:
            # 预处理
            input_tensor = self.preprocess(body_crop)
            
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
            print(f"Warning: Body encoding failed: {e}")
            return None
    
    def extract_batch(self, body_crops: list) -> list:
        """
        批量提取人体特征
        
        Args:
            body_crops: 人体裁剪图像列表
            
        Returns:
            特征向量列表
        """
        return [self.extract(crop) for crop in body_crops]
    
    def __call__(self, body_crop: np.ndarray) -> Optional[np.ndarray]:
        """允许直接调用"""
        return self.extract(body_crop)
