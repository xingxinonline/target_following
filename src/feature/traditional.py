"""传统特征提取模块 - 颜色直方图、LBP纹理、几何特征"""
from typing import Tuple, Optional
import numpy as np


class TraditionalFeatureExtractor:
    """
    传统特征提取器
    
    特征维度:
    - 颜色直方图: 48-d (HSV, 16 bins per channel)
    - LBP纹理: 16-d (Uniform LBP)
    - 几何特征: 8-d
    """
    
    def __init__(
        self,
        color_bins: int = 16,
        color_space: str = "HSV",
        lbp_radius: int = 1,
        lbp_n_points: int = 8,
    ):
        """
        初始化传统特征提取器
        
        Args:
            color_bins: 颜色直方图bins数
            color_space: 颜色空间 ("HSV" or "RGB")
            lbp_radius: LBP半径
            lbp_n_points: LBP采样点数
        """
        self.color_bins = color_bins
        self.color_space = color_space
        self.lbp_radius = lbp_radius
        self.lbp_n_points = lbp_n_points
        
        # 预计算LBP均匀模式查找表
        self._init_lbp_lut()
    
    def _init_lbp_lut(self) -> None:
        """初始化LBP均匀模式查找表"""
        # 8点LBP有59种均匀模式 + 1个非均匀模式
        # 简化为16-d直方图
        self.lbp_bins = 16
    
    def extract_color(self, image: np.ndarray) -> np.ndarray:
        """
        提取颜色直方图特征
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            48-d L1归一化颜色直方图
        """
        import cv2
        
        # 转换颜色空间
        if self.color_space == "HSV":
            converted = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        else:
            converted = image
        
        histograms = []
        
        # 计算每个通道的直方图
        for i in range(3):
            if self.color_space == "HSV" and i == 0:
                # H通道范围是[0, 180]
                hist = cv2.calcHist([converted], [i], None, [self.color_bins], [0, 180])
            elif self.color_space == "HSV" and i == 1:
                # S通道范围是[0, 255]
                hist = cv2.calcHist([converted], [i], None, [self.color_bins], [0, 256])
            else:
                hist = cv2.calcHist([converted], [i], None, [self.color_bins], [0, 256])
            
            histograms.append(hist.flatten())
        
        # 拼接
        feature = np.concatenate(histograms)
        
        # L1归一化
        norm = np.sum(np.abs(feature)) + 1e-6
        feature = feature / norm
        
        return feature.astype(np.float32)
    
    def extract_lbp(self, image: np.ndarray) -> np.ndarray:
        """
        提取LBP纹理特征
        
        使用简化的LBP实现，避免依赖skimage
        
        Args:
            image: 输入图像 (H, W, 3), RGB format
            
        Returns:
            16-d L1归一化LBP直方图
        """
        import cv2
        
        # 转灰度
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 下采样加速
        h, w = gray.shape
        if max(h, w) > 64:
            scale = 64 / max(h, w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        
        # 计算简化LBP
        lbp = self._compute_lbp(gray)
        
        # 计算直方图
        hist, _ = np.histogram(lbp.ravel(), bins=self.lbp_bins, range=(0, 256))
        
        # L1归一化
        norm = np.sum(hist) + 1e-6
        feature = hist / norm
        
        return feature.astype(np.float32)
    
    def _compute_lbp(self, gray: np.ndarray) -> np.ndarray:
        """
        计算简化LBP
        
        8邻域基本LBP
        """
        h, w = gray.shape
        lbp = np.zeros((h-2, w-2), dtype=np.uint8)
        
        # 8个邻域方向
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = gray[i, j]
                code = 0
                
                # 顺时针8个邻域
                neighbors = [
                    gray[i-1, j-1], gray[i-1, j], gray[i-1, j+1],
                    gray[i, j+1], gray[i+1, j+1], gray[i+1, j],
                    gray[i+1, j-1], gray[i, j-1]
                ]
                
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        code |= (1 << k)
                
                lbp[i-1, j-1] = code
        
        return lbp
    
    def extract_geometry(
        self,
        bbox: np.ndarray,
        image_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        提取几何特征
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            image_size: 图像尺寸 (H, W)
            
        Returns:
            8-d几何特征向量
        """
        img_h, img_w = image_size
        x1, y1, x2, y2 = bbox
        
        # 计算各种几何特征
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        features = [
            cx / img_w,                      # center_x_norm
            cy / img_h,                      # center_y_norm
            w / img_w,                       # width_norm
            h / img_h,                       # height_norm
            w / (h + 1e-6),                  # aspect_ratio
            (w * h) / (img_w * img_h + 1e-6),# area_ratio
            x1 / img_w,                      # left_margin
            y1 / img_h,                      # top_margin
        ]
        
        return np.array(features, dtype=np.float32)
    
    def extract_all(
        self,
        image: np.ndarray,
        bbox: np.ndarray,
        image_size: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        提取所有传统特征
        
        Args:
            image: 裁剪图像 (H, W, 3)
            bbox: 边界框 [x1, y1, x2, y2]
            image_size: 原始图像尺寸 (H, W)
            
        Returns:
            - 颜色特征 (48-d)
            - LBP特征 (16-d)
            - 几何特征 (8-d)
        """
        color_feat = self.extract_color(image)
        lbp_feat = self.extract_lbp(image)
        geo_feat = self.extract_geometry(bbox, image_size)
        
        return color_feat, lbp_feat, geo_feat
    
    def fuse_traditional(
        self,
        color_feat: np.ndarray,
        lbp_feat: np.ndarray,
        geo_feat: np.ndarray,
        weights: Tuple[float, float, float] = (0.50, 0.30, 0.20),
    ) -> np.ndarray:
        """
        融合传统特征
        
        Args:
            color_feat: 颜色特征 (48-d)
            lbp_feat: LBP特征 (16-d)
            geo_feat: 几何特征 (8-d)
            weights: 各特征权重 (color, lbp, geo)
            
        Returns:
            融合后的特征向量
        """
        w_color, w_lbp, w_geo = weights
        
        fused = np.concatenate([
            w_color * color_feat,
            w_lbp * lbp_feat,
            w_geo * geo_feat
        ])
        
        # L2归一化
        norm = np.linalg.norm(fused) + 1e-6
        fused = fused / norm
        
        return fused.astype(np.float32)
