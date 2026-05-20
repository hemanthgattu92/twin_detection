import cv2
import numpy as np
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler

class LBPHExtractor:
    """Local Binary Pattern Histogram feature extractor for face recognition"""
    
    def __init__(self, radius: int = 1, n_points: int = 8, 
                 grid_x: int = 8, grid_y: int = 8):
        """
        Initialize LBPH feature extractor
        
        Args:
            radius: Radius of circle pattern
            n_points: Number of points on the circle
            grid_x: Number of cells in x direction
            grid_y: Number of cells in y direction
        """
        self.radius = radius
        self.n_points = n_points
        self.grid_x = grid_x
        self.grid_y = grid_y
        
        # Feature scaler for normalization
        self.scaler = StandardScaler()
        self.fitted = False
        
    def extract_lbp_features(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract LBP features from a face image
        
        Args:
            face_image: Input face image (grayscale)
            
        Returns:
            LBP feature vector
        """
        # Ensure image is grayscale
        if len(face_image.shape) == 3:
            face_gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_image
            
        # Extract LBP features using OpenCV's built-in method
        # We'll use a custom implementation for more control
        lbp_features = self._extract_custom_lbp(face_gray)
        
        return lbp_features
    
    def _extract_custom_lbp(self, gray_image: np.ndarray) -> np.ndarray:
        """
        Custom LBP extraction for better control
        
        Args:
            gray_image: Grayscale face image
            
        Returns:
            LBP histogram features
        """
        height, width = gray_image.shape
        
        # Calculate LBP for each pixel
        lbp_image = np.zeros((height, width), dtype=np.uint8)
        
        for i in range(self.radius, height - self.radius):
            for j in range(self.radius, width - self.radius):
                # Extract circular neighborhood
                center = gray_image[i, j]
                binary_string = ""
                
                # Sample points on circle
                for n in range(self.n_points):
                    # Calculate coordinates of nth point
                    angle = 2 * np.pi * n / self.n_points
                    x = i + self.radius * np.cos(angle)
                    y = j - self.radius * np.sin(angle)
                    
                    # Bilinear interpolation
                    x1, y1 = int(x), int(y)
                    x2, y2 = min(x1 + 1, height - 1), min(y1 + 1, width - 1)
                    
                    dx, dy = x - x1, y - y1
                    
                    # Interpolated value
                    value = (gray_image[x1, y1] * (1 - dx) * (1 - dy) +
                            gray_image[x2, y1] * dx * (1 - dy) +
                            gray_image[x1, y2] * (1 - dx) * dy +
                            gray_image[x2, y2] * dx * dy)
                    
                    # Compare with center pixel
                    binary_string += "1" if value >= center else "0"
                
                # Convert binary string to decimal
                lbp_value = int(binary_string, 2)
                lbp_image[i, j] = lbp_value
        
        # Divide image into cells and compute histograms
        cell_height = height // self.grid_y
        cell_width = width // self.grid_x
        
        histograms = []
        for i in range(self.grid_y):
            for j in range(self.grid_x):
                # Define cell boundaries
                y_start = i * cell_height
                y_end = (i + 1) * cell_height
                x_start = j * cell_width
                x_end = (j + 1) * cell_width
                
                # Extract cell
                cell = lbp_image[y_start:y_end, x_start:x_end]
                
                # Compute histogram
                hist, _ = np.histogram(cell, bins=256, range=(0, 256))
                
                # Normalize histogram
                hist = hist.astype(np.float32)
                hist /= (hist.sum() + 1e-7)
                
                histograms.append(hist)
        
        # Concatenate all histograms
        feature_vector = np.concatenate(histograms)
        
        return feature_vector
    
    def extract_multiple_faces(self, face_images: List[np.ndarray]) -> np.ndarray:
        """
        Extract LBP features from multiple face images
        
        Args:
            face_images: List of face images
            
        Returns:
            Array of LBP features
        """
        features = []
        
        for face in face_images:
            lbp_features = self.extract_lbp_features(face)
            features.append(lbp_features)
        
        features_array = np.array(features)
        
        # Fit scaler if not already fitted
        if not self.fitted:
            self.scaler.fit(features_array)
            self.fitted = True
        
        # Normalize features
        normalized_features = self.scaler.transform(features_array)
        
        return normalized_features
    
    def compute_similarity(self, features1: np.ndarray, 
                          features2: np.ndarray) -> float:
        """
        Compute similarity between two LBP feature vectors
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            
        Returns:
            Similarity score (lower is more similar)
        """
        # Use chi-squared distance
        distance = np.sum((features1 - features2) ** 2 / (features1 + features2 + 1e-7))
        
        # Convert to similarity score (0-1, higher is more similar)
        similarity = 1.0 / (1.0 + distance)
        
        return similarity
    
    def get_feature_dimension(self) -> int:
        """
        Get the dimension of LBP feature vector
        
        Returns:
            Feature dimension
        """
        return 256 * self.grid_x * self.grid_y
