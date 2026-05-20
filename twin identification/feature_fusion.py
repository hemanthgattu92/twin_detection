import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import Tuple, List

class FeatureFusion:
    """Feature fusion layer combining LBPH and CNN features"""
    
    def __init__(self, fusion_method: str = 'concatenation',
                 apply_pca: bool = True, pca_components: int = 128):
        """
        Initialize feature fusion layer
        
        Args:
            fusion_method: Method for combining features ('concatenation', 'weighted', 'attention')
            apply_pca: Whether to apply PCA for dimensionality reduction
            pca_components: Number of PCA components
        """
        self.fusion_method = fusion_method
        self.apply_pca = apply_pca
        self.pca_components = pca_components
        
        # Initialize scalers for each feature type
        self.lbph_scaler = StandardScaler()
        self.cnn_scaler = StandardScaler()
        
        # Initialize PCA if needed
        if apply_pca:
            self.pca = PCA(n_components=pca_components)
        
        # Fusion weights (learnable parameters)
        self.lbph_weight = 0.4
        self.cnn_weight = 0.6
        
        self.fitted = False
    
    def normalize_features(self, lbph_features: np.ndarray, 
                          cnn_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize individual feature vectors
        
        Args:
            lbph_features: LBPH feature vectors
            cnn_features: CNN feature vectors
            
        Returns:
            Normalized feature vectors
        """
        # Fit scalers if not already fitted
        if not self.fitted:
            self.lbph_scaler.fit(lbph_features)
            self.cnn_scaler.fit(cnn_features)
            self.fitted = True
        
        # Normalize features
        lbph_normalized = self.lbph_scaler.transform(lbph_features)
        cnn_normalized = self.cnn_scaler.transform(cnn_features)
        
        return lbph_normalized, cnn_normalized
    
    def concatenate_fusion(self, lbph_features: np.ndarray, 
                          cnn_features: np.ndarray) -> np.ndarray:
        """
        Concatenate LBPH and CNN features
        
        Args:
            lbph_features: Normalized LBPH features
            cnn_features: Normalized CNN features
            
        Returns:
            Concatenated feature vectors
        """
        return np.concatenate([lbph_features, cnn_features], axis=1)
    
    def weighted_fusion(self, lbph_features: np.ndarray, 
                       cnn_features: np.ndarray) -> np.ndarray:
        """
        Weighted combination of LBPH and CNN features
        
        Args:
            lbph_features: Normalized LBPH features
            cnn_features: Normalized CNN features
            
        Returns:
            Weighted combined features
        """
        # Ensure features have same dimension for weighted fusion
        if lbph_features.shape[1] != cnn_features.shape[1]:
            # Apply PCA to make dimensions equal
            min_dim = min(lbph_features.shape[1], cnn_features.shape[1])
            
            if lbph_features.shape[1] > min_dim:
                pca_lbph = PCA(n_components=min_dim)
                lbph_features = pca_lbph.fit_transform(lbph_features)
            
            if cnn_features.shape[1] > min_dim:
                pca_cnn = PCA(n_components=min_dim)
                cnn_features = pca_cnn.fit_transform(cnn_features)
        
        # Weighted combination
        combined_features = (self.lbph_weight * lbph_features + 
                            self.cnn_weight * cnn_features)
        
        return combined_features
    
    def attention_fusion(self, lbph_features: np.ndarray, 
                        cnn_features: np.ndarray) -> np.ndarray:
        """
        Attention-based fusion of features
        
        Args:
            lbph_features: Normalized LBPH features
            cnn_features: Normalized CNN features
            
        Returns:
            Attention-weighted combined features
        """
        # Simple attention mechanism
        # Compute attention weights based on feature importance
        lbph_importance = np.mean(np.abs(lbph_features), axis=0)
        cnn_importance = np.mean(np.abs(cnn_features), axis=0)
        
        # Normalize importance scores
        total_importance = lbph_importance + cnn_importance
        lbph_attention = lbph_importance / (total_importance + 1e-7)
        cnn_attention = cnn_importance / (total_importance + 1e-7)
        
        # Apply attention weights
        weighted_lbph = lbph_features * lbph_attention
        weighted_cnn = cnn_features * cnn_attention
        
        # Concatenate attention-weighted features
        combined_features = np.concatenate([weighted_lbph, weighted_cnn], axis=1)
        
        return combined_features
    
    def fuse_features(self, lbph_features: np.ndarray, 
                     cnn_features: np.ndarray) -> np.ndarray:
        """
        Fuse LBPH and CNN features using specified method
        
        Args:
            lbph_features: LBPH feature vectors
            cnn_features: CNN feature vectors
            
        Returns:
            Fused feature vectors
        """
        # Normalize features
        lbph_norm, cnn_norm = self.normalize_features(lbph_features, cnn_features)
        
        # Apply fusion method
        if self.fusion_method == 'concatenation':
            fused_features = self.concatenate_fusion(lbph_norm, cnn_norm)
        elif self.fusion_method == 'weighted':
            fused_features = self.weighted_fusion(lbph_norm, cnn_norm)
        elif self.fusion_method == 'attention':
            fused_features = self.attention_fusion(lbph_norm, cnn_norm)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        # Apply PCA if specified
        if self.apply_pca and fused_features.shape[1] > self.pca_components:
            if not hasattr(self.pca, 'components_'):
                fused_features = self.pca.fit_transform(fused_features)
            else:
                fused_features = self.pca.transform(fused_features)
        
        return fused_features
    
    def fuse_single_sample(self, lbph_feature: np.ndarray, 
                          cnn_feature: np.ndarray) -> np.ndarray:
        """
        Fuse features for a single sample
        
        Args:
            lbph_feature: Single LBPH feature vector
            cnn_feature: Single CNN feature vector
            
        Returns:
            Fused feature vector
        """
        # Handle case where scalers are not fitted yet (during training)
        if not self.fitted:
            # Simple concatenation without normalization
            return np.concatenate([lbph_feature.flatten(), cnn_feature.flatten()])
        
        # Reshape to 2D for processing
        lbph_2d = lbph_feature.reshape(1, -1)
        cnn_2d = cnn_feature.reshape(1, -1)
        
        try:
            # Fuse features
            fused_2d = self.fuse_features(lbph_2d, cnn_2d)
            # Return 1D feature vector
            return fused_2d[0]
        except Exception as e:
            # Fallback to simple concatenation if fusion fails
            return np.concatenate([lbph_feature.flatten(), cnn_feature.flatten()])
    
    def compute_similarity(self, features1: np.ndarray, 
                          features2: np.ndarray) -> float:
        """
        Compute similarity between two fused feature vectors
        
        Args:
            features1: First fused feature vector
            features2: Second fused feature vector
            
        Returns:
            Similarity score
        """
        # Use cosine similarity
        similarity = np.dot(features1, features2) / (
            np.linalg.norm(features1) * np.linalg.norm(features2) + 1e-7
        )
        
        return float(similarity)
    
    def update_weights(self, lbph_weight: float, cnn_weight: float):
        """
        Update fusion weights
        
        Args:
            lbph_weight: Weight for LBPH features
            cnn_weight: Weight for CNN features
        """
        # Normalize weights
        total_weight = lbph_weight + cnn_weight
        self.lbph_weight = lbph_weight / total_weight
        self.cnn_weight = cnn_weight / total_weight
    
    def get_fused_dimension(self, lbph_dim: int, cnn_dim: int) -> int:
        """
        Get the dimension of fused features
        
        Args:
            lbph_dim: LBPH feature dimension
            cnn_dim: CNN feature dimension
            
        Returns:
            Fused feature dimension
        """
        if self.fusion_method == 'concatenation':
            base_dim = lbph_dim + cnn_dim
        elif self.fusion_method == 'weighted':
            base_dim = min(lbph_dim, cnn_dim)
        elif self.fusion_method == 'attention':
            base_dim = lbph_dim + cnn_dim
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        if self.apply_pca:
            return min(base_dim, self.pca_components)
        
        return base_dim
