import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from typing import List, Tuple

class CNNFeatureExtractor:
    """CNN-based feature extractor using MobileNetV2 for deep face features"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 3),
                 feature_dim: int = 256):
        """
        Initialize CNN feature extractor
        
        Args:
            input_shape: Input image shape
            feature_dim: Dimension of extracted features
        """
        self.input_shape = input_shape
        self.feature_dim = feature_dim
        self.model = None
        self.feature_extractor = None
        self._build_model()
        
    def _build_model(self):
        """Build the CNN model based on MobileNetV2"""
        # Load pre-trained MobileNetV2 without top layers
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze the base model layers initially
        base_model.trainable = False
        
        # Add custom layers for feature extraction
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.3)(x)
        x = Dense(self.feature_dim, activation='relu')(x)
        
        # Create feature extraction model
        self.feature_extractor = Model(
            inputs=base_model.input,
            outputs=x
        )
        
        # Build full classification model (for training)
        y = Dropout(0.2)(x)
        outputs = Dense(1, activation='sigmoid')(y)
        
        self.model = Model(
            inputs=base_model.input,
            outputs=outputs
        )
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
    
    def extract_features(self, images: np.ndarray) -> np.ndarray:
        """
        Extract deep features from face images
        
        Args:
            images: Input face images (batch_size, height, width, channels)
            
        Returns:
            Deep feature vectors
        """
        # Ensure images are in the right format
        if len(images.shape) == 3:
            images = np.expand_dims(images, axis=0)
        
        # Normalize images (MobileNetV2 expects specific preprocessing)
        images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
        
        # Extract features
        features = self.feature_extractor.predict(images, verbose=0)
        
        # Normalize features
        features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-7)
        
        return features
    
    def extract_single_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract features from a single face image
        
        Args:
            face_image: Input face image (height, width, channels)
            
        Returns:
            Feature vector
        """
        # Add batch dimension
        face_batch = np.expand_dims(face_image, axis=0)
        
        # Extract features
        features = self.extract_features(face_batch)
        
        return features[0]
    
    def train_model(self, train_images: np.ndarray, train_labels: np.ndarray,
                   validation_data: Tuple[np.ndarray, np.ndarray] = None,
                   epochs: int = 50, batch_size: int = 32):
        """
        Train the CNN model
        
        Args:
            train_images: Training images
            train_labels: Training labels (0 for different, 1 for same)
            validation_data: Validation data (images, labels)
            epochs: Number of training epochs
            batch_size: Batch size
        """
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # Prepare training data
        train_images = tf.keras.applications.mobilenet_v2.preprocess_input(train_images)
        
        # Train model
        history = self.model.fit(
            datagen.flow(train_images, train_labels, batch_size=batch_size),
            validation_data=validation_data,
            epochs=epochs,
            verbose=1
        )
        
        return history
    
    def fine_tune(self, train_images: np.ndarray, train_labels: np.ndarray,
                  validation_data: Tuple[np.ndarray, np.ndarray] = None,
                  epochs: int = 20, learning_rate: float = 1e-5):
        """
        Fine-tune the model by unfreezing some base layers
        
        Args:
            train_images: Training images
            train_labels: Training labels
            validation_data: Validation data
            epochs: Number of fine-tuning epochs
            learning_rate: Learning rate for fine-tuning
        """
        # Unfreeze the top layers of the base model
        base_model = self.model.layers[0]
        base_model.trainable = True
        
        # Freeze all layers except the last 20
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Fine-tune
        history = self.model.fit(
            train_images,
            train_labels,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=16,
            verbose=1
        )
        
        return history
    
    def compute_similarity(self, features1: np.ndarray, 
                          features2: np.ndarray) -> float:
        """
        Compute similarity between two feature vectors using cosine similarity
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            
        Returns:
            Cosine similarity score
        """
        # Ensure features are 2D
        if len(features1.shape) == 1:
            features1 = features1.reshape(1, -1)
        if len(features2.shape) == 1:
            features2 = features2.reshape(1, -1)
        
        # Compute cosine similarity
        similarity = np.dot(features1, features2.T) / (
            np.linalg.norm(features1) * np.linalg.norm(features2) + 1e-7
        )
        
        return float(similarity[0, 0])
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
        self.feature_extractor = Model(
            inputs=self.model.input,
            outputs=self.model.layers[-3].output  # Get features before final layers
        )
    
    def get_feature_dimension(self) -> int:
        """Get the dimension of extracted features"""
        return self.feature_dim
