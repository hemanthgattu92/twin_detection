import cv2
import numpy as np
from typing import Tuple, List, Optional

class HaarCascadeDetector:
    """Face detection using Haar Cascade classifiers"""
    
    def __init__(self):
        # Load pre-trained Haar Cascade classifiers
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
    def detect_faces(self, image: np.ndarray, 
                    min_face_size: Tuple[int, int] = (30, 30),
                    scale_factor: float = 1.1,
                    min_neighbors: int = 5) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image using Haar Cascade
        
        Args:
            image: Input image (BGR format)
            min_face_size: Minimum face size (width, height)
            scale_factor: Parameter specifying how much the image size is reduced at each image scale
            min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
            
        Returns:
            List of face bounding boxes (x, y, width, height)
        """
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_face_size
        )
        
        return faces
    
    def detect_faces_with_eyes(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces with eye verification for improved accuracy
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of verified face bounding boxes
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)
        
        verified_faces = []
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = gray[y:y+h, x:x+w]
            
            # Detect eyes in face region
            eyes = self.eye_cascade.detectMultiScale(face_roi)
            
            # Consider face verified if at least one eye is detected
            if len(eyes) > 0:
                verified_faces.append((x, y, w, h))
        
        return verified_faces
    
    def extract_face_region(self, image: np.ndarray, 
                          face_bbox: Tuple[int, int, int, int],
                          target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Extract and normalize face region from image
        
        Args:
            image: Input image (BGR format)
            face_bbox: Face bounding box (x, y, width, height)
            target_size: Target size for extracted face
            
        Returns:
            Normalized face region
        """
        x, y, w, h = face_bbox
        
        # Extract face region with some padding
        padding = 20
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(image.shape[1], x + w + padding)
        y_end = min(image.shape[0], y + h + padding)
        
        face_region = image[y_start:y_end, x_start:x_end]
        
        # Resize to target size
        face_resized = cv2.resize(face_region, target_size)
        
        return face_resized
    
    def preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for feature extraction
        
        Args:
            face_image: Input face image (BGR format)
            
        Returns:
            Preprocessed face image
        """
        # Convert to RGB
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values
        face_normalized = face_rgb.astype(np.float32) / 255.0
        
        return face_normalized
