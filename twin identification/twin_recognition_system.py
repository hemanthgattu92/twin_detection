import cv2
import numpy as np
import os
import glob
import json
import joblib
from typing import List, Tuple, Dict, Optional, Union, Any
import time
import json

from face_detector import HaarCascadeDetector
from lbph_extractor import LBPHExtractor
from cnn_extractor import CNNFeatureExtractor
from feature_fusion import FeatureFusion
from twin_classifier import TwinClassifier

class TwinRecognitionSystem:
    """Main twin recognition system integrating all components"""
    
    def __init__(self, classifier_type: str = 'svm', 
                 fusion_method: str = 'concatenation',
                 target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize twin recognition system
        
        Args:
            classifier_type: Type of classifier to use
            fusion_method: Feature fusion method
            target_size: Target image size for processing
        """
        self.target_size = target_size
        
        # Initialize all components
        self.face_detector = HaarCascadeDetector()
        self.lbph_extractor = LBPHExtractor()
        self.cnn_extractor = CNNFeatureExtractor(input_shape=(*target_size, 3))
        self.feature_fusion = FeatureFusion(fusion_method=fusion_method)
        self.classifier = TwinClassifier(classifier_type=classifier_type)
        
        # System state
        self.is_trained = False
        self.person_database = {}  # Store known persons
        self.processing_times = []
        
    def load_dataset_from_lfw(self, dataset_path: str, 
                              max_persons: int = 50, 
                              min_images_per_person: int = 5,
                              max_images_per_person: int = None) -> Dict[str, List[np.ndarray]]:
        """
        Load dataset from LFW format
        
        Args:
            dataset_path: Path to LFW dataset directory
            max_persons: Maximum number of persons to load
            min_images_per_person: Minimum images required per person
            max_images_per_person: Maximum images per person (for balancing)
            
        Returns:
            Dictionary mapping person names to image lists
        """
        dataset = {}
        person_dirs = glob.glob(os.path.join(dataset_path, '*'))
        
        print(f"Found {len(person_dirs)} person directories")
        
        for person_dir in sorted(person_dirs)[:max_persons]:
            person_name = os.path.basename(person_dir)
            image_files = glob.glob(os.path.join(person_dir, '*.jpg'))
            
            if len(image_files) >= min_images_per_person:
                person_images = []
                
                # Limit images per person if specified
                if max_images_per_person:
                    image_files = image_files[:max_images_per_person]
                
                for image_file in image_files:
                    try:
                        # Load and process image
                        image = cv2.imread(image_file)
                        if image is not None:
                            person_images.append(image)
                    except Exception as e:
                        print(f"Error loading {image_file}: {e}")
                
                if len(person_images) >= min_images_per_person:
                    dataset[person_name] = person_images
                    print(f"Loaded {len(person_images)} images for {person_name}")
        
        print(f"Successfully loaded dataset with {len(dataset)} persons")
        return dataset
    
    def extract_features_from_dataset(self, dataset: Dict[str, List[np.ndarray]]) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from entire dataset
        
        Args:
            dataset: Dictionary of person names to image lists
            
        Returns:
            Tuple of (features array, labels list)
        """
        all_features = []
        all_labels = []
        
        print("Extracting features from dataset...")
        
        for person_name, images in dataset.items():
            print(f"Processing {person_name}: {len(images)} images")
            
            for i, image in enumerate(images):
                try:
                    # Detect faces
                    faces = self.face_detector.detect_faces(image)
                    
                    if len(faces) > 0:
                        # Use the first detected face
                        face_bbox = faces[0]
                        face_region = self.face_detector.extract_face_region(
                            image, face_bbox, self.target_size
                        )
                        
                        # Extract LBPH features
                        lbph_features = self.lbph_extractor.extract_lbp_features(face_region)
                        
                        # Extract CNN features
                        cnn_features = self.cnn_extractor.extract_single_face(face_region)
                        
                        # Fuse features
                        fused_features = self.feature_fusion.fuse_single_sample(
                            lbph_features, cnn_features
                        )
                        
                        all_features.append(fused_features)
                        all_labels.append(person_name)
                        
                        if (i + 1) % 10 == 0:
                            print(f"  Processed {i + 1}/{len(images)} images")
                    
                except Exception as e:
                    print(f"Error processing image {i} for {person_name}: {e}")
        
        print(f"Extracted {len(all_features)} feature vectors")
        return np.array(all_features), all_labels
    
    def train_system(self, dataset_path: str, 
                    max_persons: int = 50,
                    min_images_per_person: int = 5,
                    max_images_per_person: int = None) -> Dict[str, any]:
        """
        Train the complete twin recognition system
        
        Args:
            dataset_path: Path to training dataset
            max_persons: Maximum number of persons to train on
            min_images_per_person: Minimum images per person
            max_images_per_person: Maximum images per person (for balancing)
            
        Returns:
            Training results
        """
        print("Starting system training...")
        start_time = time.time()
        
        # Load dataset
        dataset = self.load_dataset_from_lfw(
            dataset_path, max_persons, min_images_per_person, max_images_per_person
        )
        
        if len(dataset) < 2:
            raise ValueError("Need at least 2 persons for training")
        
        # Extract features
        features, labels = self.extract_features_from_dataset(dataset)
        
        # Train classifier
        training_results = self.classifier.train(features, labels)
        
        # Store in database
        self.person_database = dataset
        self.is_trained = True
        
        training_time = time.time() - start_time
        
        results = {
            'training_time': training_time,
            'num_persons': len(dataset),
            'num_features': len(features),
            'feature_dimension': features.shape[1],
            'classifier_results': training_results
        }
        
        print(f"Training completed in {training_time:.2f} seconds")
        return results
    
    def process_image(self, image: np.ndarray) -> Optional[Dict[str, any]]:
        """
        Process a single image for twin recognition
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Processing results or None if no face detected
        """
        if not self.is_trained:
            raise ValueError("System must be trained before processing")
        
        start_time = time.time()
        
        # Detect faces
        faces = self.face_detector.detect_faces(image)
        
        if len(faces) == 0:
            return None
        
        results = []
        
        for i, face_bbox in enumerate(faces):
            try:
                # Extract face region
                face_region = self.face_detector.extract_face_region(
                    image, face_bbox, self.target_size
                )
                
                # Extract features
                lbph_features = self.lbph_extractor.extract_lbp_features(face_region)
                cnn_features = self.cnn_extractor.extract_single_face(face_region)
                fused_features = self.feature_fusion.fuse_single_sample(
                    lbph_features, cnn_features
                )
                
                # Predict identity
                prediction = self.classifier.predict(fused_features.reshape(1, -1))[0]
                probabilities = self.classifier.predict_proba(fused_features.reshape(1, -1))[0]
                confidence = np.max(probabilities)
                
                result = {
                    'face_id': i,
                    'bbox': face_bbox,
                    'prediction': prediction,
                    'confidence': confidence,
                    'probabilities': probabilities
                }
                
                results.append(result)
                
            except Exception as e:
                print(f"Error processing face {i}: {e}")
        
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        
        return {
            'faces': results,
            'processing_time': processing_time,
            'total_faces': len(faces)
        }
    
    def compare_two_images(self, image1: np.ndarray, 
                          image2: np.ndarray,
                          threshold: float = 0.7) -> Dict[str, any]:
        """
        Compare two images for twin identification
        
        Args:
            image1: First image
            image2: Second image
            threshold: Similarity threshold
            
        Returns:
            Comparison results
        """
        if not self.is_trained:
            raise ValueError("System must be trained before comparison")
        
        start_time = time.time()
        
        # Process both images
        results1 = self.process_image(image1)
        results2 = self.process_image(image2)
        
        if results1 is None or results2 is None:
            return {
                'error': 'No face detected in one or both images',
                'results1': results1,
                'results2': results2
            }
        
        # Get the highest confidence face from each image
        face1 = max(results1['faces'], key=lambda x: x['confidence'])
        face2 = max(results2['faces'], key=lambda x: x['confidence'])
        
        # Extract features for comparison
        bbox1 = face1['bbox']
        bbox2 = face2['bbox']
        
        face_region1 = self.face_detector.extract_face_region(
            image1, bbox1, self.target_size
        )
        face_region2 = self.face_detector.extract_face_region(
            image2, bbox2, self.target_size
        )
        
        lbph1 = self.lbph_extractor.extract_lbp_features(face_region1)
        lbph2 = self.lbph_extractor.extract_lbp_features(face_region2)
        cnn1 = self.cnn_extractor.extract_single_face(face_region1)
        cnn2 = self.cnn_extractor.extract_single_face(face_region2)
        
        fused1 = self.feature_fusion.fuse_single_sample(lbph1, cnn1)
        fused2 = self.feature_fusion.fuse_single_sample(lbph2, cnn2)
        
        # Twin identification
        twin_result, twin_confidence = self.classifier.identify_twin_pair(
            fused1, fused2, threshold
        )
        
        processing_time = time.time() - start_time
        
        return {
            'twin_identification': twin_result,
            'confidence': twin_confidence,
            'face1_prediction': face1['prediction'],
            'face2_prediction': face2['prediction'],
            'face1_confidence': face1['confidence'],
            'face2_confidence': face2['confidence'],
            'processing_time': processing_time,
            'threshold_used': threshold
        }
    
    def process_video_stream(self, camera_index: int = 0, 
                           max_fps: int = 30,
                           display_window: bool = True) -> None:
        """
        Process video stream for real-time twin recognition
        
        Args:
            camera_index: Camera index for video capture
            max_fps: Maximum frames per second
            display_window: Whether to display video window
        """
        if not self.is_trained:
            raise ValueError("System must be trained before video processing")
        
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open camera {camera_index}")
        
        print("Starting video stream... Press 'q' to quit")
        
        frame_time = 1.0 / max_fps
        last_time = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            current_time = time.time()
            
            # Process frame if enough time has passed
            if current_time - last_time >= frame_time:
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                results = self.process_image(frame)
                
                if results:
                    # Draw results on frame
                    for face in results['faces']:
                        bbox = face['bbox']
                        x, y, w, h = bbox
                        
                        # Draw bounding box
                        color = (0, 255, 0) if face['confidence'] > 0.7 else (0, 0, 255)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        
                        # Draw label
                        label = f"{face['prediction']}: {face['confidence']:.2f}"
                        cv2.putText(frame, label, (x, y - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Draw FPS
                    fps = 1.0 / (current_time - last_time)
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                last_time = current_time
                
                if display_window:
                    cv2.imshow('Twin Recognition System', frame)
                
                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        if display_window:
            cv2.destroyAllWindows()
    
    def get_performance_stats(self) -> Dict[str, float]:
        """
        Get system performance statistics
        
        Returns:
            Performance statistics
        """
        if not self.processing_times:
            return {'error': 'No processing data available'}
        
        processing_times = np.array(self.processing_times)
        
        stats = {
            'avg_processing_time': np.mean(processing_times),
            'min_processing_time': np.min(processing_times),
            'max_processing_time': np.max(processing_times),
            'std_processing_time': np.std(processing_times),
            'avg_fps': 1.0 / np.mean(processing_times),
            'total_processed': len(processing_times)
        }
        
        return stats
    
    def save_system(self, base_path: str):
        """
        Save the complete trained system
        
        Args:
            base_path: Base path for saving system components
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained system")
        
        # Create directory if it doesn't exist
        os.makedirs(base_path, exist_ok=True)
        
        # Save classifier
        self.classifier.save_model(os.path.join(base_path, 'classifier.pkl'))
        
        # Save CNN model
        self.cnn_extractor.save_model(os.path.join(base_path, 'cnn_model.h5'))
        
        # Save person database
        person_db_file = os.path.join(base_path, 'person_database.pkl')
        joblib.dump(self.person_database, person_db_file)
        
        # Save configuration
        config = {
            'target_size': self.target_size,
            'is_trained': self.is_trained,
            'num_persons': len(self.person_database)
        }
        
        with open(os.path.join(base_path, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"System saved to {base_path}")
    
    def load_system(self, base_path: str):
        """
        Load a trained system
        
        Args:
            base_path: Base path for loading system components
        """
        # Load configuration
        with open(os.path.join(base_path, 'config.json'), 'r') as f:
            config = json.load(f)
        
        self.target_size = tuple(config['target_size'])
        self.is_trained = config['is_trained']
        
        # Load classifier
        self.classifier.load_model(os.path.join(base_path, 'classifier.pkl'))
        
        # Load CNN model
        self.cnn_extractor.load_model(os.path.join(base_path, 'cnn_model.h5'))
        
        # Load person database
        person_db_file = os.path.join(base_path, 'person_database.pkl')
        if os.path.exists(person_db_file):
            self.person_database = joblib.load(person_db_file)
        else:
            self.person_database = {}
        
        print(f"System loaded from {base_path}")
