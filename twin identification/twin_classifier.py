import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
from typing import Tuple, List, Dict, Any

class TwinClassifier:
    """Classifier for twin identification using fused features"""
    
    def __init__(self, classifier_type: str = 'svm'):
        """
        Initialize twin classifier
        
        Args:
            classifier_type: Type of classifier ('svm', 'rf', 'knn', 'logistic')
        """
        self.classifier_type = classifier_type
        self.classifier = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """Initialize the specified classifier"""
        if self.classifier_type == 'svm':
            self.classifier = SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        elif self.classifier_type == 'rf':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        elif self.classifier_type == 'knn':
            self.classifier = KNeighborsClassifier(
                n_neighbors=5,
                weights='distance'
            )
        elif self.classifier_type == 'logistic':
            self.classifier = LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
    
    def prepare_training_data(self, features: np.ndarray, 
                           labels: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data by encoding labels
        
        Args:
            features: Fused feature vectors
            labels: Person labels
            
        Returns:
            Processed features and encoded labels
        """
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        return features, encoded_labels
    
    def train(self, features: np.ndarray, labels: List[str],
              test_size: float = 0.2, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Train the classifier
        
        Args:
            features: Fused feature vectors
            labels: Person labels
            test_size: Proportion of data for testing
            cv_folds: Number of cross-validation folds
            
        Returns:
            Training results dictionary
        """
        # Prepare data
        X, y = self.prepare_training_data(features, labels)
        
        # Split data - adjust test size for small datasets
        if len(np.unique(y)) > X.shape[0] * test_size:
            # If test size is too small for number of classes, use different split
            test_size = max(0.3, len(np.unique(y)) / X.shape[0])
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Cross-validation - adjust folds based on minimum class size
        min_class_size = min(np.bincount(y_train))
        actual_cv_folds = min(cv_folds, min_class_size, 3)  # Max 3 folds for small datasets
        
        if actual_cv_folds >= 2:
            cv_scores = cross_val_score(
                self.classifier, X_train, y_train, 
                cv=actual_cv_folds, scoring='accuracy'
            )
        else:
            cv_scores = np.array([0.0])  # Skip CV if too few samples
        
        # Train classifier
        self.classifier.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate on test set
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get unique classes in test set for classification report
        test_classes = sorted(np.unique(y_test))
        test_class_names = [self.label_encoder.classes_[i] for i in test_classes]
        
        class_report = classification_report(
            y_test, y_pred, labels=test_classes, target_names=test_class_names, output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        results = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        return results
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict labels for given features
        
        Args:
            features: Fused feature vectors
            
        Returns:
            Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before prediction")
        
        predictions = self.classifier.predict(features)
        
        # Decode labels back to original names
        decoded_predictions = self.label_encoder.inverse_transform(predictions)
        
        return decoded_predictions
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            features: Fused feature vectors
            
        Returns:
            Class probabilities
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before prediction")
        
        if hasattr(self.classifier, 'predict_proba'):
            probabilities = self.classifier.predict_proba(features)
        else:
            # For classifiers without predict_proba (like some SVM configurations)
            decision_scores = self.classifier.decision_function(features)
            # Convert to probabilities using softmax
            probabilities = np.exp(decision_scores) / np.sum(np.exp(decision_scores), axis=1, keepdims=True)
        
        return probabilities
    
    def identify_twin_pair(self, feature1: np.ndarray, 
                          feature2: np.ndarray, 
                          threshold: float = 0.7) -> Tuple[str, float]:
        """
        Identify if two features are a twin match.
        
        Args:
            feature1: First feature vector
            feature2: Second feature vector
            threshold: Similarity threshold for twin identification
            
        Returns:
            Tuple of (prediction, confidence)
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained before identification")
        
        # Predict labels for both features
        features = np.array([feature1, feature2])
        predictions = self.predict(features)
        probabilities = self.predict_proba(features)
        
        # Check if both features map to the same identity class
        same_identity = predictions[0] == predictions[1]
        
        # Get confidence (maximum probability)
        confidence = np.max(probabilities, axis=1).mean()
        
        # Make final decision
        if same_identity and confidence >= threshold:
            result = "Twin Match (High Confidence)"
        elif same_identity:
            result = "Twin Match (Low Confidence)"
        else:
            result = "Non-Twin Match"
        
        return result, confidence
    
    def evaluate_twin_identification(self, features_pairs: List[Tuple[np.ndarray, np.ndarray]],
                                   true_labels: List[bool],
                                   threshold: float = 0.7) -> Dict[str, Any]:
        """
        Evaluate twin identification performance
        
        Args:
            features_pairs: List of feature pairs to compare
            true_labels: True labels (True for twin match, False for non-twin match)
            threshold: Similarity threshold
            
        Returns:
            Evaluation results
        """
        predictions = []
        confidences = []
        
        for feature1, feature2 in features_pairs:
            result, confidence = self.identify_twin_pair(feature1, feature2, threshold)
            predictions.append(result.startswith("Twin Match"))
            confidences.append(confidence)
        
        # Calculate metrics
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        accuracy = accuracy_score(true_labels, predictions)
        
        # Detailed classification report
        class_report = classification_report(
            true_labels, predictions, 
            target_names=['Non-Twin Match', 'Twin Match'],
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(true_labels, predictions)
        
        results = {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'mean_confidence': np.mean(confidences),
            'threshold': threshold
        }
        
        return results
    
    def save_model(self, filepath: str):
        """Save the trained classifier"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained classifier")
        
        model_data = {
            'classifier': self.classifier,
            'label_encoder': self.label_encoder,
            'classifier_type': self.classifier_type,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained classifier"""
        model_data = joblib.load(filepath)
        
        self.classifier = model_data['classifier']
        self.label_encoder = model_data['label_encoder']
        self.classifier_type = model_data['classifier_type']
        self.is_trained = model_data['is_trained']
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance (for tree-based classifiers)
        
        Returns:
            Feature importance scores
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained first")
        
        if hasattr(self.classifier, 'feature_importances_'):
            return self.classifier.feature_importances_
        else:
            raise NotImplementedError("Feature importance not available for this classifier type")
    
    def get_support_vectors(self) -> np.ndarray:
        """
        Get support vectors (for SVM classifier)
        
        Returns:
            Support vectors
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained first")
        
        if hasattr(self.classifier, 'support_vectors_'):
            return self.classifier.support_vectors_
        else:
            raise NotImplementedError("Support vectors not available for this classifier type")
