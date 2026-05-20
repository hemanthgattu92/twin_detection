import cv2
import numpy as np
import os
from twin_recognition_system import TwinRecognitionSystem

def main():
    print('=== Twin Recognition System Demo ===')
    
    # Initialize system
    system = TwinRecognitionSystem(
        classifier_type='svm',
        fusion_method='concatenation',
        target_size=(224, 224)
    )
    
    # Check dataset
    dataset_path = 'lfw_funneled'
    if not os.path.exists(dataset_path):
        print(f'Dataset not found at {dataset_path}')
        print('Please ensure LFW dataset is downloaded and extracted')
        return
    
    print('Starting training...')
    results = system.train_system(
        dataset_path=dataset_path,
        max_persons=50,
        min_images_per_person=2
    )
    
    print(f'Training completed!')
    print(f'Persons trained: {results["num_persons"]}')
    print(f'Training time: {results["training_time"]:.2f}s')
    
    # Save system
    system.save_system('trained_system')
    print('System saved successfully!')

if __name__ == '__main__':
    main()
