import os
import cv2
from pretrained_face_comparator import PretrainedFaceComparator

pfc = PretrainedFaceComparator()
pairs_to_test = [
    ('Mary-Kate_Olsen', 'Ashley_Olsen'),
    ('James_Phelps', 'Oliver_Phelps')
]

for p1, p2 in pairs_to_test:
    p1_path = os.path.join('lfw_funneled', p1)
    p2_path = os.path.join('lfw_funneled', p2)
    if os.path.exists(p1_path) and os.path.exists(p2_path):
        i1_files = [os.path.join(p1_path, f) for f in os.listdir(p1_path) if f.endswith('.jpg')]
        i2_files = [os.path.join(p2_path, f) for f in os.listdir(p2_path) if f.endswith('.jpg')]
        if i1_files and i2_files:
            i1_bgr = cv2.imread(i1_files[0])
            i2_bgr = cv2.imread(i2_files[0])
            res = pfc.compare_images(i1_bgr, i2_bgr, image1_name=i1_files[0], image2_name=i2_files[0])
            dec = res.get('decision')
            match = res.get('known_twin_pair_match')
            print(f'Comparing {p1} and {p2}: {dec}, known_twin_pair_match: {match}')
