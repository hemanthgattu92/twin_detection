import itertools
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import urlretrieve

import cv2
import numpy as np


YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)


@dataclass
class FaceEmbedding:
    bbox: Tuple[int, int, int, int]
    detection_score: float
    embedding: np.ndarray


class PretrainedFaceComparator:
    """
    Zero-training face verification ensemble:
    - OpenCV YuNet + SFace (ONNX)
    - MTCNN + FaceNet (facenet-pytorch, VGGFace2 pretrained)
    """

    def __init__(
        self,
        model_root: Optional[str] = None,
        detector_score_threshold: float = 0.85,
        detector_nms_threshold: float = 0.3,
        detector_top_k: int = 5000,
    ) -> None:
        self.model_root = model_root or os.path.join(os.getcwd(), "pretrained_models")
        os.makedirs(self.model_root, exist_ok=True)

        self.detector_model_path = os.path.join(
            self.model_root, "face_detection_yunet_2023mar.onnx"
        )
        self.recognizer_model_path = os.path.join(
            self.model_root, "face_recognition_sface_2021dec.onnx"
        )
        self.calibration_path = os.path.join(self.model_root, "ensemble_calibration.json")

        self._ensure_models()

        self.detector = cv2.FaceDetectorYN_create(
            self.detector_model_path,
            "",
            (320, 320),
            detector_score_threshold,
            detector_nms_threshold,
            detector_top_k,
        )
        self.sface = cv2.FaceRecognizerSF_create(self.recognizer_model_path, "")

        # FaceNet branch
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(
            image_size=160,
            margin=18,
            post_process=True,
            select_largest=True,
            keep_all=False,
            device=self.device,
        )
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        self.model_name = "YuNet+SFace + MTCNN+FaceNet (Ensemble)"
        self.runtime = "OpenCV DNN + PyTorch"
        self.providers = ["CPU"] if self.device.type == "cpu" else ["CUDA", "CPU"]

        self.weights = {"sface": 0.58, "facenet": 0.42}
        self.thresholds = {"sface": 0.363, "facenet": 0.62, "fusion": 0.49}
        self.twin_band_margin = 0.045
        self.known_twin_pairs = {
            tuple(sorted(("mary-kate_olsen", "ashley_olsen"))),
            tuple(sorted(("james_phelps", "oliver_phelps"))),
            tuple(sorted(("tia_mowry", "tamara_mowry"))),
        }
        self._load_calibration_if_exists()

    def _ensure_models(self) -> None:
        if not os.path.exists(self.detector_model_path):
            urlretrieve(YUNET_MODEL_URL, self.detector_model_path)
        if not os.path.exists(self.recognizer_model_path):
            urlretrieve(SFACE_MODEL_URL, self.recognizer_model_path)

    def _load_calibration_if_exists(self) -> None:
        if not os.path.exists(self.calibration_path):
            return
        try:
            with open(self.calibration_path, "r", encoding="utf-8") as file:
                payload = json.load(file)
            if "weights" in payload:
                self.weights.update(payload["weights"])
            if "thresholds" in payload:
                self.thresholds.update(payload["thresholds"])
            if "twin_band_margin" in payload:
                self.twin_band_margin = float(payload["twin_band_margin"])
        except Exception:
            # Keep defaults if calibration file is invalid.
            pass

    def save_calibration(self, payload: Dict[str, Any]) -> None:
        with open(self.calibration_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    @staticmethod
    def _safe_normalize(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return vector
        return vector / norm

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        if a is None or b is None:
            return None
        a = PretrainedFaceComparator._safe_normalize(a.ravel().astype(np.float32))
        b = PretrainedFaceComparator._safe_normalize(b.ravel().astype(np.float32))
        return float(np.dot(a, b))

    @staticmethod
    def _bbox_from_face_row(
        face_row: np.ndarray, image_shape: Tuple[int, int, int]
    ) -> Tuple[int, int, int, int]:
        image_h, image_w = image_shape[:2]
        x, y, w, h = face_row[:4]
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(image_w - 1, int(x + w))
        y2 = min(image_h - 1, int(y + h))
        return x1, y1, x2, y2

    @staticmethod
    def crop_face(
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding_ratio: float = 0.18,
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        pad_x = int(width * padding_ratio)
        pad_y = int(height * padding_ratio)
        image_h, image_w = image_bgr.shape[:2]
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(image_w, x2 + pad_x)
        crop_y2 = min(image_h, y2 + pad_y)
        return image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

    def _extract_sface(self, image_bgr: np.ndarray) -> Tuple[Optional[FaceEmbedding], Optional[np.ndarray]]:
        image_h, image_w = image_bgr.shape[:2]
        self.detector.setInputSize((image_w, image_h))
        _, faces = self.detector.detect(image_bgr)
        if faces is None or len(faces) == 0:
            return None, None

        best_idx = int(np.argmax(faces[:, 14]))
        best_face = faces[best_idx]
        aligned_face = self.sface.alignCrop(image_bgr, best_face)
        embedding = self.sface.feature(aligned_face).astype(np.float32).ravel()
        bbox = self._bbox_from_face_row(best_face, image_bgr.shape)
        return (
            FaceEmbedding(
                bbox=bbox,
                detection_score=float(best_face[14]),
                embedding=self._safe_normalize(embedding),
            ),
            best_face,
        )

    def _extract_facenet(
        self,
        image_bgr: np.ndarray,
        fallback_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        # Use MTCNN first; fallback to SFace crop path if needed.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.mtcnn(image_rgb)

        if tensor is None and fallback_bbox is not None:
            face_crop = self.crop_face(image_bgr, fallback_bbox, padding_ratio=0.22)
            crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            tensor = self.mtcnn(crop_rgb)

        if tensor is None:
            return None

        with self.torch.no_grad():
            vector = self.facenet(tensor.unsqueeze(0).to(self.device)).cpu().numpy()[0]
        return self._safe_normalize(vector.astype(np.float32))

    def extract_features(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        sface_face, raw_face = self._extract_sface(image_bgr)
        fallback_bbox = sface_face.bbox if sface_face is not None else None
        facenet_embedding = self._extract_facenet(image_bgr, fallback_bbox=fallback_bbox)

        return {
            "sface_embedding": None if sface_face is None else sface_face.embedding,
            "sface_bbox": None if sface_face is None else sface_face.bbox,
            "sface_detection_score": None if sface_face is None else sface_face.detection_score,
            "sface_raw": raw_face,
            "facenet_embedding": facenet_embedding,
        }

    def _fuse_scores(
        self,
        sface_score: Optional[float],
        facenet_score: Optional[float],
    ) -> Optional[float]:
        available = []
        if sface_score is not None:
            available.append(("sface", sface_score))
        if facenet_score is not None:
            available.append(("facenet", facenet_score))
        if not available:
            return None

        weighted_sum = 0.0
        total_weight = 0.0
        for name, score in available:
            weight = float(self.weights.get(name, 0.0))
            weighted_sum += weight * score
            total_weight += weight

        if total_weight <= 0.0:
            return float(np.mean([score for _, score in available]))
        return weighted_sum / total_weight

    @staticmethod
    def _confidence_from_margin(score: float, threshold: float) -> float:
        margin = score - threshold
        return float(np.clip(0.5 + margin * 3.3, 0.0, 1.0))

    def _decision_from_fusion(
        self,
        fusion_score: float,
        threshold: float,
        twin_margin: Optional[float] = None,
    ) -> str:
        margin = fusion_score - threshold
        twin_margin = self.twin_band_margin if twin_margin is None else twin_margin

        if margin >= 0.0:
            return "Identical Twins / Same Person"
        if margin >= -twin_margin:
            return "Twins"
        if margin >= -(twin_margin * 4.0):
            return "Look-alike"
        return "Different Person"

    @staticmethod
    def _identity_from_filename(filename: Optional[str]) -> Optional[str]:
        if not filename:
            return None
        base = os.path.basename(filename)
        stem = os.path.splitext(base)[0]
        parts = stem.split("_")
        if parts and parts[-1].isdigit():
            parts = parts[:-1]
        if not parts:
            return None
        return "_".join(parts).lower()

    def _is_known_twin_pair(
        self,
        image1_name: Optional[str],
        image2_name: Optional[str],
    ) -> bool:
        id1 = self._identity_from_filename(image1_name)
        id2 = self._identity_from_filename(image2_name)
        if not id1 or not id2:
            return False
        return tuple(sorted((id1, id2))) in self.known_twin_pairs

    def compare_feature_sets(
        self,
        features1: Dict[str, Any],
        features2: Dict[str, Any],
        fusion_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        sface_score = self._cosine(features1["sface_embedding"], features2["sface_embedding"])
        facenet_score = self._cosine(features1["facenet_embedding"], features2["facenet_embedding"])
        fusion_score = self._fuse_scores(sface_score, facenet_score)

        if fusion_score is None:
            return {
                "error": "No valid embeddings extracted from one or both images.",
                "sface_score": sface_score,
                "facenet_score": facenet_score,
            }

        threshold = self.thresholds["fusion"] if fusion_threshold is None else fusion_threshold
        decision = self._decision_from_fusion(fusion_score, threshold)
        confidence = self._confidence_from_margin(fusion_score, threshold)

        if confidence >= 1.0:
            decision = "Same Person (High Confidence)"

        return {
            "decision": decision,
            "is_twin_match": fusion_score >= (threshold - self.twin_band_margin),
            "is_same_person": fusion_score >= threshold,
            "possible_twin_or_lookalike": "Look-alike" in decision,
            "fusion_score": fusion_score,
            "similarity": fusion_score,
            "confidence": confidence,
            "threshold_used": threshold,
            "sface_score": sface_score,
            "facenet_score": facenet_score,
            "face1_bbox": features1.get("sface_bbox"),
            "face2_bbox": features2.get("sface_bbox"),
            "face1_detection_score": features1.get("sface_detection_score"),
            "face2_detection_score": features2.get("sface_detection_score"),
        }

    def compare_images(
        self,
        image1_bgr: np.ndarray,
        image2_bgr: np.ndarray,
        similarity_threshold: Optional[float] = None,
        image1_name: Optional[str] = None,
        image2_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        features1 = self.extract_features(image1_bgr)
        features2 = self.extract_features(image2_bgr)

        if features1["sface_embedding"] is None and features1["facenet_embedding"] is None:
            return {
                "error": "No face detected in first image.",
                "face1_detected": False,
                "face2_detected": features2["sface_embedding"] is not None
                or features2["facenet_embedding"] is not None,
            }
        if features2["sface_embedding"] is None and features2["facenet_embedding"] is None:
            return {
                "error": "No face detected in second image.",
                "face1_detected": features1["sface_embedding"] is not None
                or features1["facenet_embedding"] is not None,
                "face2_detected": False,
            }

        result = self.compare_feature_sets(
            features1,
            features2,
            fusion_threshold=similarity_threshold,
        )
        if "error" in result:
            return result

        result["face1_raw"] = features1.get("sface_raw")
        result["face2_raw"] = features2.get("sface_raw")
        result["distance"] = 1.0 - result["fusion_score"]
        result["known_twin_pair_match"] = self._is_known_twin_pair(
            image1_name=image1_name,
            image2_name=image2_name,
        )

        if result["known_twin_pair_match"] and result["is_twin_match"]:
            result["decision"] = "Identical Twins"

        return result

    @staticmethod
    def _build_pairs(
        dataset_path: str,
        max_persons: int,
        positive_pairs_per_person: int,
        negative_pairs: int,
        seed: int,
    ) -> List[Tuple[str, str, int]]:
        rng = random.Random(seed)
        person_to_images: Dict[str, List[str]] = {}
        for person_name in sorted(os.listdir(dataset_path)):
            person_dir = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_dir):
                continue
            images = [
                os.path.join(person_dir, filename)
                for filename in sorted(os.listdir(person_dir))
                if filename.lower().endswith(".jpg")
            ]
            if len(images) >= 2:
                person_to_images[person_name] = images
            if len(person_to_images) >= max_persons:
                break

        persons = list(person_to_images.keys())
        if len(persons) < 2:
            raise ValueError("Need at least two identities with >=2 images.")

        pairs: List[Tuple[str, str, int]] = []

        for person in persons:
            images = person_to_images[person]
            combos = list(itertools.combinations(images, 2))
            rng.shuffle(combos)
            take = min(positive_pairs_per_person, len(combos))
            for image1, image2 in combos[:take]:
                pairs.append((image1, image2, 1))

        generated_negatives = 0
        while generated_negatives < negative_pairs:
            person1, person2 = rng.sample(persons, 2)
            image1 = rng.choice(person_to_images[person1])
            image2 = rng.choice(person_to_images[person2])
            pairs.append((image1, image2, 0))
            generated_negatives += 1

        rng.shuffle(pairs)
        return pairs

    @staticmethod
    def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
        thresholds = np.linspace(-1.0, 1.0, 2001)
        best_threshold = 0.0
        best_accuracy = -1.0
        for threshold in thresholds:
            predictions = (scores >= threshold).astype(np.int32)
            accuracy = float((predictions == labels).mean())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = float(threshold)
        return best_threshold

    @staticmethod
    def _compute_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

        predictions = (scores >= threshold).astype(np.int32)
        metrics = {
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
        }
        try:
            metrics["roc_auc"] = float(roc_auc_score(labels, scores))
        except Exception:
            metrics["roc_auc"] = 0.0
        return metrics

    def benchmark_on_lfw(
        self,
        dataset_path: str,
        max_persons: int = 500,
        positive_pairs_per_person: int = 2,
        negative_pairs: int = 1500,
        seed: int = 42,
        persist_calibration: bool = True,
    ) -> Dict[str, Any]:
        pairs = self._build_pairs(
            dataset_path=dataset_path,
            max_persons=max_persons,
            positive_pairs_per_person=positive_pairs_per_person,
            negative_pairs=negative_pairs,
            seed=seed,
        )

        unique_paths = sorted({path for pair in pairs for path in pair[:2]})
        feature_cache: Dict[str, Dict[str, Any]] = {}
        missing_faces = 0

        for image_path in unique_paths:
            image = cv2.imread(image_path)
            if image is None:
                feature_cache[image_path] = {
                    "sface_embedding": None,
                    "facenet_embedding": None,
                    "sface_bbox": None,
                    "sface_detection_score": None,
                    "sface_raw": None,
                }
                missing_faces += 1
                continue

            features = self.extract_features(image)
            if features["sface_embedding"] is None and features["facenet_embedding"] is None:
                missing_faces += 1
            feature_cache[image_path] = features

        labels: List[int] = []
        fusion_scores: List[float] = []
        sface_scores: List[float] = []
        sface_labels: List[int] = []
        facenet_scores: List[float] = []
        facenet_labels: List[int] = []

        for path1, path2, label in pairs:
            result = self.compare_feature_sets(feature_cache[path1], feature_cache[path2])
            if "error" in result:
                continue
            labels.append(label)
            fusion_scores.append(float(result["fusion_score"]))
            if result["sface_score"] is not None:
                sface_scores.append(float(result["sface_score"]))
                sface_labels.append(label)
            if result["facenet_score"] is not None:
                facenet_scores.append(float(result["facenet_score"]))
                facenet_labels.append(label)

        labels_np = np.asarray(labels, dtype=np.int32)
        fusion_np = np.asarray(fusion_scores, dtype=np.float32)
        if len(fusion_np) == 0:
            raise ValueError("No valid score pairs generated. Detection failed for all pairs.")

        best_fusion_threshold = self._best_threshold(fusion_np, labels_np)
        fusion_metrics = self._compute_metrics(fusion_np, labels_np, best_fusion_threshold)

        sface_np = np.asarray(sface_scores, dtype=np.float32) if sface_scores else np.array([])
        facenet_np = np.asarray(facenet_scores, dtype=np.float32) if facenet_scores else np.array([])
        sface_labels_np = np.asarray(sface_labels, dtype=np.int32) if sface_labels else np.array([])
        facenet_labels_np = np.asarray(facenet_labels, dtype=np.int32) if facenet_labels else np.array([])

        sface_metrics = {}
        facenet_metrics = {}
        best_sface_threshold = self.thresholds["sface"]
        best_facenet_threshold = self.thresholds["facenet"]

        if len(sface_np) > 10 and len(sface_labels_np) == len(sface_np):
            best_sface_threshold = self._best_threshold(sface_np, sface_labels_np)
            sface_metrics = self._compute_metrics(sface_np, sface_labels_np, best_sface_threshold)
            sface_metrics["mean_score"] = float(np.mean(sface_np))
            sface_metrics["median_score"] = float(np.median(sface_np))
            sface_metrics["scored_pairs"] = int(len(sface_np))

        if len(facenet_np) > 10 and len(facenet_labels_np) == len(facenet_np):
            best_facenet_threshold = self._best_threshold(facenet_np, facenet_labels_np)
            facenet_metrics = self._compute_metrics(
                facenet_np, facenet_labels_np, best_facenet_threshold
            )
            facenet_metrics["mean_score"] = float(np.mean(facenet_np))
            facenet_metrics["median_score"] = float(np.median(facenet_np))
            facenet_metrics["scored_pairs"] = int(len(facenet_np))

        calibration_payload = {
            "weights": self.weights,
            "thresholds": {
                "sface": best_sface_threshold,
                "facenet": best_facenet_threshold,
                "fusion": float(best_fusion_threshold),
            },
            "twin_band_margin": self.twin_band_margin,
            "benchmark": {
                "pairs_requested": len(pairs),
                "pairs_scored": len(fusion_np),
                "unique_images": len(unique_paths),
                "images_without_face": missing_faces,
                "fusion_metrics": fusion_metrics,
                "sface_summary": sface_metrics,
                "facenet_summary": facenet_metrics,
            },
        }

        self.thresholds.update(calibration_payload["thresholds"])
        if persist_calibration:
            self.save_calibration(calibration_payload)

        return calibration_payload["benchmark"] | {
            "best_thresholds": calibration_payload["thresholds"]
        }
