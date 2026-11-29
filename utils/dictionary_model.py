# utils/dictionary_model.py

import numpy as np
import json
import torch
import logging
from typing import Optional, Dict, List, Union, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import torch.nn.functional as F

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration parameters (can be passed in from the outside or defined as global constants)
FEATURE_QUEUE_SIZE = 5
FEATURE_EMA_ALPHA = 0.9


@dataclass
class DictionaryModel:
    mask_name: str = ""
    mask_height: int = 1080
    mask_width: int = 1920
    promote_type: str = "mask"
    labels: Dict[int, 'ObjectInfo'] = field(default_factory=dict)
    device: Optional[torch.device] = None
    
    def __post_init__(self):
        """Automatically configure the device after initialization"""
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # logger.info(f"Using device: {self.device}")
    
    # ============ Core Principles Methodology ============
    def add_new_frame_annotation(
        self, 
        mask_list: Union[np.ndarray, torch.Tensor], 
        box_list: List, 
        label_list: List,
        logit_list: List = None,
        background_value: int = 0
    ) -> None:
        """
        Add new frame annotations
        
        Args:
            mask_list: List of binary masks
            box_list: List of bounding boxes [x1, y1, x2, y2]
            label_list: List of class names
            background_value: Background pixel value
        
        Raises:
            ValueError: If input shapes are invalid
        """
        # Validate inputs
        if len(mask_list) != len(box_list) != len(label_list):
            raise ValueError(
                f"Length mismatch: masks={len(mask_list)}, "
                f"boxes={len(box_list)}, labels={len(label_list)}"
            )
        
        if len(mask_list) == 0:
            logger.warning("Empty annotation list provided")
            self.labels = {}
            return
        
        try:
            # Convert and move to device
            if not torch.is_tensor(mask_list):
                mask_list = torch.as_tensor(mask_list, device=self.device)
            else:
                mask_list = mask_list.to(self.device)
            
            mask_img = torch.zeros(
                mask_list.shape[-2:], 
                dtype=torch.int64, 
                device=self.device
            )
            anno_2d = {}
            
            for idx, (mask, box, label) in enumerate(zip(mask_list, box_list, label_list)):
                final_index = background_value + idx + 1
                
                # Validate mask shape
                if mask.shape[0] != mask_img.shape[0] or mask.shape[1] != mask_img.shape[1]:
                    raise ValueError(
                        f"Mask shape {mask.shape} doesn't match image shape {mask_img.shape}"
                    )
                
                # Ensure mask is boolean
                if mask.dtype != torch.bool:
                    mask = mask > 0
                
                # Validate and sanitize box coordinates
                box = self._sanitize_box(box)
                
                # Assign mask values
                mask_img = torch.where(mask, torch.tensor(final_index, device=self.device), mask_img)
                logit_value = logit_list[idx] if logit_list and idx < len(logit_list) else 0.0

                new_annotation = ObjectInfo(
                    instance_id=final_index,
                    mask=mask.clone(),
                    class_name=str(label),
                    x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                    logit=logit_value,
                    device=self.device
                )
                anno_2d[final_index] = new_annotation
            
            self.mask_height = mask_img.shape[0]
            self.mask_width = mask_img.shape[1]
            self.labels = anno_2d

            self._mask_img = mask_img
            logger.info(f"Added {len(anno_2d)} annotations to frame")
            
        except Exception as e:
            logger.error(f"Failed to add annotations: {e}")
            raise

    def update_masks(
        self, 
        tracking_annotation_dict: 'DictionaryModel', 
        iou_threshold: float = 0.8, 
        objects_count: int = 0
    ) -> int:
        """
        Update/Track masks across frames
        
        Args:
            tracking_annotation_dict: Annotations from tracking model
            iou_threshold: IoU threshold for matching
            objects_count: Current object count
            
        Returns:
            Updated object count
        """
        if not tracking_annotation_dict.labels:
            logger.debug("No tracking labels found, keeping current labels")
            return objects_count

        updated_masks = {}
        used_tracking_ids = set()
        unmatched_masks = []
        
        # First pass: match existing objects
        for seg_obj_id, seg_mask in self.labels.items():
            # Null checks
            if self._is_empty_mask(seg_mask):
                continue

            best_iou = 0.0
            best_match_id = None
            
            # Find best matching tracking object
            for object_id, object_info in tracking_annotation_dict.labels.items():
                if self._is_empty_mask(object_info) or object_id in used_tracking_ids:
                    continue
                    
                try:
                    iou = self.calculate_iou_between_masks(
                        seg_mask.mask, 
                        object_info.mask
                    )
                except Exception as e:
                    logger.warning(f"IoU calculation failed: {e}")
                    continue
                
                if iou > iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_match_id = object_id

            # Create new ObjectInfo
            new_mask_copy = self._create_object_info_copy(seg_mask)

            if best_match_id is not None:
                # Update with existing ID
                new_mask_copy.instance_id = best_match_id
                used_tracking_ids.add(best_match_id)
                updated_masks[best_match_id] = new_mask_copy
                logger.debug(f"Matched object {seg_obj_id} -> {best_match_id} (IoU: {best_iou:.3f})")
            else:
                # New object
                unmatched_masks.append((seg_obj_id, new_mask_copy))

        # Second pass: assign new IDs to unmatched masks
        for seg_obj_id, new_mask_copy in unmatched_masks:
            objects_count += 1
            new_mask_copy.instance_id = objects_count
            updated_masks[objects_count] = new_mask_copy
            logger.debug(f"New object assigned ID: {objects_count}")

        self.labels = updated_masks
        logger.info(f"Updated masks: {len(updated_masks)} objects (total count: {objects_count})")
        return objects_count

    def update_all_boxes(self) -> None:
        """
        Batch update the bounding boxes of all objects
        When the mask changes, call this method to recalculate the bounding boxes of all objects
        """
        for obj in self.labels.values():
            obj.update_box()
        logger.debug(f"Updated boxes for {len(self.labels)} objects")

    def update_box(self, instance_id: int) -> Optional[List[int]]:
        """
        Update the bounding box of the specified object
        
        Args:
            instance_id: object ID
            
        Returns:
            The updated bounding box returns None if the object does not exist
        """
        obj = self.labels.get(instance_id)
        if obj is None:
            logger.warning(f"Object {instance_id} not found")
            return None
        return obj.update_box()

    # ============ Query Methods ============
    def get_target_class_name(self, instance_id: int) -> str:
        """
        Get class name for a specific instance ID.
        
        Args:
            instance_id: Instance ID
            
        Returns:
            Class name string, or empty string if not found
        """
        if instance_id in self.labels:
            return self.labels[instance_id].class_name
        return ""
    
    def get_target_logit(self, instance_id: int) -> float:
        """
        Get logit value for a specific instance ID.
        
        Args:
            instance_id: Instance ID
            
        Returns:
            Logit value, or 0.0 if not found
        """
        if instance_id in self.labels:
            return self.labels[instance_id].logit
        return 0.0
    
    def get_target_mask(self, instance_id: int) -> Optional[torch.Tensor]:
        """
        Get mask for a specific instance ID.
        
        Args:
            instance_id: Instance ID
            
        Returns:
            Mask tensor, or None if not found
        """
        if instance_id in self.labels:
            return self.labels[instance_id].mask
        return None
    
    def get_target_box(self, instance_id: int) -> Optional[List[int]]:
        """
        Get bounding box for a specific instance ID.
        
        Args:
            instance_id: Instance ID
            
        Returns:
            Bounding box [x1, y1, x2, y2], or None if not found
        """
        if instance_id in self.labels:
            obj = self.labels[instance_id]
            return [obj.x1, obj.y1, obj.x2, obj.y2]
        return None

    def get_all_class_names(self) -> Dict[int, str]:
        """Obtain the category names of all objects"""
        return {obj_id: obj.class_name for obj_id, obj in self.labels.items()}

    def get_all_boxes(self) -> Dict[int, List[int]]:
        """Get the bounding boxes of all objects"""
        return {obj_id: [obj.x1, obj.y1, obj.x2, obj.y2] 
                for obj_id, obj in self.labels.items()}

    def get_all_logits(self) -> Dict[int, float]:
        """Obtain the confidence levels of all objects"""
        return {obj_id: obj.logit for obj_id, obj in self.labels.items()}

    def get_object_count(self) -> int:
        """Obtain the number of objects"""
        return len(self.labels)

    @staticmethod
    def get_mask_area(obj_info: 'ObjectInfo') -> int:
        """Obtain the area of mask"""
        if obj_info is None or obj_info.mask is None:
            return 0
        try:
            if torch.is_tensor(obj_info.mask):
                return int(obj_info.mask.sum().item())
            elif isinstance(obj_info.mask, np.ndarray):
                return int(np.sum(obj_info.mask))
            return 0
        except Exception:
            return 0

    def is_empty(self) -> bool:
        """Check if there is no object"""
        return len(self.labels) == 0

    # ============ Utility Methods ============
    @staticmethod
    def calculate_iou_between_masks(
        mask1: Union[np.ndarray, torch.Tensor], 
        mask2: Union[np.ndarray, torch.Tensor]
    ) -> float:
        """
        Calculate IoU between two masks with robust error handling
        
        Returns:
            IoU value between 0 and 1
        """
        try:
            # Convert to tensors
            if not torch.is_tensor(mask1):
                mask1 = torch.as_tensor(mask1, dtype=torch.float32)
            if not torch.is_tensor(mask2):
                mask2 = torch.as_tensor(mask2, dtype=torch.float32)
            
            if mask1.device != mask2.device:
                mask2 = mask2.to(mask1.device)

            # Handle empty masks
            sum1 = mask1.sum()
            sum2 = mask2.sum()
            if sum1 == 0 or sum2 == 0:
                return 0.0
            
            # Resize if dimensions don't match
            if mask1.shape != mask2.shape:
                # Use interpolation instead of cv2.resize for better GPU support
                mask2 = F.interpolate(
                    mask2.unsqueeze(0).unsqueeze(0),
                    size=mask1.shape,
                    mode='nearest'
                ).squeeze()
            
            # Calculate IoU
            intersection = torch.sum(mask1 * mask2)
            union = torch.sum(mask1) + torch.sum(mask2) - intersection
            
            if union == 0:
                return 0.0
            
            return float((intersection / union).item())
            
        except Exception as e:
            logger.error(f"Error calculating IoU: {e}")
            return 0.0

    @staticmethod
    def calculate_iou_between_boxes(
        box1: Union[List, Tuple], 
        box2: Union[List, Tuple]
    ) -> float:
        """
        Calculate IoU between two bounding boxes
        
        Args:
            box1, box2: [x1, y1, x2, y2]
        
        Returns:
            IoU value between 0 and 1
        """
        try:
            # Validate boxes
            if len(box1) != 4 or len(box2) != 4:
                return 0.0
            
            # Compute intersection
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[2], box2[2])
            y2 = min(box1[3], box2[3])
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            intersection = (x2 - x1) * (y2 - y1)
            
            # Compute union
            area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
            area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
            union = area1 + area2 - intersection
            
            if union <= 0:
                return 0.0
                
            return float(intersection) / float(union)
            
        except Exception as e:
            logger.error(f"Error calculating box IoU: {e}")
            return 0.0

    @staticmethod
    def calculate_cosine_similarity(feat1: Optional[np.ndarray], feat2: Optional[np.ndarray]) -> float:
        """Calculate the cosine similarity of two L2 normalized features"""
        if feat1 is None or feat2 is None:
            return 0.0
        try:
            f1 = feat1.astype(np.float32).flatten()
            f2 = feat2.astype(np.float32).flatten()
            if f1.shape != f2.shape:
                return 0.0
            n1 = np.linalg.norm(f1)
            n2 = np.linalg.norm(f2)
            if n1 < 1e-8 or n2 < 1e-8:
                return 0.0
            return float(np.dot(f1 / n1, f2 / n2))
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0

    def clear(self) -> None:
        """Clear all objects"""
        self.labels = {}
        self._mask_img = None
        logger.debug("Cleared all objects")

    # Helper methods
    @staticmethod
    def _sanitize_box(box: Union[List, Tuple]) -> List[int]:
        """Sanitize and validate box coordinates"""
        if len(box) != 4:
            raise ValueError(f"Invalid box format: {box}")
        
        x1, y1, x2, y2 = map(int, box)
        # Ensure x2 > x1 and y2 > y1
        if x1 >= x2:
            x1, x2 = x2, x1 + 1
        if y1 >= y2:
            y1, y2 = y2, y1 + 1
            
        return [x1, y1, x2, y2]

    def _is_empty_mask(self, obj_info: 'ObjectInfo') -> bool:
        """Check if an ObjectInfo has empty or invalid mask"""
        if obj_info is None or obj_info.mask is None:
            return True
        
        try:
            if torch.is_tensor(obj_info.mask):
                return obj_info.mask.sum() == 0
            elif isinstance(obj_info.mask, np.ndarray):
                return obj_info.mask.sum() == 0
            else:
                return True
        except Exception:
            return True

    def _create_object_info_copy(self, source: 'ObjectInfo') -> 'ObjectInfo':
        """Create a deep copy of ObjectInfo without referencing original mask"""
        # Copy mask
        if torch.is_tensor(source.mask):
            mask_copy = source.mask.clone()
        elif isinstance(source.mask, np.ndarray):
            mask_copy = source.mask.copy()
        else:
            mask_copy = None
            
        feature_copy = None
        if source.feature is not None:
            feature_copy = source.feature.copy()

        return ObjectInfo(
            instance_id=0,
            mask=mask_copy,
            class_name=source.class_name,
            x1=source.x1, y1=source.y1,
            x2=source.x2, y2=source.y2,
            logit=source.logit,
            device=self.device,
            feature=feature_copy,
        )

    # ============ Serialization Methods ============
    def save_empty_mask_and_json(
        self, 
        mask_data_dir: Union[str, Path], 
        json_data_dir: Union[str, Path], 
        image_name_list: Optional[List[str]] = None
    ) -> None:
        """
        Save empty mask and JSON files
        
        Args:
            mask_data_dir: Directory to save masks
            json_data_dir: Directory to save JSON files
            image_name_list: List of image names (optional)
        """
        mask_data_dir = Path(mask_data_dir)
        json_data_dir = Path(json_data_dir)
        
        # Create directories
        mask_data_dir.mkdir(parents=True, exist_ok=True)
        json_data_dir.mkdir(parents=True, exist_ok=True)

        if len(self.labels) > 65535:
            dtype = np.uint32
        else:
            dtype = np.uint16
        
        mask_img = torch.zeros(
            (self.mask_height, self.mask_width), 
            dtype=torch.int64,
            device=self.device
        ).cpu().numpy().astype(dtype)
        
        if image_name_list:
            for image_base_name in image_name_list:
                image_base_name = Path(image_base_name).stem
                mask_name = "mask_" + image_base_name + ".npy"
                
                mask_path = mask_data_dir / mask_name
                np.save(mask_path, mask_img)
                
                json_path = json_data_dir / mask_name.replace(".npy", ".json")
                self.to_json(str(json_path))
                logger.debug(f"Saved empty mask: {mask_path}")
        else:
            if not self.mask_name:
                raise ValueError("mask_name is required when image_name_list is None")
            
            # Ensure mask_name has .npy extension
            if not self.mask_name.endswith('.npy'):
                mask_name = self.mask_name + '.npy'
            else:
                mask_name = self.mask_name
            
            mask_path = mask_data_dir / mask_name
            np.save(mask_path, mask_img)
            
            json_path = json_data_dir / mask_name.replace(".npy", ".json")
            self.to_json(str(json_path))
            logger.debug(f"Saved empty mask: {mask_path}")

    def to_dict(self) -> Dict:
        """Convert to dictionary with error handling"""
        labels_dict = {}
        for k, v in self.labels.items():
            if v is not None:
                try:
                    labels_dict[str(k)] = v.to_dict()
                except Exception as e:
                    logger.warning(f"Failed to serialize object {k}: {e}")
                    raise
                    
        return {
            "mask_name": self.mask_name,
            "mask_height": self.mask_height,
            "mask_width": self.mask_width,
            "promote_type": self.promote_type,
            "labels": labels_dict
        }
    
    def to_json(self, json_file: Union[str, Path]) -> None:
        """Save to JSON file with error handling"""
        try:
            with open(json_file, "w") as f:
                json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save JSON to {json_file}: {e}")
            raise
            
    def from_json(self, json_file: Union[str, Path]) -> 'DictionaryModel':
        """Load from JSON file with error handling"""
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            
            self.mask_name = data.get("mask_name", "")
            self.mask_height = data.get("mask_height", 1080)
            self.mask_width = data.get("mask_width", 1920)
            self.promote_type = data.get("promote_type", "mask")
            
            labels_data = data.get("labels", {})
            self.labels = {}
            for k, v in labels_data.items():
                try:
                    instance_id = int(k)
                    # Restore mask from file if needed
                    self.labels[instance_id] = ObjectInfo(
                        instance_id=v.get("instance_id", 0),
                        class_name=v.get("class_name", ""),
                        x1=v.get("x1", 0),
                        y1=v.get("y1", 0),
                        x2=v.get("x2", 0),
                        y2=v.get("y2", 0),
                        logit=v.get("logit", 0.0),
                        mask=None,
                        device=self.device
                    )
                except Exception as e:
                    logger.warning(f"Failed to load object {k}: {e}")
                    raise
                    
            return self
            
        except Exception as e:
            logger.error(f"Failed to load JSON from {json_file}: {e}")
            raise


@dataclass
class ObjectInfo:
    instance_id: int = 0
    mask: Optional[torch.Tensor] = None
    class_name: str = ""
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    logit: float = 0.0
    device: Optional[torch.device] = None
    feature: Optional[np.ndarray] = None

    def __post_init__(self):
        """Initialize device if not set"""
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self._mask_img = None
        
        # Move mask to device if it's a tensor
        if torch.is_tensor(self.mask) and self.mask.device != self.device:
            self.mask = self.mask.to(self.device)

    def get_mask(self) -> Optional[torch.Tensor]:
        return self.mask
    
    def get_id(self) -> int:
        return self.instance_id

    def update_box(self) -> List[int]:
        """Update bounding box from mask with error handling"""
        if self.mask is None:
            logger.debug("Mask is None, skipping box update")
            return []
        
        try:
            # Convert to tensor if needed
            if isinstance(self.mask, np.ndarray):
                mask_tensor = torch.as_tensor(self.mask, device=self.device)
            else:
                mask_tensor = self.mask.to(self.device)
            
            # Find non-zero indices
            nonzero_indices = torch.nonzero(mask_tensor)
            
            if nonzero_indices.size(0) == 0:
                logger.debug("Empty mask, skipping box update")
                return []
            
            # Calculate bounds
            y_min, x_min = torch.min(nonzero_indices, dim=0)[0]
            y_max, x_max = torch.max(nonzero_indices, dim=0)[0]
            
            # Update box coordinates
            self.x1 = int(x_min.item())
            self.y1 = int(y_min.item())
            self.x2 = int(x_max.item())
            self.y2 = int(y_max.item())
            
            return [self.x1, self.y1, self.x2, self.y2]
            
        except Exception as e:
            logger.error(f"Failed to update box: {e}")
            return []

    def to_dict(self) -> Dict:
        """Convert to dictionary, excluding mask for JSON serialization"""
        return {
            "instance_id": self.instance_id,
            "class_name": self.class_name,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "logit": self.logit
        }