# utils/common_utils.py

import os
import json
import cv2
import numpy as np
from dataclasses import dataclass
import supervision as sv
import random
import shutil
from tqdm import tqdm
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """Visualization Configuration Class"""
    alpha: float = 0.5  # Mask transparency
    box_color: Tuple[int, int, int] = (0, 255, 0)  # Bounding box color
    box_thickness: int = 2  # Bounding box line width
    text_color: Tuple[int, int, int] = (255, 255, 255)  # Text color (white by default)
    text_scale: float = 0.5  # font-size
    text_thickness: int = 2  # font-weight
    use_supervision: bool = True  # Whether to use the supervision library


class CommonUtils:
    """General utility class providing file operations and visualization functions"""
    
    # Predefined base colors for important/small objects
    BASE_COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 128, 0), (255, 0, 128),
        (128, 255, 0), (0, 255, 128), (128, 0, 255), (0, 128, 255),
        (255, 128, 128), (128, 255, 128), (128, 128, 255),
        (255, 255, 128), (255, 128, 255), (128, 255, 255),
    ]

    # Expand the size of the color pool
    EXTENDED_COLOR_POOL_SIZE = 200
    
    # Default image extension
    DEFAULT_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # The golden ratio (for color generation)
    GOLDEN_RATIO = 0.618033988749895
    
    # HSV color generation parameters
    MIN_SATURATION = 0.7
    MAX_SATURATION = 1.0
    MIN_VALUE = 0.7
    MAX_VALUE = 1.0
    
    def __init__(self, config: Optional[VisualizationConfig] = None):
        """
        Initialize utility class
        
        Args:
            config: Visualization configuration; if None, use the default configuration
        """
        self.config = config or VisualizationConfig()
        self._color_cache = {}
        self._used_colors = set()
        self._extended_pool = None  # Lazy initialization for extended colors
        
    def _get_extended_color_pool(self) -> List[Tuple[int, int, int]]:
        """
        Generate extended color pool using HSV color space.
        This ensures all colors are distinct and vibrant.
        
        Returns:
            List of RGB color tuples
        """
        if self._extended_pool is not None:
            return self._extended_pool
        
        colors = []
        # Use golden ratio for even distribution
        golden_ratio = self.GOLDEN_RATIO
        
        # Generate 200 colors to handle large number of objects
        for i in range(self.EXTENDED_COLOR_POOL_SIZE):
            hue = (i * golden_ratio) % 1.0
            # Vary saturation and value for diversity
            saturation = self.MIN_SATURATION + (self.MAX_SATURATION - self.MIN_SATURATION) * ((i * 7) % 10) / 10.0
            value = self.MIN_VALUE + (self.MAX_VALUE - self.MIN_VALUE) * ((i * 13) % 10) / 10.0
            
            # Convert HSV to RGB
            rgb = self._hsv_to_rgb(hue, saturation, value)
            colors.append(rgb)
        
        self._extended_pool = colors
        return colors
    
    @staticmethod
    def _hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
        """
        Convert HSV to RGB.
        
        Args:
            h: Hue (0-1)
            s: Saturation (0-1)
            v: Value (0-1)
            
        Returns:
            RGB tuple (0-255)
        """
        if s == 0:
            return (int(v * 255), int(v * 255), int(v * 255))
        
        h = h * 6
        i = int(h)
        f = h - i
        p = v * (1 - s)
        q = v * (1 - s * f)
        t = v * (1 - s * (1 - f))
        
        if i == 0:
            r, g, b = v, t, p
        elif i == 1:
            r, g, b = q, v, p
        elif i == 2:
            r, g, b = p, v, t
        elif i == 3:
            r, g, b = p, q, v
        elif i == 4:
            r, g, b = t, p, v
        else:
            r, g, b = v, p, q
        
        return (int(r * 255), int(g * 255), int(b * 255))
    
    def get_color_for_id(self, instance_id: int) -> Tuple[int, int, int]:
        """
        Get a consistent color for instance_id.
        Uses predefined base colors first, then generates extended colors if needed.
        
        Args:
            instance_id: instance ID
            
        Returns:
            RGB color tuple
        """
        # Return cached color if exists
        if instance_id in self._color_cache:
            return self._color_cache[instance_id]
        
        # Try base colors first (for IDs that fit)
        if instance_id < len(self.BASE_COLORS):
            color = self.BASE_COLORS[instance_id]
        else:
            # Use extended color pool for larger IDs
            extended_pool = self._get_extended_color_pool()
            color_idx = instance_id % len(extended_pool)
            color = extended_pool[color_idx]
            
            # Ensure color is unique
            if color in self._used_colors:
                # Find next unused color
                for i in range(1, len(extended_pool)):
                    new_idx = (color_idx + i) % len(extended_pool)
                    candidate = extended_pool[new_idx]
                    if candidate not in self._used_colors:
                        color = candidate
                        break
        
        # Cache the color
        self._color_cache[instance_id] = color
        self._used_colors.add(color)
        
        return color
    
    @staticmethod
    def create_dirs(path: Union[str, Path], force: bool = False) -> bool:
        """
        Create a directory, and if it already exists, prompt whether to delete it
        
        Args:
            path: Directory path
            force: Force delete (without prompting)
            
        Returns:
            bool: Whether the directory was successfully created
        """
        path = Path(path)
        try:
            if path.exists():
                if force:
                    logger.info(f"Force removing existing directory: {path}")
                    shutil.rmtree(path, ignore_errors=True)
                    path.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Recreated directory: {path}")
                    return True
                else:
                    if not os.access(path, os.W_OK):
                        logger.warning(f"Directory {path} exists but is not writable")
                    # logger.info(f"Using existing directory: {path}")
                    return True
            else:
                path.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created directory: {path}")
                return True
        except Exception as e:
            logger.error(f"Failed to create directory {path}: {e}")
            return False

    @staticmethod
    def validate_image(image: np.ndarray, image_path: Union[str, Path]) -> Optional[np.ndarray]:
        """
        Verify and read the image
        
        Args:
            image: Image array
            image_path: Image path
            
        Returns:
            Verified image, returns None if invalid
        """
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return None

        if not isinstance(image, np.ndarray):
            logger.error(f"Invalid image type: {type(image)} for {image_path}")
            return None
        
        if len(image.shape) not in [2, 3]:
            logger.error(f"Invalid image shape: {image.shape} for {image_path}")
            return None
            
        # Ensure the image is 3-channel BGR
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            
        return image

    @staticmethod
    def validate_mask(mask: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Verify and adjust the mask size
        
        Args:
            mask: Mask array
            image_shape: Target image shape (height, width)
            
        Returns:
            Adjusted mask
        """
        if mask is None:
            raise ValueError("Mask is None")

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"Mask must be numpy array, got {type(mask)}")
        
        if len(mask.shape) != 2:
            raise ValueError(f"Invalid mask shape: {mask.shape}, expected 2D array")
        
        img_h, img_w = image_shape[:2]
        mask_h, mask_w = mask.shape
        
        # Check if the mask needs to be resized
        if mask_h != img_h or mask_w != img_w:
            logger.debug(f"Resizing mask from ({mask_h}, {mask_w}) to ({img_h}, {img_w})")
            mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            
        return mask

    @staticmethod
    def load_json_file(json_path: Union[str, Path]) -> Optional[Dict]:
        """
        Load JSON files safely
        
        Args:
            json_path: JSON file path
            
        Returns:
            Parsed JSON data, returns None if parsing fails
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"JSON file not found: {json_path}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {json_path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to load JSON from {json_path}: {e}")
            return None

    @staticmethod
    def get_image_files(directory: Union[str, Path], extensions: List[str] = None) -> List[str]:
        """
        Get all image files in the directory
        
        Args:
            directory: directory path
            extensions: List of allowed image extensions
            
        Returns:
            A list of sorted image file names
        """
        if extensions is None:
            extensions = CommonUtils.DEFAULT_IMAGE_EXTENSIONS
        
        directory = Path(directory)
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return []
            
        image_files = []
        for ext in extensions:
            image_files.extend(directory.glob(f'*{ext}'))
            image_files.extend(directory.glob(f'*{ext.upper()}'))
        
        # Remove duplicates and sort
        image_files = sorted(set(image_files))
        return [f.name for f in image_files]

    def draw_masks_and_box_with_supervision(
        self, 
        raw_image_path: Union[str, Path],
        mask_path: Union[str, Path],
        json_path: Union[str, Path],
        output_path: Union[str, Path],
        skip_existing: bool = False
    ) -> None:
        """
        Draw masks and bounding boxes using the Supervision library.
        Each object gets a unique color for its mask and bounding box,
        while labels are displayed in white for better readability.
        
        Args:
            raw_image_path: Original Image Directory
            mask_path: mask file directory
            json_path: JSON label file directory
            output_path: output directory
            skip_existing: Whether to skip the existing output file
        """
        if not self.create_dirs(output_path):
            logger.error("Failed to create output directory")
            return
            
        image_files = self.get_image_files(raw_image_path)
        if not image_files:
            logger.error(f"No image files found in {raw_image_path}")
            return
            
        logger.info(f"Found {len(image_files)} images to process")
        
        for raw_image_name in tqdm(image_files, desc="Processing images"):
            try:
                # Check if the output already exists
                output_image_path = Path(output_path) / raw_image_name
                if skip_existing and output_image_path.exists():
                    logger.debug(f"Skipping existing file: {output_image_path}")
                    continue
                
                # Load image
                image_path = Path(raw_image_path) / raw_image_name
                image = cv2.imread(str(image_path))
                image = self.validate_image(image, image_path)
                if image is None:
                    continue
                    
                img_h, img_w = image.shape[:2]
                
                # Load mask
                mask_name = f"mask_{Path(raw_image_name).stem}.npy"
                mask_npy_path = Path(mask_path) / mask_name
                
                if not mask_npy_path.exists():
                    logger.warning(f"Mask file not found: {mask_npy_path}")
                    continue
                    
                mask = np.load(mask_npy_path)
                mask = self.validate_mask(mask, (img_h, img_w))
                
                # Get the unique object IDs
                unique_ids = np.unique(mask)
                if len(unique_ids) <= 1:  # Only the background
                    logger.debug(f"No objects found in {raw_image_name}")
                    cv2.imwrite(str(output_image_path), image)
                    continue
                
                # Extract the mask for each object
                all_object_masks = []
                for uid in unique_ids:
                    if uid != 0:  # Skip background
                        object_mask = (mask == uid)
                        all_object_masks.append(object_mask[None])
                
                if not all_object_masks:
                    cv2.imwrite(str(output_image_path), image)
                    continue
                    
                all_object_masks = np.concatenate(all_object_masks, axis=0)
                
                # Load JSON data
                json_file_path = Path(json_path) / mask_name.replace('.npy', '.json')
                json_data = self.load_json_file(json_file_path)
                if json_data is None:
                    continue
                
                # Extract annotation information
                all_object_boxes = []
                all_object_ids = []
                all_class_names = []
                
                for obj_id, obj_item in json_data.get("labels", {}).items():
                    instance_id = obj_item.get("instance_id")
                    if instance_id not in unique_ids:
                        continue
                        
                    x1, y1, x2, y2 = (
                        obj_item.get("x1", 0), 
                        obj_item.get("y1", 0),
                        obj_item.get("x2", 0), 
                        obj_item.get("y2", 0)
                    )
                    
                    # Validate bounding box
                    if x1 >= x2 or y1 >= y2:
                        logger.warning(f"Invalid box for object {instance_id}: ({x1}, {y1}, {x2}, {y2})")
                        continue
                        
                    all_object_boxes.append([x1, y1, x2, y2])
                    all_object_ids.append(instance_id)
                    class_name = obj_item.get("class_name", f"obj_{instance_id}")
                    all_class_names.append(class_name)
                
                if not all_object_ids:
                    logger.warning(f"No valid objects found in {raw_image_name}")
                    continue
                
                # Sort by ID
                paired_data = sorted(
                    zip(all_object_ids, all_object_boxes, all_class_names),
                    key=lambda x: x[0]
                )
                all_object_ids = [p[0] for p in paired_data]
                all_object_boxes = [p[1] for p in paired_data]
                all_class_names = [p[2] for p in paired_data]
                
                # Adjust the mask order to match the ID order
                mask_order = [list(unique_ids).index(uid) - 1 for uid in all_object_ids]
                ordered_masks = all_object_masks[mask_order]
                
                # Generate labels
                labels = [
                    f"{instance_id}: {class_name}" 
                    for instance_id, class_name in zip(all_object_ids, all_class_names)
                ]
                
                # Start with a copy of the original image
                annotated_frame = image.copy()
                
                # Process each object individually with its own color
                for idx, (instance_id, box, mask_data, label) in enumerate(
                    zip(all_object_ids, all_object_boxes, ordered_masks, labels)
                ):
                    # Get a unique color for this object
                    rgb_color = self.get_color_for_id(instance_id)
                    color = sv.Color(r=rgb_color[0], g=rgb_color[1], b=rgb_color[2])
                    
                    # Create a single detection for this object
                    single_detection = sv.Detections(
                        xyxy=np.array([box], dtype=np.float32),
                        mask=np.array([mask_data]) if mask_data is not None else None,
                        class_id=np.array([instance_id], dtype=np.int32),
                    )
                    
                    # Draw mask with the object's color
                    if mask_data is not None:
                        mask_annotator = sv.MaskAnnotator(
                            color=color,
                            opacity=self.config.alpha
                        )
                        annotated_frame = mask_annotator.annotate(
                            scene=annotated_frame,
                            detections=single_detection
                        )
                    
                    # Draw bounding box with the object's color
                    box_annotator = sv.BoxAnnotator(
                        color=color,
                        thickness=self.config.box_thickness
                    )
                    annotated_frame = box_annotator.annotate(
                        scene=annotated_frame,
                        detections=single_detection
                    )
                    
                    white_color = sv.Color(r=255, g=255, b=255)
                    # Draw label with white color (for better readability)
                    label_annotator = sv.LabelAnnotator(
                        color=color,
                        text_color=white_color,
                        text_scale=self.config.text_scale,
                        text_thickness=self.config.text_thickness
                    )
                    annotated_frame = label_annotator.annotate(
                        annotated_frame,
                        detections=single_detection,
                        labels=[label]
                    )
                
                # Save results
                cv2.imwrite(str(output_image_path), annotated_frame)
                
            except Exception as e:
                logger.error(f"Failed to process {raw_image_name}: {e}")
                continue
        
        logger.info(f"Annotation completed. Results saved to {output_path}")

    def draw_masks_and_box(
        self,
        raw_image_path: Union[str, Path],
        mask_path: Union[str, Path],
        json_path: Union[str, Path],
        output_path: Union[str, Path],
        skip_existing: bool = False
    ) -> None:
        """
        Draw masks and bounding boxes using OpenCV (without relying on the supervision library).
        Each object gets a unique color for its mask and bounding box,
        while labels are displayed in white for better readability.
        
        Args:
            raw_image_path: Original Image Directory
            mask_path: mask file directory
            json_path: JSON annotation file directory
            output_path: output directory
            skip_existing: Whether to skip the existing output file
        """
        if not self.create_dirs(output_path):
            logger.error("Failed to create output directory")
            return
            
        image_files = self.get_image_files(raw_image_path)
        if not image_files:
            logger.error(f"No image files found in {raw_image_path}")
            return
            
        logger.info(f"Found {len(image_files)} images to process")
        
        for raw_image_name in tqdm(image_files, desc="Processing images"):
            try:
                # Check if the output already exists
                output_image_path = Path(output_path) / raw_image_name
                if skip_existing and output_image_path.exists():
                    continue
                
                # Load image
                image_path = Path(raw_image_path) / raw_image_name
                image = cv2.imread(str(image_path))
                image = self.validate_image(image, image_path)
                if image is None:
                    continue
                
                # Load mask
                mask_name = f"mask_{Path(raw_image_name).stem}.npy"
                mask_npy_path = Path(mask_path) / mask_name
                
                if not mask_npy_path.exists():
                    logger.warning(f"Mask file not found: {mask_npy_path}")
                    continue
                    
                mask = np.load(mask_npy_path)
                mask = self.validate_mask(mask, image.shape)
                
                # Get unique object IDs
                unique_ids = np.unique(mask)
                if len(unique_ids) <= 1:
                    cv2.imwrite(str(output_image_path), image)
                    continue
                
                # Generate color mapping for each object
                colors = {}
                for uid in unique_ids:
                    if uid == 0:
                        colors[uid] = (0, 0, 0)  # Background is black
                    else:
                        colors[uid] = self.get_color_for_id(uid)
                
                # Apply mask overlay to image (colored masks)
                colored_mask = np.zeros_like(image)
                for uid in unique_ids:
                    if uid != 0:
                        colored_mask[mask == uid] = colors[uid]
                
                # Blend mask with original image
                output_image = cv2.addWeighted(
                    image, 
                    1 - self.config.alpha, 
                    colored_mask, 
                    self.config.alpha, 
                    0
                )
                
                # Load JSON data
                json_file_path = Path(json_path) / mask_name.replace('.npy', '.json')
                json_data = self.load_json_file(json_file_path)
                if json_data is None:
                    cv2.imwrite(str(output_image_path), output_image)
                    continue
                
                # Draw bounding boxes and labels
                for obj_id, obj_item in json_data.get("labels", {}).items():
                    instance_id = obj_item.get("instance_id")
                    if instance_id not in unique_ids:
                        continue

                    x1 = int(obj_item.get("x1", 0))
                    y1 = int(obj_item.get("y1", 0))
                    x2 = int(obj_item.get("x2", 0))
                    y2 = int(obj_item.get("y2", 0))
                    
                    # Validate bounding box
                    if x1 >= x2 or y1 >= y2:
                        continue
                    
                    class_name = obj_item.get("class_name", f"obj_{instance_id}")
                    
                    # Get the color for this object
                    color = colors.get(instance_id, (0, 255, 0))
                    
                    # Draw bounding box with the object's color
                    cv2.rectangle(
                        output_image, 
                        (x1, y1), 
                        (x2, y2), 
                        color, 
                        self.config.box_thickness
                    )
                    
                    # Draw label with white color (for better readability)
                    label = f"{instance_id}: {class_name}"
                    cv2.putText(
                        output_image, 
                        label, 
                        (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX,
                        self.config.text_scale,
                        (255, 255, 255),  # White text
                        self.config.text_thickness
                    )
                
                # Save results
                cv2.imwrite(str(output_image_path), output_image)
                
            except Exception as e:
                logger.error(f"Failed to process {raw_image_name}: {e}")
                continue
        
        logger.info(f"Annotation completed. Results saved to {output_path}")

    def draw_masks_and_box(
        self,
        raw_image_path: Union[str, Path],
        mask_path: Union[str, Path],
        json_path: Union[str, Path],
        output_path: Union[str, Path],
        skip_existing: bool = False
    ) -> None:
        """
        Draw masks and bounding boxes using OpenCV (without relying on the supervision library).
        Each object gets a unique color for its mask and bounding box,
        while labels are displayed in white for better readability.
        
        Args:
            raw_image_path: Original Image Directory
            mask_path: mask file directory
            json_path: JSON annotation file directory
            output_path: output directory
            skip_existing: Whether to skip the existing output file
        """
        raw_image_path = Path(raw_image_path)
        mask_path = Path(mask_path)
        json_path = Path(json_path)
        output_path = Path(output_path)

        if not self.create_dirs(output_path, force=False):
            logger.error("Failed to create output directory")
            return
            
        image_files = self.get_image_files(raw_image_path)
        if not image_files:
            logger.error(f"No image files found in {raw_image_path}")
            return
            
        logger.info(f"Found {len(image_files)} images to process")
        
        for raw_image_name in tqdm(image_files, desc="Processing images"):
            try:
                # Check if the output already exists
                output_image_path = output_path / raw_image_name
                if skip_existing and output_image_path.exists():
                    continue
                
                # Load image
                image_path = raw_image_path / raw_image_name
                image = cv2.imread(str(image_path))
                image = self.validate_image(image, image_path)
                if image is None:
                    continue
                
                # Load mask
                mask_name = f"mask_{Path(raw_image_name).stem}.npy"
                mask_npy_path = mask_path / mask_name
                
                if not mask_npy_path.exists():
                    logger.warning(f"Mask file not found: {mask_npy_path}")
                    continue
                    
                mask = np.load(mask_npy_path)
                mask = self.validate_mask(mask, image.shape)
                
                # Get unique object IDs
                unique_ids = np.unique(mask)
                if len(unique_ids) <= 1:
                    cv2.imwrite(str(output_image_path), image)
                    continue
                
                # Generate color mapping for each object
                colors = {}
                for uid in unique_ids:
                    if uid == 0:
                        colors[uid] = (0, 0, 0)  # Background is black
                    else:
                        colors[uid] = self.get_color_for_id(uid)
                
                # Apply mask overlay to image (colored masks)
                colored_mask = np.zeros_like(image)
                for uid in unique_ids:
                    if uid != 0:
                        colored_mask[mask == uid] = colors[uid]
                
                # Blend mask with original image
                output_image = cv2.addWeighted(
                    image, 
                    1 - self.config.alpha, 
                    colored_mask, 
                    self.config.alpha, 
                    0
                )
                
                # Load JSON data
                json_file_path = json_path / mask_name.replace('.npy', '.json')
                json_data = self.load_json_file(json_file_path)
                if json_data is None:
                    cv2.imwrite(str(output_image_path), output_image)
                    continue
                
                # Draw bounding boxes and labels
                for obj_id, obj_item in json_data.get("labels", {}).items():
                    instance_id = obj_item.get("instance_id")
                    if instance_id not in unique_ids:
                        continue

                    x1 = int(obj_item.get("x1", 0))
                    y1 = int(obj_item.get("y1", 0))
                    x2 = int(obj_item.get("x2", 0))
                    y2 = int(obj_item.get("y2", 0))
                    
                    # Validate bounding box
                    if x1 >= x2 or y1 >= y2:
                        continue
                    
                    class_name = obj_item.get("class_name", f"obj_{instance_id}")
                    
                    # Get the color for this object
                    color = colors.get(instance_id, (0, 255, 0))
                    
                    # Draw bounding box with the object's color
                    cv2.rectangle(
                        output_image, 
                        (x1, y1), 
                        (x2, y2), 
                        color, 
                        self.config.box_thickness
                    )
                    
                    # Draw label with white color (for better readability)
                    label = f"{instance_id}: {class_name}"
                    cv2.putText(
                        output_image, 
                        label, 
                        (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX,
                        self.config.text_scale,
                        (255, 255, 255),  # White text
                        self.config.text_thickness
                    )
                
                # Save results
                cv2.imwrite(str(output_image_path), output_image)
                
            except Exception as e:
                logger.error(f"Failed to process {raw_image_name}: {e}")
                continue
        
        logger.info(f"Annotation completed. Results saved to {output_path}")

    @staticmethod
    def random_color(seed: Optional[int] = None) -> Tuple[int, int, int]:
        """
        Generate random color
        
        Args:
            seed: Random seed for reproducibility
            
        Returns:
            RGB color tuple
        """
        if seed is not None:
            random.seed(seed)
        return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))