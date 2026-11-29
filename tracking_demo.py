"""Text-prompted object tracking with Grounding DINO and SAM 2.

Examples:
    python tracking_demo.py --input_video_path video.mp4 --text person
    python tracking_demo.py --input_frames_path frames/ --text person
    python tracking_demo.py --input_video_path video.mp4 --text person,dog
"""

import argparse
import copy
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoImageProcessor, AutoModel
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from utils import CommonUtils, DictionaryModel, ObjectInfo, extract_frames_from_video


# ===================================================================
# Demo configuration. Adjust these values directly in this file.
# ===================================================================
SAM2_CHECKPOINT = "./checkpoints/sam2.1_hiera_large.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
GD_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DINOV2_MODEL_ID = "facebook/dinov2-small"

# Frame extraction settings for --input_video_path.
SAMPLE_FPS = 3
IMAGE_FORMAT = "jpg"
IMAGE_QUALITY = 95
CONVERT_VIDEO_TO_FRAMES = True
VIDEO_FRAME_DIR = "./outputs/frames"

# Output directory for masks, JSON metadata, and visualizations.
OUTPUT_DIR = "./outputs/tracks"

# Number of frames processed between Grounding DINO detections.
DETECTION_STEP = 6

# NMS parameters (for filtering duplicate detection boxes).
# Higher values retain more boxes; lower values suit sparse scenes.
NMS_IOU_THRESHOLD = 0.4

# Grounding DINO detection parameters.
GD_DETECTION_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.25

# Detection/track fusion parameters.
BBOX_IOU_THRESHOLD = 0.7
W_BBOX_IOU = 0.4
W_FEATURE = 0.6
MATCH_SCORE_THRESHOLD = 0.5
FEATURE_EMA_ALPHA = 0.8

# Mask and ID filtering parameters.
MIN_MASK_AREA_RATIO = 0.0005
MIN_BBOX_IOU_FOR_MATCH = 0.1
DUPLICATE_BBOX_IOU_THRESHOLD = 0.5
MAX_JUMP_RATIO = 2.0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track text-prompted objects with Grounding DINO and SAM 2."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_video_path",
        type=str,
        help="Path to an input video. Frames are extracted before tracking.",
    )
    input_group.add_argument(
        "--input_frames_path",
        type=str,
        help="Path to a directory containing extracted frames.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="person",
        help=(
            "Text prompt used by Grounding DINO. Separate multiple categories "
            "with commas, for example person,dog (default: person)."
        ),
    )
    return parser.parse_args()


def normalize_text_prompt(text: str) -> str:
    """Normalize comma-separated categories into period-terminated phrases."""
    phrases = []
    for category in text.replace("，", ",").split(","):
        category = category.strip().rstrip(".").strip().lower()
        if category:
            phrases.append(f"{category}.")

    if not phrases:
        raise ValueError("--text cannot be empty.")
    return " ".join(phrases)


def list_frame_names(frame_dir: str) -> list[str]:
    """Return numeric frame filenames sorted by frame index."""
    if not os.path.isdir(frame_dir):
        raise FileNotFoundError(f"Frame directory not found: {frame_dir}")

    frame_names = [
        name
        for name in os.listdir(frame_dir)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]
    if not frame_names:
        raise RuntimeError(f"No frame files found in directory: {frame_dir}")

    try:
        frame_names.sort(key=lambda name: int(os.path.splitext(name)[0]))
    except ValueError as exc:
        raise ValueError(
            f"Frame filenames in {frame_dir} must use numeric stems, "
            "for example 00001.jpg."
        ) from exc
    return frame_names


def prepare_frame_directory(
    input_video_path: str | None,
    input_frames_path: str | None,
) -> tuple[str, list[str]]:
    """Validate the selected input and return its frame directory and files."""
    if input_frames_path is not None:
        frame_dir = input_frames_path
        frame_names = list_frame_names(frame_dir)
        print(f"[Input] Using {len(frame_names)} frames from {frame_dir}")
        return frame_dir, frame_names

    if not os.path.isfile(input_video_path):
        raise FileNotFoundError(f"Video file not found: {input_video_path}")
    if not CONVERT_VIDEO_TO_FRAMES:
        raise ValueError(
            "CONVERT_VIDEO_TO_FRAMES must be True when using "
            "--input_video_path. Use --input_frames_path for pre-extracted frames."
        )

    print(f"[Input] Extracting frames from {input_video_path}")
    extracted_frames, _ = extract_frames_from_video(
        video_path=input_video_path,
        output_folder=VIDEO_FRAME_DIR,
        sample_fps=SAMPLE_FPS,
        start_frame=0,
        end_frame=None,
        image_format=IMAGE_FORMAT,
        quality=IMAGE_QUALITY,
        start_number=1,
    )
    if extracted_frames == 0:
        raise RuntimeError(
            f"Failed to extract any frames from video: {input_video_path}"
        )

    frame_names = list_frame_names(VIDEO_FRAME_DIR)
    print(f"[Input] Extracted {len(frame_names)} frames to {VIDEO_FRAME_DIR}")
    return VIDEO_FRAME_DIR, frame_names


def main(args: argparse.Namespace) -> None:
    """Run tracking with the selected video or frame directory."""
    text = normalize_text_prompt(args.text)
    frame_dir, frame_names = prepare_frame_directory(
        args.input_video_path,
        args.input_frames_path,
    )

    # Select the compute device before configuring CUDA-specific options.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")

    if device == "cuda":
        # Use bfloat16 autocast for inference on the GPU.
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

        if torch.cuda.get_device_properties(0).major >= 8:
            # Enable TF32 on Ampere and newer GPUs.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # Initialize SAM 2 image and video predictors.
    video_predictor = build_sam2_video_predictor(
        MODEL_CONFIG,
        SAM2_CHECKPOINT,
        device=device,
    )
    sam2_image_model = build_sam2(
        MODEL_CONFIG,
        SAM2_CHECKPOINT,
        device=device,
    )
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    # Initialize Grounding DINO and DINOv2.
    gd_processor = AutoProcessor.from_pretrained(GD_MODEL_ID)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GD_MODEL_ID).to(
        device
    )

    dinov2_processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
    dinov2_model = AutoModel.from_pretrained(DINOV2_MODEL_ID).to(device)
    dinov2_model.eval()

    output_dir = OUTPUT_DIR
    step = DETECTION_STEP
    utils = CommonUtils()

    def extract_dinov2_features(
        image_pil, boxes, processor, model, device, mask_list=None
    ):
        """
        For each bbox, crop the image area and extract features using DINOv2.
        If mask_list is provided, use mask for weighted pooling.

        Args:
            image_pil: PIL Image
            boxes: list of [x1, y1, x2, y2] (tensor or list)
            processor, model, device
            mask_list: The mask (numpy or tensor, HxW) corresponding one-to-one with boxes

        Returns:
            features: list of np.ndarray. Each L2 is normalized
        """
        features = []
        img_w, img_h = image_pil.size

        for idx, box in enumerate(boxes):
            if torch.is_tensor(box):
                x1, y1, x2, y2 = box.int().tolist()
            else:
                x1, y1, x2, y2 = [int(v) for v in box]

            # Crop the bbox region and clamp it to the image bounds.
            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(x1 + 1, min(x2, img_w))
            y2 = max(y1 + 1, min(y2, img_h))

            crop = image_pil.crop((x1, y1, x2, y2))

            # If a mask is available, perform mask-weighted pooling.
            if mask_list is not None and idx < len(mask_list):
                m = mask_list[idx]
                if torch.is_tensor(m):
                    m = m.cpu().numpy()
                m = (m > 0).astype(np.uint8)
                # Resize the mask to match the crop.
                crop_h, crop_w = y2 - y1, x2 - x1
                if m.shape != (crop_h, crop_w):
                    m = cv2.resize(m, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)

                # Replace the background with the mean crop color.
                crop_np = np.array(crop.convert("RGB"))
                mean_color = crop_np.reshape(-1, 3).mean(axis=0).astype(np.uint8)
                crop_np[m == 0] = mean_color
                crop = Image.fromarray(crop_np)

            # Run the DINOv2 forward pass.
            inputs = processor(images=crop, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            # Use the CLS token as the feature.
            feat = outputs.pooler_output  # (1, D)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            features.append(feat.squeeze(0).cpu().numpy())

        return features

    def _deduplicate_labels(labels_dict, iou_threshold=0.5):
        """
        Perform ID deduplication on the "labels" dictionary:
        If the bbox IoU of two ids exceeds the threshold, only the one with a higher logit will be retained.

        Args:
            labels_dict: dict of {obj_id: ObjectInfo}
            iou_threshold: bbox IoU threshold

        Returns:
            A de-duplicated dict
        """
        if len(labels_dict) <= 1:
            return labels_dict

        # Sort by logit in descending order, treating missing logits as 0.
        sorted_items = sorted(
            labels_dict.items(),
            key=lambda x: (x[1].logit if x[1].logit is not None else 0.0),
            reverse=True,
        )

        final_labels = {}
        for obj_id, obj_info in sorted_items:
            box = [obj_info.x1, obj_info.y1, obj_info.x2, obj_info.y2]
            is_duplicate = False
            for kept_id, kept_info in final_labels.items():
                kept_box = [kept_info.x1, kept_info.y1, kept_info.x2, kept_info.y2]
                iou = DictionaryModel.calculate_iou_between_boxes(box, kept_box)
                if iou > iou_threshold:
                    print(
                        f"  [Dedup] ID {obj_id} overlaps with ID {kept_id} "
                        f"(IoU={iou:.3f}), dropped"
                    )
                    is_duplicate = True
                    break
            if not is_duplicate:
                final_labels[obj_id] = obj_info

        return final_labels

    utils.create_dirs(output_dir, force=True)

    # create the output directory
    root_dir = os.path.join(output_dir, "collective")
    mask_data_dir = os.path.join(root_dir, "mask_data")
    json_data_dir = os.path.join(root_dir, "json_data")
    visual_dir = os.path.join(root_dir, "visual")

    utils.create_dirs(mask_data_dir)
    utils.create_dirs(json_data_dir)

    # init video predictor state
    inference_state = video_predictor.init_state(
        video_path=frame_dir, offload_video_to_cpu=True, async_loading_frames=True
    )

    sam2_masks = DictionaryModel()
    PROMPT_TYPE_FOR_VIDEO = "mask"  # box, mask or point
    objects_count = 0

    # ===========================================
    # Save the complete tracking status of the previous frame
    global_tracking_state = DictionaryModel()

    global_feature_registry = {}
    # ===========================================

    """
    Step 2: Prompt Grounding DINO and SAM image predictor to get the box and mask for all frames
    """
    print("Total frames:", len(frame_names))
    for start_frame_idx in range(0, len(frame_names), step):
        # prompt grounding dino to get the box coordinates on specific frame
        print("start_frame_idx", start_frame_idx)
        # continue
        img_path = os.path.join(frame_dir, frame_names[start_frame_idx])
        image = Image.open(img_path)
        image_base_name = frame_names[start_frame_idx].split(".")[0]
        mask_dict = DictionaryModel(
            promote_type=PROMPT_TYPE_FOR_VIDEO, mask_name=f"mask_{image_base_name}.npy"
        )

        # ============================================================
        image_height, image_width = image.size[1], image.size[0]

        # ==========================================
        # Step A: First, perform SAM2 tracking to obtain the tracking result of the current frame
        # ==========================================
        print("  [SAM2] Running tracking from previous state...")

        # Save the SAM2 tracking result of the current frame
        current_sam2_tracks = {}

        if len(global_tracking_state.labels) > 0:
            # There is a global state, and tracking is done from the global state
            video_predictor.reset_state(inference_state)

            # Add all existing objects
            for object_id, object_info in global_tracking_state.labels.items():
                video_predictor.add_new_mask(
                    inference_state,
                    start_frame_idx,
                    object_id,
                    object_info.mask,
                )

            # Track to the current frame
            for (
                out_frame_idx,
                out_obj_ids,
                out_mask_logits,
            ) in video_predictor.propagate_in_video(
                inference_state,
                max_frame_num_to_track=1,
                start_frame_idx=start_frame_idx,
            ):
                if out_frame_idx == start_frame_idx:
                    for i, out_obj_id in enumerate(out_obj_ids):
                        out_mask = out_mask_logits[i] > 0.0

                        if out_mask.sum() > 0:
                            object_info = ObjectInfo(
                                instance_id=out_obj_id,
                                mask=out_mask[0],
                                class_name=global_tracking_state.get_target_class_name(
                                    out_obj_id
                                ),
                                logit=global_tracking_state.get_target_logit(
                                    out_obj_id
                                ),
                                feature=(
                                    global_tracking_state.labels[out_obj_id].feature
                                    if out_obj_id in global_tracking_state.labels
                                    else None
                                ),
                            )
                            object_info.update_box()
                            current_sam2_tracks[out_obj_id] = object_info

            print(f"  [SAM2] Found {len(current_sam2_tracks)} objects")
        else:
            print("  [SAM2] No global state, skipping SAM2 tracking")
        # ============================================================

        # ==========================================
        # Step B: Perform the Grounding DINO detection
        # ==========================================
        # run Grounding DINO on the image
        inputs = gd_processor(images=image, text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = gd_model(**inputs)

        results = gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=GD_DETECTION_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[image.size[::-1]],
        )

        # prompt SAM image predictor to get the mask for the object
        image_predictor.set_image(np.array(image.convert("RGB")))

        # process the detection results
        input_boxes = results[0]["boxes"]  # .cpu().numpy()
        # print("results[0]",results[0])
        OBJECTS = results[0].get("text_labels") or results[0]["labels"]
        if input_boxes.shape[0] != 0:

            # ============ Add NMS processing ============
            # Convert the boxes to the xyxy format
            if torch.is_tensor(input_boxes):
                boxes_tensor = input_boxes.clone().detach()
            else:
                boxes_tensor = torch.tensor(input_boxes)

            if "scores" in results[0]:
                scores_tensor = results[0]["scores"]
                if torch.is_tensor(scores_tensor):
                    scores_tensor = scores_tensor.clone().detach()
                else:
                    scores_tensor = torch.tensor(scores_tensor)
            else:
                # Use the area of the box as the confidence level (the larger the area, the higher the probability of retention).
                areas = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
                    boxes_tensor[:, 3] - boxes_tensor[:, 1]
                )
                scores_tensor = areas

            # apply NMS
            keep_indices = nms(boxes_tensor, scores_tensor, NMS_IOU_THRESHOLD)

            # Filtering boxes and labels
            input_boxes = boxes_tensor[keep_indices]
            OBJECTS = [OBJECTS[i] for i in keep_indices.tolist()]

            print(
                f"Before NMS: {len(boxes_tensor)} boxes, After NMS: {len(input_boxes)} boxes"
            )
            # ============ NMS processing is complete ============

            # prompt SAM 2 image predictor to get the mask for the object
            masks, scores, logits = image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False,
            )
            # convert the mask shape to (n, H, W)
            if masks.ndim == 2:
                masks = masks[None]
                scores = scores[None]
                logits = logits[None]
            elif masks.ndim == 4:
                masks = masks.squeeze(1)

            """
            Step 3: Register each object's positive points to video predictor
            """

            # If you are using point prompts, we uniformly sample positive points based on the mask
            if mask_dict.promote_type == "mask":
                if scores is not None:
                    # Make sure that logit is a one-dimensional list
                    if len(scores.shape) == 2 and scores.shape[1] == 1:
                        logit_list = scores.squeeze(1).tolist()
                    else:
                        logit_list = scores.flatten().tolist()
                else:
                    logit_list = None

                mask_dict.add_new_frame_annotation(
                    mask_list=torch.tensor(masks).to(device),
                    box_list=input_boxes,
                    label_list=OBJECTS,
                    logit_list=logit_list,
                )

                # ============ Extract DINOv2 features ============
                gd_features = extract_dinov2_features(
                    image_pil=image,
                    boxes=input_boxes,
                    processor=dinov2_processor,
                    model=dinov2_model,
                    device=device,
                    mask_list=masks,
                )

                for i, (obj_id, obj_info) in enumerate(mask_dict.labels.items()):
                    if i < len(gd_features):
                        obj_info.feature = gd_features[i]
                # ==========================================
            else:
                raise NotImplementedError(
                    "SAM 2 video predictor only support mask prompts"
                )

            """
            Step 4: Propagate the video predictor to get the segmentation results for each frame
            """
            # objects_count = mask_dict.update_masks(tracking_annotation_dict=sam2_masks, iou_threshold=0.8, objects_count=objects_count)
            # print("objects_count", objects_count)

            # ===========================================
            # Step C: fuse detections and tracks using bbox IoU and feature similarity.
            # ===========================================
            existing_tracks = current_sam2_tracks.copy()

            if len(existing_tracks) > 0:
                # ---------- 1. Compute all (GD, track) matching scores. ----------
                # candidates: list of (score, bbox_iou, feat_sim, gd_id, track_id)
                candidates = []
                for gd_id, gd_info in mask_dict.labels.items():
                    gd_box = [gd_info.x1, gd_info.y1, gd_info.x2, gd_info.y2]
                    gd_feat = gd_info.feature

                    for track_id, track_info in existing_tracks.items():
                        track_box = [
                            track_info.x1,
                            track_info.y1,
                            track_info.x2,
                            track_info.y2,
                        ]
                        bbox_iou = DictionaryModel.calculate_iou_between_boxes(
                            gd_box, track_box
                        )
                        feat_sim = DictionaryModel.calculate_cosine_similarity(
                            gd_feat, track_info.feature
                        )
                        score = W_BBOX_IOU * bbox_iou + W_FEATURE * feat_sim
                        candidates.append((score, bbox_iou, feat_sim, gd_id, track_id))

                # ---------- 2. Sort scores and use greedy assignment to resolve conflicts. ----------
                candidates.sort(key=lambda x: x[0], reverse=True)

                gd_to_track = {}  # gd_id -> track_id
                track_to_gd = (
                    {}
                )  # track_id -> gd_id (prevents multiple GD assets from claiming one track)
                matched_count = 0

                for score, bbox_iou, feat_sim, gd_id, track_id in candidates:
                    if bbox_iou < MIN_BBOX_IOU_FOR_MATCH:
                        continue
                    if score < MATCH_SCORE_THRESHOLD:
                        continue
                    if gd_id in gd_to_track:
                        continue
                    if track_id in track_to_gd:
                        continue
                    gd_to_track[gd_id] = track_id
                    track_to_gd[track_id] = gd_id
                    matched_count += 1

                # ---------- 3. Build new_labels. ----------
                new_labels = {}
                new_count = 0

                # 3.1 Matched detections inherit the track ID and update features with EMA.
                for gd_id, track_id in gd_to_track.items():
                    gd_info = mask_dict.labels[gd_id]
                    track_info = existing_tracks[track_id]

                    # Normalize, update the feature with EMA, and normalize again.
                    if gd_info.feature is not None and track_info.feature is not None:
                        new_feat = gd_info.feature / (
                            np.linalg.norm(gd_info.feature) + 1e-8
                        )
                        old_feat = track_info.feature
                        ema_feat = (
                            FEATURE_EMA_ALPHA * old_feat
                            + (1 - FEATURE_EMA_ALPHA) * new_feat
                        )
                        ema_feat = ema_feat / (np.linalg.norm(ema_feat) + 1e-8)
                    elif gd_info.feature is not None:
                        ema_feat = gd_info.feature
                    else:
                        ema_feat = track_info.feature

                    object_info = ObjectInfo(
                        instance_id=track_id,
                        mask=gd_info.mask,
                        class_name=gd_info.class_name,
                        logit=gd_info.logit,
                        feature=ema_feat,
                    )
                    object_info.update_box()
                    new_labels[track_id] = object_info

                # 3.2 Assign new IDs to unmatched detections.
                for gd_id, gd_info in mask_dict.labels.items():
                    if gd_id in gd_to_track:
                        continue
                    objects_count += 1
                    new_id = objects_count
                    new_count += 1

                    feat = gd_info.feature
                    if feat is not None:
                        feat = feat / (np.linalg.norm(feat) + 1e-8)

                    object_info = ObjectInfo(
                        instance_id=new_id,
                        mask=gd_info.mask,
                        class_name=gd_info.class_name,
                        logit=gd_info.logit,
                        feature=feat,
                    )
                    object_info.update_box()
                    new_labels[new_id] = object_info

                # 3.3 Keep SAM2-only tracks after area filtering and jump checks.
                image_area = image_height * image_width
                min_mask_area = image_area * MIN_MASK_AREA_RATIO
                kept_count = 0

                for track_id, track_info in existing_tracks.items():
                    if track_id in new_labels:
                        continue
                    mask_area = DictionaryModel.get_mask_area(track_info)
                    if mask_area < min_mask_area:
                        print(
                            f"  [SizeFilter] Track {track_id} area {mask_area} < {min_mask_area}, dropped"
                        )
                        continue

                    # =======================================
                    prev_info = global_tracking_state.labels.get(track_id)
                    if prev_info is not None:
                        prev_cx = (prev_info.x1 + prev_info.x2) / 2
                        prev_cy = (prev_info.y1 + prev_info.y2) / 2
                        cur_cx = (track_info.x1 + track_info.x2) / 2
                        cur_cy = (track_info.y1 + track_info.y2) / 2
                        jump = np.sqrt(
                            (cur_cx - prev_cx) ** 2 + (cur_cy - prev_cy) ** 2
                        )
                        avg_size = (
                            (track_info.x2 - track_info.x1)
                            + (track_info.y2 - track_info.y1)
                        ) / 2
                        if avg_size > 0 and jump > MAX_JUMP_RATIO * avg_size:
                            print(
                                f"  [Zombie] Track {track_id} jumped {jump:.1f}px (> {MAX_JUMP_RATIO}*{avg_size:.1f}), dropped"
                            )
                            continue
                    # =======================================

                    new_labels[track_id] = track_info
                    kept_count += 1

                new_labels = _deduplicate_labels(
                    new_labels, DUPLICATE_BBOX_IOU_THRESHOLD
                )

                mask_dict.labels = new_labels
                print(
                    f"  [Fusion] Summary: {matched_count} matched, {new_count} new, {kept_count} kept"
                )

            else:
                # Without existing SAM2 tracks, every detection is a new object.
                new_labels = {}
                for gd_id, gd_info in list(mask_dict.labels.items()):
                    objects_count += 1
                    new_id = objects_count
                    feat = gd_info.feature
                    if feat is not None:
                        feat = feat / (np.linalg.norm(feat) + 1e-8)
                    object_info = ObjectInfo(
                        instance_id=new_id,
                        mask=gd_info.mask,
                        class_name=gd_info.class_name,
                        logit=gd_info.logit,
                        feature=feat,
                    )
                    object_info.update_box()
                    new_labels[new_id] = object_info

                new_labels = _deduplicate_labels(
                    new_labels, DUPLICATE_BBOX_IOU_THRESHOLD
                )
                mask_dict.labels = new_labels

            print(
                f"Final objects in this frame: {len(mask_dict.labels)}, Total objects count: {objects_count}"
            )
            # ===========================================

        else:
            print(
                "No object detected in the frame, skip merge the frame merge {}".format(
                    frame_names[start_frame_idx]
                )
            )
            mask_dict = sam2_masks

        # ==========================================
        # Step D: Perform a complete tracking
        # ==========================================
        if len(mask_dict.labels) == 0:
            mask_dict.save_empty_mask_and_json(
                mask_data_dir,
                json_data_dir,
                image_name_list=frame_names[start_frame_idx : start_frame_idx + step],
            )
            print(
                "No object detected in the frame, skip the frame {}".format(
                    start_frame_idx
                )
            )

            # global_tracking_state = DictionaryModel()

            continue
        else:
            video_predictor.reset_state(inference_state)

            for object_id, object_info in mask_dict.labels.items():
                frame_idx, out_obj_ids, out_mask_logits = video_predictor.add_new_mask(
                    inference_state,
                    start_frame_idx,
                    object_id,
                    object_info.mask,
                )

            video_segments = {}  # output the following {step} frames tracking masks

            for (
                out_frame_idx,
                out_obj_ids,
                out_mask_logits,
            ) in video_predictor.propagate_in_video(
                inference_state,
                max_frame_num_to_track=step,
                start_frame_idx=start_frame_idx,
            ):
                frame_masks = DictionaryModel()

                for i, out_obj_id in enumerate(out_obj_ids):
                    out_mask = out_mask_logits[i] > 0.0  # .cpu().numpy()

                    if out_mask.sum() == 0:
                        print(
                            f"  [Warning] Track {out_obj_id} lost at frame {out_frame_idx}, skipping"
                        )
                        continue
                    object_info = ObjectInfo(
                        instance_id=out_obj_id,
                        mask=out_mask[0],
                        class_name=mask_dict.get_target_class_name(out_obj_id),
                        logit=mask_dict.get_target_logit(out_obj_id),
                        feature=(
                            mask_dict.labels[out_obj_id].feature
                            if out_obj_id in mask_dict.labels
                            else None
                        ),
                    )
                    object_info.update_box()

                    if (
                        object_info.x1 == 0
                        and object_info.x2 == 0
                        and object_info.y1 == 0
                        and object_info.y2 == 0
                    ):
                        print(
                            f"  [Warning] Track {out_obj_id} has invalid bbox at frame {out_frame_idx}, skipping"
                        )
                        continue

                    frame_masks.labels[out_obj_id] = object_info
                    image_base_name = frame_names[out_frame_idx].split(".")[0]
                    frame_masks.mask_name = f"mask_{image_base_name}.npy"
                    frame_masks.mask_height = image_height
                    frame_masks.mask_width = image_width

                video_segments[out_frame_idx] = frame_masks
                sam2_masks = copy.deepcopy(frame_masks)

                # ================================================
                global_tracking_state = copy.deepcopy(frame_masks)
                # ================================================

            print("video_segments:", len(video_segments))

        for obj_id, obj_info in global_tracking_state.labels.items():
            if obj_info.feature is not None:
                feat = np.asarray(obj_info.feature, dtype=np.float32).flatten()
                norm = np.linalg.norm(feat)
                if norm > 1e-8:
                    feat = feat / norm
                global_feature_registry[obj_id] = {
                    "class_name": obj_info.class_name,
                    "feature": feat,
                }

        """
        Step 5: save the tracking masks and json files
        """
        # ================================================
        # Create a directory for separately storing the color mask
        individual_masks_dir = os.path.join(output_dir, "individual")
        os.makedirs(mask_data_dir, exist_ok=True)
        # ================================================

        for frame_idx, frame_masks_info in video_segments.items():
            mask = frame_masks_info.labels
            mask_img = torch.zeros(
                frame_masks_info.mask_height, frame_masks_info.mask_width
            )

            # ================================================
            # Get the current frame number (for file naming)
            frame_number = int(frame_names[frame_idx].split(".")[0])

            # Read the original image (for color extraction)
            original_image_path = os.path.join(frame_dir, frame_names[frame_idx])
            original_image = cv2.imread(original_image_path)
            # ================================================

            for obj_id, obj_info in mask.items():
                if (
                    obj_info.x1 == 0
                    and obj_info.x2 == 0
                    and obj_info.y1 == 0
                    and obj_info.y2 == 0
                ):
                    print(
                        f"  [Warning] Skipping invalid ID {obj_id} at frame {frame_number}"
                    )
                    continue

                if torch.is_tensor(obj_info.mask):
                    mask_tensor = obj_info.mask
                else:
                    mask_tensor = torch.tensor(obj_info.mask)

                # Check if the dimensions match
                if (
                    mask_tensor.shape[0] != frame_masks_info.mask_height
                    or mask_tensor.shape[1] != frame_masks_info.mask_width
                ):
                    # resize the mask to the target size
                    mask_np = mask_tensor.cpu().numpy().astype(np.uint8)
                    mask_resized = cv2.resize(
                        mask_np,
                        (frame_masks_info.mask_width, frame_masks_info.mask_height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    mask_tensor = torch.tensor(mask_resized, dtype=torch.bool)
                    # Update the mask in obj_info
                    obj_info.mask = mask_tensor

                mask_img[obj_info.mask == True] = obj_id

                # ================================================================
                class_name = (
                    obj_info.class_name.replace(" ", "_")
                    .replace(".", "")
                    .replace("/", "_")
                )

                # Create a subdirectory for this ID
                id_dir = os.path.join(
                    individual_masks_dir, f"{class_name}_{obj_id:03d}"
                )
                id_visual_dir = os.path.join(id_dir, "visual")
                id_mask_dir = os.path.join(id_dir, "mask_data")
                id_txt_dir = os.path.join(id_dir, "txt_data")

                utils.create_dirs(id_visual_dir)
                utils.create_dirs(id_mask_dir)
                utils.create_dirs(id_txt_dir)

                # Obtain the binary mask of this object
                if torch.is_tensor(obj_info.mask):
                    binary_mask = obj_info.mask.cpu().numpy().astype(np.uint8)
                else:
                    binary_mask = obj_info.mask.astype(np.uint8)

                binary_mask = (binary_mask > 0).astype(np.uint8)

                # Check if the dimensions match and ensure that the mask size is consistent with the original image
                if binary_mask.shape != original_image.shape[:2]:
                    # print(f"  Warning: Mask shape {binary_mask.shape} != Image shape {original_image.shape[:2]}, resizing...")
                    binary_mask = cv2.resize(
                        binary_mask,
                        (original_image.shape[1], original_image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

                # Save as a color PNG (black background)
                colored_mask = np.zeros_like(original_image)
                colored_mask[binary_mask > 0] = original_image[binary_mask > 0]
                colored_mask_path = os.path.join(
                    id_visual_dir, f"{frame_number:05d}.jpg"
                )
                cv2.imwrite(colored_mask_path, colored_mask)

                """
                # Save as a PNG with an Alpha channel (transparent background)
                h, w = binary_mask.shape
                rgba_mask = np.zeros((h, w, 4), dtype=np.uint8)
            
                # Copy the RGB channel (original image color)
                rgba_mask[:, :, 0] = original_image[:, :, 0]  # B
                rgba_mask[:, :, 1] = original_image[:, :, 1]  # G
                rgba_mask[:, :, 2] = original_image[:, :, 2]  # R
            
                # Alpha channel: The mask area is 255 (opaque), and the outside is 0 (transparent)
                rgba_mask[:, :, 3] = binary_mask * 255
            
                # Save as PNG (with transparent background)
                rgba_path = os.path.join(id_dir, f"mask_{frame_number:05d}.png")
                cv2.imwrite(rgba_path, rgba_mask)
                """

                # Save binary mask
                binary_mask_path = os.path.join(id_mask_dir, f"{frame_number:05d}.npy")
                np.save(binary_mask_path, binary_mask)
                # binary_mask_path = os.path.join(id_dir, f"mask_{frame_number:05d}.jpg")
                # cv2.imwrite(binary_mask_path, binary_mask * 255)

                # Save bbox info
                bbox_info_path = os.path.join(id_txt_dir, f"{frame_number:05d}.txt")
                with open(bbox_info_path, "w") as f:
                    f.write(f"id: {obj_id}\n")
                    f.write(f"class: {obj_info.class_name}\n")
                    f.write(
                        f"bbox: [{obj_info.x1}, {obj_info.y1}, {obj_info.x2}, {obj_info.y2}]\n"
                    )

                    # calculate bbox area
                    bbox_area = (obj_info.x2 - obj_info.x1) * (
                        obj_info.y2 - obj_info.y1
                    )
                    f.write(f"bbox_area: {bbox_area}\n")

                    # calculate mask Area (number of pixels)
                    if torch.is_tensor(obj_info.mask):
                        mask_area = obj_info.mask.sum().item()
                    else:
                        mask_area = np.sum(obj_info.mask)
                    f.write(f"mask_area: {mask_area}\n")

                    f.write(f"logit: {obj_info.logit}\n")

            mask_img = mask_img.numpy().astype(np.uint16)
            np.save(os.path.join(mask_data_dir, frame_masks_info.mask_name), mask_img)

            json_data = frame_masks_info.to_dict()

            # ---- Resolve the final mask name and write it back to the frame object. ----
            mask_name = frame_masks_info.mask_name
            if not mask_name or not str(mask_name).endswith(".npy"):
                mask_name = f"mask_{frame_number:05d}.npy"
                frame_masks_info.mask_name = mask_name

            # ---- Save the mask. ----
            mask_save_path = os.path.join(mask_data_dir, mask_name)
            np.save(mask_save_path, mask_img)

            # ---- Save the JSON metadata. ----
            json_data = frame_masks_info.to_dict()
            json_file_name = mask_name.replace(".npy", ".json")
            json_data_path = os.path.join(json_data_dir, json_file_name)

            if os.path.isdir(json_data_path):
                print(f"  [Warning] {json_data_path} is a directory, skipping")
            else:
                with open(json_data_path, "w") as f:
                    json.dump(json_data, f)

    # ===========================================
    # Save the final EMA feature for each ID in the individual directory.
    # ===========================================
    print("\n[Saving] Saving final EMA features for each ID...")

    individual_masks_dir = os.path.join(output_dir, "individual")
    os.makedirs(individual_masks_dir, exist_ok=True)

    saved_count = 0
    for obj_id, feat_info in global_feature_registry.items():
        class_name = (
            feat_info["class_name"].replace(" ", "_").replace(".", "").replace("/", "_")
        )
        id_dir = os.path.join(individual_masks_dir, f"{class_name}_{obj_id:03d}")
        os.makedirs(id_dir, exist_ok=True)

        feature_npy_path = os.path.join(id_dir, "feature.npy")
        np.save(feature_npy_path, feat_info["feature"])
        saved_count += 1

    print(f"[Saving] Saved {saved_count} features to {individual_masks_dir}")
    # ===========================================

    """
    Step 6: Draw the results
    """
    print("\n")
    utils.draw_masks_and_box_with_supervision(
        raw_image_path=frame_dir,
        mask_path=mask_data_dir,
        json_path=json_data_dir,
        output_path=visual_dir,
    )

    print("\n")


if __name__ == "__main__":
    main(parse_args())
