# GD-SAM2-Track

A text-prompted video object segmentation and tracking demo built on:

- **Grounding DINO** for open-vocabulary object detection from text.
- **SAM 2 Image Predictor** for converting detection boxes into pixel-level masks.
- **DINOv2** for extracting appearance features used to associate object identities.
- **SAM 2 Video Predictor** for propagating masks through time.

`tracking_demo.py` does not require a manually annotated first-frame mask. The user provides a video or a directory of frames and an English object description. The script handles text normalization, detection, segmentation, identity association, temporal propagation, result serialization, and visualization.

## Features

- Accepts either a video file or a directory of extracted frames.
- Supports open-vocabulary text prompts such as `person`, `dog`, and `car`.
- Supports multiple categories in one prompt, such as `--text person,dog`.
- Automatically converts prompts to the lowercase, period-terminated format expected by Grounding DINO.
- Generates and propagates pixel-level masks with SAM 2.
- Associates detections with existing tracks using bounding-box IoU and DINOv2 feature similarity.
- Updates matched appearance features with exponential moving average (EMA).
- Filters unstable tracks by mask area, abrupt center-point jumps, and duplicate bounding boxes.
- Saves full-frame ID masks, JSON metadata, individual object crops, bounding-box text files, and final feature vectors.

## Requirements

- Linux or WSL2
- Python 3.10
- An NVIDIA GPU with a driver compatible with CUDA 12.6
- Anaconda or Miniconda
- `wget` or `curl`
- Network access to GitHub, the PyTorch package index, and Hugging Face

The script automatically falls back to CPU when CUDA is unavailable. However, Grounding DINO, SAM 2.1 Large, and DINOv2 are too slow for practical CPU inference. An NVIDIA GPU is strongly recommended.

## Installation

Create the environment and install the required packages:

```bash
conda create -n prompt_track python=3.10 -y
conda activate prompt_track

pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126

git clone https://github.com/elowendeng/GD_SAM2_Track.git
cd GD_SAM2_Track
pip install -e .

pip install opencv-python transformers supervision
```

Verify the PyTorch and CUDA installation:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If `nvcc` is unavailable or the optional SAM 2 CUDA extension fails to build, install the project with the extension disabled:

```bash
SAM2_BUILD_CUDA=0 pip install -e .
```

The optional SAM 2 CUDA extension is used for some post-processing operations. Disabling it usually leaves the main tracking pipeline functional.

## Download Checkpoints

Download the official SAM 2.1 checkpoints:

```bash
cd checkpoints && \
./download_ckpts.sh && \
cd ..
```

The script downloads all four SAM 2.1 checkpoints. The default configuration in `tracking_demo.py` uses:

```text
./checkpoints/sam2.1_hiera_large.pt
configs/sam2.1/sam2.1_hiera_l.yaml
```

The following Hugging Face models are downloaded automatically on the first run:

```text
IDEA-Research/grounding-dino-tiny
facebook/dinov2-small
```

If the machine cannot access Hugging Face, prepare the model cache in advance or modify the model IDs or paths in `tracking_demo.py`. You can specify a custom cache directory with:

```bash
export HF_HOME=/path/to/huggingface_cache
```

## Quick Start

### Option 1: Video Input

```bash
python tracking_demo.py \
  --input_video_path notebooks/videos/bedroom.mp4 \
  --text person
```

For video input, frames are extracted at `SAMPLE_FPS`, which defaults to 3 frames per second. The extracted frames are saved to:

```text
./outputs/frames
```

The current configuration has:

```python
CONVERT_VIDEO_TO_FRAMES = True
```

As a result, `--input_video_path` converts the video into frames before tracking. If this setting is changed to `False`, video input raises an error. In that case, extract the frames first and use `--input_frames_path`.

### Option 2: Frame Directory Input

```bash
python tracking_demo.py \
  --input_frames_path path/to/frames \
  --text person
```

The frame directory must follow these rules:

- Image extensions must be `.jpg`, `.jpeg`, or `.png`. Extension matching is case-insensitive.
- Filename stems must be numeric, for example `00001.jpg` and `00002.jpg`.
- Frames are sorted by their numeric index.
- The directory must contain at least one valid frame.

The repository includes a ready-to-use frame sequence:

```bash
python tracking_demo.py \
  --input_frames_path notebooks/videos/bedroom \
  --text person
```

`--input_video_path` and `--input_frames_path` are mutually exclusive. Exactly one of them must be provided.

## Text Prompts

The default value of `--text` is `person`. Grounding DINO expects lowercase text queries with each category terminated by a period. The script normalizes prompts automatically, so multiple categories can be separated with commas.

### Single Category

```bash
python tracking_demo.py \
  --input_video_path video.mp4 \
  --text person
```

### Multiple Categories

```bash
python tracking_demo.py \
  --input_video_path video.mp4 \
  --text person,dog
```

The normalized prompt is:

```text
person. dog.
```

Chinese commas are also accepted:

```text
person，dog  ->  person. dog.
```

Quote category names that contain spaces:

```bash
python tracking_demo.py \
  --input_video_path video.mp4 \
  --text "traffic light,person"
```

The normalized prompt is:

```text
traffic light. person.
```

Use short and explicit English category names when possible. Abstract or highly detailed descriptions may reduce Grounding DINO detection quality.

## Command-Line Arguments

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--input_video_path` | One of the two input options | None | Input video path; frames are extracted before tracking |
| `--input_frames_path` | One of the two input options | None | Directory of pre-extracted frames |
| `--text` | No | `person` | Text prompt; multiple categories may be separated by commas |

Show the complete help message:

```bash
python tracking_demo.py --help
```

## Code Configuration

Settings other than the input path and text prompt are configured directly at the top of `tracking_demo.py`.

| Parameter | Default | Purpose |
| --- | --- | --- |
| `SAM2_CHECKPOINT` | `./checkpoints/sam2.1_hiera_large.pt` | SAM 2 checkpoint |
| `MODEL_CONFIG` | `configs/sam2.1/sam2.1_hiera_l.yaml` | SAM 2 model configuration |
| `GD_MODEL_ID` | `IDEA-Research/grounding-dino-tiny` | Grounding DINO model |
| `DINOV2_MODEL_ID` | `facebook/dinov2-small` | DINOv2 feature model |
| `SAMPLE_FPS` | `3` | Video frame extraction rate |
| `IMAGE_FORMAT` | `jpg` | Extracted frame image format |
| `IMAGE_QUALITY` | `95` | JPEG output quality |
| `CONVERT_VIDEO_TO_FRAMES` | `True` | Whether video input must be converted to frames |
| `VIDEO_FRAME_DIR` | `./outputs/frames` | Extracted frame output directory |
| `OUTPUT_DIR` | `./outputs/tracks` | Tracking result root directory |
| `DETECTION_STEP` | `6` | Number of frame indices between detection passes |
| `NMS_IOU_THRESHOLD` | `0.4` | IoU threshold for detection-box NMS |
| `GD_DETECTION_THRESHOLD` | `0.3` | Grounding DINO detection threshold |
| `TEXT_THRESHOLD` | `0.25` | Grounding DINO text-matching threshold |
| `W_BBOX_IOU` | `0.4` | Bounding-box IoU weight for association |
| `W_FEATURE` | `0.6` | Appearance-feature weight for association |
| `MATCH_SCORE_THRESHOLD` | `0.5` | Minimum combined association score |
| `FEATURE_EMA_ALPHA` | `0.8` | Weight of the previous feature in EMA |
| `MIN_MASK_AREA_RATIO` | `0.0005` | Minimum mask area as a fraction of the image |
| `MIN_BBOX_IOU_FOR_MATCH` | `0.1` | Minimum bounding-box IoU for association |
| `DUPLICATE_BBOX_IOU_THRESHOLD` | `0.5` | Bounding-box IoU threshold for ID deduplication |
| `MAX_JUMP_RATIO` | `2.0` | Scale multiplier that triggers center-jump rejection |

## Output Layout

Results are written to `./outputs/tracks` by default:

```text
outputs/
├── frames/
│   └── 00001.jpg                   # Generated frames for video input
└── tracks/
    ├── collective/
    │   ├── mask_data/
    │   │   └── mask_00000.npy      # Full-frame object ID mask
    │   ├── json_data/
    │   │   └── mask_00000.json     # Object boxes and class metadata
    │   └── visual/
    │       └── 00000.jpg           # Mask, box, and ID visualization
    └── individual/
        └── person_001/
            ├── visual/
            │   └── 00000.jpg       # Object crop on a black background
            ├── mask_data/
            │   └── 00000.npy       # Binary mask for one object
            ├── txt_data/
            │   └── 00000.txt       # ID, class, box, areas, and logit
            └── feature.npy         # Final EMA feature for this ID
```

The masks in `collective/mask_data` are `uint16` object-ID maps. Background pixels have value `0`, and each object has a positive integer ID. The JSON files store the mask name, image dimensions, and metadata for each object; they do not duplicate the mask array.

Each object text file contains:

```text
id
class
bbox: [x1, y1, x2, y2]
bbox_area
mask_area
logit
```

The script rebuilds `OUTPUT_DIR` with `force=True` at startup. Any previous results in `outputs/tracks` are therefore deleted. Back up old results or change `OUTPUT_DIR` if they need to be preserved.

## Algorithm Overview

The tracker is not a conventional per-frame detector, nor is it a SAM 2 session initialized from a manually supplied first-frame mask. It uses

> **sparse re-detection + dense temporal propagation + appearance association**

1. Grounding DINO re-detects objects on selected keyframes.
2. SAM 2 Image Predictor converts each detected box into a pixel-level mask.
3. DINOv2 appearance features and bounding-box IoU associate detections with existing track IDs.
4. SAM 2 Video Predictor propagates masks between neighboring detection keyframes.
5. Area, center-jump, and duplicate-box checks suppress unreliable tracks between detections.

```mermaid
flowchart TD
    A[Video or frame directory] --> B[Extract frames and sort numeric names]
    B --> C[Load Grounding DINO, SAM 2, and DINOv2]
    C --> D[Select keyframe start_frame_idx]
    D --> E[Restore SAM 2 state from previous global masks]
    E --> F[Run Grounding DINO text detection]
    F --> G[Apply NMS]
    G --> H[Generate masks with SAM 2 Image Predictor]
    H --> I[Extract DINOv2 appearance features]
    I --> J[Associate detections and tracks by IoU and cosine similarity]
    J --> K[Update IDs, add new IDs, and filter unreliable tracks]
    K --> L[Propagate masks with SAM 2 Video Predictor]
    L --> M[Save masks, JSON, object crops, and visualizations]
    M --> N{Are more frames available?}
    N -->|Yes| D
    N -->|No| O[Finish]
```

## Detailed Tracking Pipeline

### 1. Input Preparation

For video input, `extract_frames_from_video()`:

- Reads the original video FPS.
- Computes the sampling interval from `SAMPLE_FPS`.
- Saves frames using numeric names such as `00001.jpg` and `00002.jpg`.
- Rescans the output directory and sorts frames by numeric filename.

For frame-directory input, the script validates the image extensions and numeric filename stems, then builds the ordered `frame_names` list directly.

### 2. Model Initialization

The following models are initialized:

| Model | Role |
| --- | --- |
| Grounding DINO Tiny | Detects boxes, classes, and confidence scores from text |
| SAM 2 Image Predictor | Produces masks from bounding-box prompts |
| SAM 2 Video Predictor | Propagates mask prompts through time |
| DINOv2 Small | Extracts CLS features for track association |

When CUDA is available, inference uses bfloat16 autocast. Ampere and newer GPUs also enable TF32.

### 3. Batch Processing Loop

The main loop is:

```python
for start_frame_idx in range(0, len(frame_names), DETECTION_STEP):
    ...
```

With the default `DETECTION_STEP = 6`, detection and image segmentation run every 6 frame indices. SAM 2 Video Predictor handles mask propagation between those keyframes.

### 4. Restoring Tracks at the Current Keyframe

The script maintains `global_tracking_state`, which stores the masks, IDs, classes, logits, and features produced at the end of the previous propagation batch.

At a new keyframe:

1. The SAM 2 video inference state is reset.
2. Existing target masks are registered as mask prompts at the keyframe.
3. A short SAM 2 propagation produces `current_sam2_tracks`.

These results provide both:

- The current SAM 2 prediction for previously known objects.
- The existing track candidates used during detection-to-track association.

### 5. Grounding DINO Text Detection

Grounding DINO receives the current keyframe and a normalized prompt such as:

```text
person. dog.
```

Detection uses:

```python
GD_DETECTION_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.25
```

The output contains predicted boxes, class labels, and scores.

### 6. NMS Deduplication

Grounding DINO can produce multiple overlapping boxes for the same object. Non-maximum suppression uses:

```python
NMS_IOU_THRESHOLD = 0.4
```

Among overlapping boxes, the box with the higher score is retained. The current implementation applies class-agnostic NMS to all detections together.

### 7. SAM 2 Image Mask Generation

The filtered boxes are passed to SAM 2 Image Predictor as box prompts:

```python
masks, scores, logits = image_predictor.predict(
    point_coords=None,
    point_labels=None,
    box=input_boxes,
    multimask_output=False,
)
```

Each output mask corresponds to one detection box. The Grounding DINO class labels and bounding boxes are stored with the masks in a `DictionaryModel`.

### 8. DINOv2 Appearance Feature Extraction

For each detected object:

1. Crop the image using the bounding box.
2. Replace pixels outside the mask with the mean color of the crop.
3. Run the resulting crop through DINOv2.
4. Take the CLS token as the appearance feature.
5. Apply L2 normalization.

The normalized feature is used when associating the new detection with existing tracks.

### 9. Associating Detections with Existing Tracks

For a new detection `D` and an existing track `T`:

```text
bbox_iou = IoU(B_D, B_T)
feature_similarity = cosine(f_D, f_T)
score = 0.4 * bbox_iou + 0.6 * feature_similarity
```

The default weights are:

```python
W_BBOX_IOU = 0.4
W_FEATURE = 0.6
```

A match must satisfy both conditions:

```text
bbox_iou >= MIN_BBOX_IOU_FOR_MATCH
score >= MATCH_SCORE_THRESHOLD
```

Association is a greedy one-to-one assignment:

1. Build every detection-track candidate.
2. Sort candidates by combined score in descending order.
3. Accept the highest-scoring valid candidate.
4. Allow each detection to match at most one track.
5. Allow each track to match at most one detection.

A matched detection inherits the existing track ID and contributes its new mask, class, and logit.

### 10. Feature EMA Update

For a matched track, the appearance feature is updated as:

```text
f_t = 0.8 * f_(t-1) + 0.2 * f_detection
```

The updated feature is normalized again. This retains historical appearance information while gradually adapting to changes in lighting, pose, and scale.

### 11. New IDs and SAM 2-Only Track Retention

An unmatched detection increments the global object counter and receives a new ID.

An existing track that is not matched to a new detection is not immediately removed. It passes through the following filters.

#### Area Filter

```text
mask_area >= image_width * image_height * MIN_MASK_AREA_RATIO
```

Small masks are discarded.

#### Center-Point Jump Filter

Let `c` be the object center and `s` the average bounding-box width and height:

```text
distance(c_current, c_previous) <= MAX_JUMP_RATIO * s
```

A larger displacement is treated as an abnormal jump or zombie track. This prevents an incorrect SAM 2 propagation from surviving indefinitely.

#### Bounding-Box Deduplication

If two IDs have a bounding-box IoU above `DUPLICATE_BBOX_IOU_THRESHOLD`, only the object with the higher logit is retained.

The final object set for the keyframe consists of inherited IDs, newly assigned IDs, and valid SAM 2-only tracks.

### 12. SAM 2 Batch Propagation

After the keyframe object set is finalized:

1. Reset the SAM 2 video predictor state.
2. Register every object mask at `start_frame_idx`.
3. Call `propagate_in_video()`.
4. Propagate for at most `DETECTION_STEP` frames.
5. Convert output logits to binary masks with `mask_logits > 0`.
6. Discard empty masks and invalid bounding boxes.
7. Update `global_tracking_state` with the latest propagated frame.

Detection and image-prompted segmentation therefore run only at keyframes. Intermediate frames are primarily handled by SAM 2 temporal propagation.

### 13. Handling Keyframes Without Detections

If a keyframe contains no detected object, the script:

- Tries to reuse the previous SAM 2 mask state.
- Saves empty masks and empty JSON files for the current batch if no valid object remains.
- Continues with the next keyframe.

This preserves a per-frame output timeline.

### 14. Saving Results

For each propagated frame, the script saves:

- A full-frame object-ID mask.
- JSON object metadata.
- A black-background crop for each object ID.
- A binary mask for each object ID.
- A text file containing the ID, class, box, areas, and logit.
- A combined mask, box, and ID visualization generated with Supervision.

After all frames are processed, each final track ID also receives a normalized EMA feature file named `feature.npy`.

## ID Lifecycle

The track-ID lifecycle can be summarized as:

```text
New detection with no valid existing match
    -> assign a new ID

New detection with a valid match
    -> inherit the existing ID
    -> update the feature with EMA
    -> use the new mask and bounding box

SAM 2-only track
    -> retain temporarily if area and jump checks pass

Empty mask, tiny area, abnormal jump, or duplicate box
    -> discard from the current batch
```

Track IDs are not shared across separate runs. ID assignment restarts from zero each time the script is launched.

## Tuning Guidelines

### Too Many Missed Detections

- Lower `GD_DETECTION_THRESHOLD`.
- Lower `TEXT_THRESHOLD`.
- Use more explicit English category names.
- Increase `SAMPLE_FPS` so source frames are closer in time.

### Too Many False Detections or Multiple IDs for One Object

- Lower `NMS_IOU_THRESHOLD` to suppress overlapping boxes more aggressively. Because NMS is class-agnostic, an excessively low value may remove nearby distinct objects.
- Increase `GD_DETECTION_THRESHOLD`.
- Increase `MATCH_SCORE_THRESHOLD`.
- Lower `DUPLICATE_BBOX_IOU_THRESHOLD` to deduplicate ID boxes more aggressively.
- Review whether `W_BBOX_IOU` and `W_FEATURE` fit the scene.

### Frequent Track Loss or ID Switches

- Increase `W_FEATURE`.
- Adjust `FEATURE_EMA_ALPHA`.
- Increase `MAX_JUMP_RATIO`; an excessively large value may preserve incorrect propagation.
- Reduce `DETECTION_STEP` to run detection more frequently.

### Slow Inference

- Reduce `SAMPLE_FPS`.
- Increase `DETECTION_STEP` to reduce Grounding DINO and SAM 2 Image Predictor calls.
- Use a smaller SAM 2.1 checkpoint and its matching configuration, such as Small or Tiny.
- Reduce input resolution or video length.

When changing SAM 2 checkpoints, the checkpoint and config must match. For example:

```python
SAM2_CHECKPOINT = "./checkpoints/sam2.1_hiera_small.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
```

## Troubleshooting

### `torch.cuda.is_available()` Returns `False`

Check the NVIDIA driver and the CUDA version reported by PyTorch:

```bash
nvidia-smi
python -c "import torch; print(torch.version.cuda); print(torch.cuda.is_available())"
```

Confirm that PyTorch was installed from the cu126 index.

### Checkpoint Not Found

Check the file:

```bash
ls -lh checkpoints/sam2.1_hiera_large.pt
```

If it is missing:

```bash
cd checkpoints && ./download_ckpts.sh && cd ..
```

### Hugging Face Download Failure

Confirm that Hugging Face is reachable, or configure a cache directory:

```bash
export HF_HOME=/path/to/huggingface_cache
```

### `Frame filenames ... must use numeric stems`

Input frames must use numeric filenames:

```text
00001.jpg
00002.jpg
00003.jpg
```

The following names are not accepted:

```text
frame_00001.jpg
image-a.jpg
```

### Previous Results Disappear

The script force-rebuilds `OUTPUT_DIR` when it starts. Copy `outputs/tracks` before running again, or change:

```python
OUTPUT_DIR = "./outputs/tracks"
```

### CUDA Out of Memory

- Use `sam2.1_hiera_small.pt` or `sam2.1_hiera_tiny.pt`.
- Process a shorter video.
- Reduce the input resolution.
- Stop other GPU applications before running the tracker.

## Project Structure

```text
GD_SAM2_Track/
├── tracking_demo.py
├── utils/
│   ├── dictionary_model.py
│   └── common_utils.py
├── sam2/
├── checkpoints/
├── notebooks/videos/
├── setup.py
└── README.md
```

- `tracking_demo.py` contains the CLI and complete tracking loop.
- `utils/dictionary_model.py` defines object state, masks, and JSON structures.
- `utils/common_utils.py` contains directory, I/O, and visualization helpers.
- `sam2/` contains the SAM 2 model and inference code.
- `checkpoints/` stores the SAM 2.1 checkpoints.

## Limitations

- Detection quality depends on how well Grounding DINO understands the requested category.
- NMS and bbox IoU association are class-agnostic, so heavily overlapping objects of different classes may cause conflicts.
- A track that is lost after long occlusion or after leaving the frame may not recover its original ID.
- Fast motion, severe blur, low resolution, and heavy occlusion reduce temporal propagation stability.
- This repository is an inference demo; it does not include model training or fine-tuning.
- Track IDs are valid only within a single run.

## Acknowledgements

This project uses or builds on the following open-source projects and research:

- [SAM 2](https://github.com/facebookresearch/sam2)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [Transformers](https://github.com/huggingface/transformers)
- [Supervision](https://github.com/roboflow/supervision)

## License

SAM 2-related code and checkpoints in this repository follow the repository's original [Apache 2.0 License](./LICENSE). Third-party models, checkpoints, and dependencies remain subject to their respective licenses.
