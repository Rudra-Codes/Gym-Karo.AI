import os
import cv2
import glob
import numpy as np
import torch
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import zscore, mode
from PIL import Image
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
from tqdm import tqdm

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Increase batch size if you have a strong GPU (e.g., 3090/4090 can handle 32 or 64)
BATCH_SIZE = 16  
TARGET_FRAMES = 100
# REFERENCE_VIDEO_PATH = "path/to/reference_trainer.mp4"
# DATASET_FOLDER_PATH = "path/to/kaggle_dataset/"
REFERENCE_VIDEO_PATH = "/kaggle/input/workoutfitness-video/barbell biceps curl/barbell biceps curl_26.mp4"
DATASET_FOLDER_PATH = "/kaggle/input/workoutfitness-video/barbell biceps curl"
OUTPUT_CSV_PATH = "bicep_curl_analysis_optimized.csv"

# --- LOAD MODELS ---
print(f"Loading AI Models on {DEVICE}...")
det_processor = AutoProcessor.from_pretrained("PekingU/rtdetr_r50vd_coco_o365")
det_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_coco_o365", device_map=DEVICE)
pose_processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-huge")
pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-huge", device_map=DEVICE)
print("Models loaded successfully.")

# --- BICEP CURL HELPERS ---
def calculate_angle_2d(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    if np.all(a == 0) or np.all(b == 0) or np.all(c == 0): return 0.0
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0: return 0.0
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def get_kp(kpts, idx):
    if idx >= len(kpts): return np.array([0.0, 0.0])
    return kpts[idx].cpu().numpy()

def process_combined_batch(image_batch, index_batch, results_container):
    """
    Runs BOTH Detection and Pose Estimation in batches.
    """
    if not image_batch: return

    # 1. BATCH DETECTION (All frames at once)
    det_inputs = det_processor(images=image_batch, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        det_outputs = det_model(**det_inputs)
    
    # Post-process detection for the whole batch
    # Note: target_sizes must be a tensor of size (Batch_Size, 2)
    sizes = torch.tensor([[img.height, img.width] for img in image_batch]).to(DEVICE)
    det_results = det_processor.post_process_object_detection(det_outputs, target_sizes=sizes, threshold=0.3)

    # 2. PREPARE FOR POSE (Filter empty frames)
    valid_pose_images = []
    valid_pose_boxes = []
    valid_map_indices = [] # Maps back to original results_container index

    for i, result in enumerate(det_results):
        original_idx = index_batch[i]
        
        # Filter for Person class (Label 0 in COCO)
        person_boxes = result["boxes"][result["labels"] == 0]
        
        if len(person_boxes) > 0:
            # Take the first person found
            box = person_boxes[0].cpu().numpy()
            # Convert [x1, y1, x2, y2] -> [x, y, w, h]
            box_coco = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            
            valid_pose_images.append(image_batch[i])
            valid_pose_boxes.append([box_coco]) # List of lists expected
            valid_map_indices.append(original_idx)
        else:
            # No person detected in this frame
            results_container[original_idx] = {"exists": False, "features": [0]*4}

    # 3. BATCH POSE ESTIMATION (Only run on frames with people)
    if valid_pose_images:
        pose_inputs = pose_processor(images=valid_pose_images, boxes=valid_pose_boxes, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            pose_outputs = pose_model(**pose_inputs, dataset_index=torch.tensor([0]).to(DEVICE))
        
        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=valid_pose_boxes)

        # 4. EXTRACT FEATURES
        for i, result in enumerate(pose_results):
            original_idx = valid_map_indices[i]
            
            if len(result) > 0:
                kpts = result[0]["keypoints"]
                angles = [
                    calculate_angle_2d(get_kp(kpts, 6), get_kp(kpts, 8), get_kp(kpts, 10)),  # R_Elbow
                    calculate_angle_2d(get_kp(kpts, 5), get_kp(kpts, 7), get_kp(kpts, 9)),   # L_Elbow
                    calculate_angle_2d(get_kp(kpts, 12), get_kp(kpts, 6), get_kp(kpts, 8)), # R_Shoulder
                    calculate_angle_2d(get_kp(kpts, 11), get_kp(kpts, 5), get_kp(kpts, 7)), # L_Shoulder
                ]
                results_container[original_idx] = {"exists": True, "features": angles}
            else:
                results_container[original_idx] = {"exists": False, "features": [0]*4}

def process_video_path(video_path, target_frames):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0: return []
    
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    results_container = [None] * len(indices)
    
    # --- BATCHING BUFFERS ---
    image_batch = []
    index_batch = []
    
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
        
        # Convert to PIL for Transformers
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame)
        
        image_batch.append(pil_image)
        index_batch.append(i)
        
        # WHEN BATCH IS FULL -> PROCESS EVERYTHING
        if len(image_batch) >= BATCH_SIZE:
            process_combined_batch(image_batch, index_batch, results_container)
            image_batch = []
            index_batch = []

    # Process leftovers
    if image_batch:
        process_combined_batch(image_batch, index_batch, results_container)
        
    cap.release()
    return [d for d in results_container if d is not None and d['exists']]

# --- MAIN ANALYSIS (Same as before) ---
def run_analysis():
    # 1. Process Reference
    print(f"Processing Reference Video: {REFERENCE_VIDEO_PATH}")
    ref_data = process_video_path(REFERENCE_VIDEO_PATH, TARGET_FRAMES)
    if not ref_data: return

    ref_feats_raw = np.array([d['features'] for d in ref_data])
    ref_feats_norm = np.nan_to_num(zscore(ref_feats_raw, axis=0))
    aggregated_features = [[] for _ in range(len(ref_feats_raw))]

    # 2. Process Dataset
    dataset_videos = glob.glob(os.path.join(DATASET_FOLDER_PATH, "*.mp4"))
    print(f"Found {len(dataset_videos)} videos in dataset.")

    for vid_path in tqdm(dataset_videos):
        if vid_path == REFERENCE_VIDEO_PATH: continue
        
        user_data = process_video_path(vid_path, TARGET_FRAMES)
        if not user_data: continue

        user_feats_raw = np.array([d['features'] for d in user_data])
        user_feats_norm = np.nan_to_num(zscore(user_feats_raw, axis=0))

        dist_matrix = cdist(ref_feats_norm, user_feats_norm, metric='cityblock')
        best_match_indices = np.argmin(dist_matrix, axis=1)

        for ref_idx, user_match_idx in enumerate(best_match_indices):
            aggregated_features[ref_idx].append(user_feats_raw[user_match_idx])

    # 3. Save
    csv_rows = []
    feature_names = ["R_Elbow", "L_Elbow", "R_Shoulder", "L_Shoulder"]

    print("Calculating statistics...")
    for i, frame_collection in enumerate(aggregated_features):
        if not frame_collection: continue
        data_matrix = np.array(frame_collection)
        
        mean_vec = np.mean(data_matrix, axis=0)
        median_vec = np.median(data_matrix, axis=0)
        std_vec = np.std(data_matrix, axis=0)
        
        rounded_matrix = np.round(data_matrix).astype(int)
        mode_result = mode(rounded_matrix, axis=0)
        if hasattr(mode_result, 'mode'):
             mode_vec = mode_result.mode
             if mode_vec.ndim > 1: mode_vec = mode_vec.flatten()
        else:
             mode_vec = mode_result[0]

        row = {"Frame_ID": i}
        for f_idx, f_name in enumerate(feature_names):
            row[f"{f_name}_Mean"] = mean_vec[f_idx]
            row[f"{f_name}_Median"] = median_vec[f_idx]
            row[f"{f_name}_Mode"] = mode_vec[f_idx]
            row[f"{f_name}_Std"] = std_vec[f_idx]
        csv_rows.append(row)

    pd.DataFrame(csv_rows).to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Analysis Complete. Data saved to {OUTPUT_CSV_PATH}")

if __name__ == "__main__":
    run_analysis()