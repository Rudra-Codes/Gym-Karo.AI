import os
import cv2
import glob
import numpy as np
import torch
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import zscore
from PIL import Image
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
from tqdm import tqdm

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16  
TARGET_FRAMES = 100
REFERENCE_VIDEO_PATH = "/kaggle/input/workoutfitness-video/barbell biceps curl/barbell biceps curl_26.mp4"
DATASET_FOLDER_PATH = "/kaggle/input/workoutfitness-video/barbell biceps curl"
OUTPUT_CSV_PATH = "synced_bicep_curl_data.csv"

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
    Returns landmarks and angles.
    """
    if not image_batch: return

    # 1. BATCH DETECTION
    det_inputs = det_processor(images=image_batch, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        det_outputs = det_model(**det_inputs)
    
    sizes = torch.tensor([[img.height, img.width] for img in image_batch]).to(DEVICE)
    det_results = det_processor.post_process_object_detection(det_outputs, target_sizes=sizes, threshold=0.3)

    # 2. PREPARE FOR POSE
    valid_pose_images = []
    valid_pose_boxes = []
    valid_map_indices = []

    for i, result in enumerate(det_results):
        original_idx = index_batch[i]
        person_boxes = result["boxes"][result["labels"] == 0]
        
        if len(person_boxes) > 0:
            box = person_boxes[0].cpu().numpy()
            box_coco = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            
            valid_pose_images.append(image_batch[i])
            valid_pose_boxes.append([box_coco])
            valid_map_indices.append(original_idx)
        else:
            results_container[original_idx] = {
                "exists": False, 
                "angles": [0]*4,
                "landmarks": [[0, 0]] * 17  # 17 keypoints for COCO format
            }

    # 3. BATCH POSE ESTIMATION
    if valid_pose_images:
        pose_inputs = pose_processor(images=valid_pose_images, boxes=valid_pose_boxes, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            pose_outputs = pose_model(**pose_inputs, dataset_index=torch.tensor([0]).to(DEVICE))
        
        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=valid_pose_boxes)

        # 4. EXTRACT FEATURES AND LANDMARKS
        for i, result in enumerate(pose_results):
            original_idx = valid_map_indices[i]
            
            if len(result) > 0:
                kpts = result[0]["keypoints"]
                
                # Extract all 17 landmarks
                landmarks = [get_kp(kpts, j).tolist() for j in range(17)]
                
                # Calculate angles
                angles = [
                    calculate_angle_2d(get_kp(kpts, 6), get_kp(kpts, 8), get_kp(kpts, 10)),  # R_Elbow
                    calculate_angle_2d(get_kp(kpts, 5), get_kp(kpts, 7), get_kp(kpts, 9)),   # L_Elbow
                    calculate_angle_2d(get_kp(kpts, 12), get_kp(kpts, 6), get_kp(kpts, 8)), # R_Shoulder
                    calculate_angle_2d(get_kp(kpts, 11), get_kp(kpts, 5), get_kp(kpts, 7)), # L_Shoulder
                ]
                
                results_container[original_idx] = {
                    "exists": True, 
                    "angles": angles,
                    "landmarks": landmarks
                }
            else:
                results_container[original_idx] = {
                    "exists": False, 
                    "angles": [0]*4,
                    "landmarks": [[0, 0]] * 17
                }

def process_video_path(video_path, target_frames):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0: return []
    
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    results_container = [None] * len(indices)
    
    image_batch = []
    index_batch = []
    
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame)
        
        image_batch.append(pil_image)
        index_batch.append(i)
        
        if len(image_batch) >= BATCH_SIZE:
            process_combined_batch(image_batch, index_batch, results_container)
            image_batch = []
            index_batch = []

    if image_batch:
        process_combined_batch(image_batch, index_batch, results_container)
        
    cap.release()
    return results_container

# --- MAIN ANALYSIS ---
def run_analysis():
    # 1. Process Reference Video
    print(f"Processing Reference Video: {REFERENCE_VIDEO_PATH}")
    ref_data = process_video_path(REFERENCE_VIDEO_PATH, TARGET_FRAMES)
    if not ref_data: 
        print("Failed to process reference video")
        return

    # Extract features for matching
    ref_feats_raw = np.array([d['angles'] if d and d['exists'] else [0]*4 for d in ref_data])
    ref_feats_norm = np.nan_to_num(zscore(ref_feats_raw, axis=0))

    # 2. Process Dataset Videos
    dataset_videos = glob.glob(os.path.join(DATASET_FOLDER_PATH, "*.mp4"))
    print(f"Found {len(dataset_videos)} videos in dataset.")

    all_rows = []
    
    for vid_path in tqdm(dataset_videos, desc="Processing videos"):
        video_name = os.path.basename(vid_path)
        
        # Skip if this is the reference video
        if vid_path == REFERENCE_VIDEO_PATH: 
            continue
        
        user_data = process_video_path(vid_path, TARGET_FRAMES)
        if not user_data: 
            continue

        # Extract features for matching
        user_feats_raw = np.array([d['angles'] if d and d['exists'] else [0]*4 for d in user_data])
        user_feats_norm = np.nan_to_num(zscore(user_feats_raw, axis=0))

        # Find best matching frames using DTW-like alignment
        dist_matrix = cdist(ref_feats_norm, user_feats_norm, metric='cityblock')
        best_match_indices = np.argmin(dist_matrix, axis=1)

        # Create rows for synced frames
        for ref_idx, user_match_idx in enumerate(best_match_indices):
            ref_frame = ref_data[ref_idx]
            user_frame = user_data[user_match_idx]
            
            if not (ref_frame and ref_frame['exists'] and user_frame and user_frame['exists']):
                continue
            
            row = {
                'Synced_Frame_Index': ref_idx,
                'Video_Name': video_name,
                'Reference_Frame_Index': ref_idx,
                'Dataset_Frame_Index': user_match_idx,
                
                # Reference angles
                'Ref_R_Elbow_Angle': ref_frame['angles'][0],
                'Ref_L_Elbow_Angle': ref_frame['angles'][1],
                'Ref_R_Shoulder_Angle': ref_frame['angles'][2],
                'Ref_L_Shoulder_Angle': ref_frame['angles'][3],
                
                # Dataset angles
                'Dataset_R_Elbow_Angle': user_frame['angles'][0],
                'Dataset_L_Elbow_Angle': user_frame['angles'][1],
                'Dataset_R_Shoulder_Angle': user_frame['angles'][2],
                'Dataset_L_Shoulder_Angle': user_frame['angles'][3],
            }
            
            # Add landmarks (17 keypoints, each with x,y)
            keypoint_names = ['Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 
                            'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow',
                            'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip',
                            'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle']
            
            for i, kp_name in enumerate(keypoint_names):
                row[f'Ref_{kp_name}_X'] = ref_frame['landmarks'][i][0]
                row[f'Ref_{kp_name}_Y'] = ref_frame['landmarks'][i][1]
                row[f'Dataset_{kp_name}_X'] = user_frame['landmarks'][i][0]
                row[f'Dataset_{kp_name}_Y'] = user_frame['landmarks'][i][1]
            
            all_rows.append(row)

    # 3. Save to CSV
    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\nAnalysis Complete!")
        print(f"Total synced frames saved: {len(all_rows)}")
        print(f"Data saved to: {OUTPUT_CSV_PATH}")
    else:
        print("No data to save!")

if __name__ == "__main__":
    run_analysis()