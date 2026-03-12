import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import zscore

def match_frames_to_reference(ref_data, dataset_data):
    """
    Match dataset frames to reference frames based on angle similarity.
    
    Parameters:
    -----------
    ref_data : list of dict
        Reference frames with structure: [{'index_frame': int, 'angles': list, 'landmarks': array}, ...]
    dataset_data : list of dict
        Dataset frames with structure: [{'angles': list, 'landmarks': array, 'exists': bool}, ...]
    
    Returns:
    --------
    matched_frames : list of dict
        Dataset frames with assigned reference frame IDs
    """
    
    # Extract reference features
    ref_feats_raw = np.array([d['angles'] for d in ref_data])
    ref_frame_ids = np.array([d['index_frame'] for d in ref_data])
    
    # Normalize reference features
    ref_feats_norm = np.nan_to_num(zscore(ref_feats_raw, axis=0))
    
    # Extract dataset features
    dataset_feats_raw = np.array([
        d['angles'] if d and d.get('exists', True) else [0] * len(ref_data[0]['angles'])
        for d in dataset_data
    ])
    
    # Normalize dataset features
    dataset_feats_norm = np.nan_to_num(zscore(dataset_feats_raw, axis=0))
    
    # Compute distance matrix (reference × dataset)
    dist_matrix = cdist(ref_feats_norm, dataset_feats_norm, metric='cityblock')
    
    # For each dataset frame, find the best matching reference frame
    best_match_indices = np.argmin(dist_matrix, axis=0)
    
    # Assign reference frame IDs to dataset frames
    matched_frames = []
    for i, dataset_frame in enumerate(dataset_data):
        matched_frame = dataset_frame.copy()
        matched_frame['matched_ref_index'] = ref_frame_ids[best_match_indices[i]]
        matched_frame['match_distance'] = dist_matrix[best_match_indices[i], i]
        matched_frames.append(matched_frame)
    
    return matched_frames


# Example usage:
# Reference video frames
ref_data = [
    {'index_frame': 0, 'angles': [45, 90, 120, 60], 'landmarks': np.array([...])},
    {'index_frame': 1, 'angles': [50, 85, 115, 65], 'landmarks': np.array([...])},
    {'index_frame': 2, 'angles': [55, 80, 110, 70], 'landmarks': np.array([...])},
]

# Dataset frames to match
dataset_data = [
    {'angles': [46, 89, 119, 61], 'landmarks': np.array([...]), 'exists': True},
    {'angles': [54, 81, 111, 69], 'landmarks': np.array([...]), 'exists': True},
    {'angles': [0, 0, 0, 0], 'landmarks': None, 'exists': False},  # Missing frame
]

matched_results = match_frames_to_reference(ref_data, dataset_data)

# Print results
for i, frame in enumerate(matched_results):
    print(f"Dataset Frame {i}: Matched to Reference Frame {frame['matched_ref_index']}, "
          f"Distance: {frame['match_distance']:.3f}")