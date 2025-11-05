import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

def extract_frames(video_path, num_frames=16, target_size=(224, 224)):
    """Extract uniformly sampled frames from video"""
    cap = cv2.VideoCapture(str(video_path))
    
    # Get total frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print(f"Warning: Could not read {video_path}")
        return None
    
    # Calculate frame indices to sample
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if ret:
            # Resize frame
            frame = cv2.resize(frame, target_size)
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            # If frame read fails, duplicate last frame
            if frames:
                frames.append(frames[-1])
            else:
                print(f"Warning: Could not read frame {idx} from {video_path}")
                return None
    
    cap.release()
    
    # Convert to tensor: (T, H, W, C) -> (C, T, H, W)
    if len(frames) == num_frames:
        video_tensor = np.stack(frames)  # (T, H, W, C)
        video_tensor = torch.from_numpy(video_tensor).permute(3, 0, 1, 2)  # (C, T, H, W)
        video_tensor = video_tensor.float() / 255.0  # Normalize to [0, 1]
        return video_tensor
    else:
        return None

def prepare_dataset(video_dir, output_dir, num_frames=16):
    """
    Prepare dataset from video files
    
    Expected structure:
    video_dir/
        emotion1/
            video1.mp4
            video2.mp4
        emotion2/
            video3.mp4
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Get all emotion classes
    emotion_classes = sorted([d.name for d in video_dir.iterdir() if d.is_dir()])
    class_to_idx = {cls: idx for idx, cls in enumerate(emotion_classes)}
    
    print(f"Found {len(emotion_classes)} emotion classes: {emotion_classes}")
    
    # Process each video
    all_data = []
    
    for emotion_class in emotion_classes:
        class_dir = video_dir / emotion_class
        video_files = list(class_dir.glob("*.mp4")) + list(class_dir.glob("*.avi"))
        
        print(f"\nProcessing {emotion_class}: {len(video_files)} videos")
        
        for video_file in tqdm(video_files):
            # Extract frames
            video_tensor = extract_frames(video_file, num_frames=num_frames)
            
            if video_tensor is not None:
                # Save preprocessed tensor
                output_file = output_dir / f"{emotion_class}_{video_file.stem}.pt"
                torch.save({
                    'frames': video_tensor,
                    'label': class_to_idx[emotion_class],
                    'emotion': emotion_class,
                    'video_path': str(video_file)
                }, output_file)
                
                all_data.append({
                    'file': str(output_file),
                    'label': class_to_idx[emotion_class],
                    'emotion': emotion_class
                })
    
    # Save metadata
    metadata = {
        'num_videos': len(all_data),
        'num_classes': len(emotion_classes),
        'classes': emotion_classes,
        'class_to_idx': class_to_idx,
        'data': all_data
    }
    
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✅ Processed {len(all_data)} videos")
    print(f"✅ Saved to {output_dir}")
    print(f"✅ Classes: {emotion_classes}")
    
    return metadata

if __name__ == "__main__":
    # CHANGE THESE PATHS TO YOUR DATA
    VIDEO_DIR = "../organized_videos"  # Organized videos from organize_final.py
    OUTPUT_DIR = "../processed_videos"  # Where to save processed frames
    
    metadata = prepare_dataset(VIDEO_DIR, OUTPUT_DIR, num_frames=16)