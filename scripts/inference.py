import torch
import cv2
import numpy as np
from pathlib import Path
from train_video_classifier import FrozenVideoClassifier

def extract_frames_inference(video_path, num_frames=16, target_size=(112, 112)):
    """Extract frames from a single video for inference"""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        raise ValueError(f"Could not read video: {video_path}")
    
    # Sample frames uniformly
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if ret:
            frame = cv2.resize(frame, target_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    
    cap.release()
    
    # Convert to tensor
    video_tensor = np.stack(frames)
    video_tensor = torch.from_numpy(video_tensor).permute(3, 0, 1, 2)
    video_tensor = video_tensor.float() / 255.0
    
    # Rearrange to (T, C, H, W) and normalize
    video_tensor = video_tensor.permute(1, 0, 2, 3)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    video_tensor = (video_tensor - mean) / std
    
    return video_tensor.unsqueeze(0)  # Add batch dimension

def predict_video_emotion(video_path, model_path='video_classifier.pth', device='cuda'):
    """
    Predict emotion for a single video
    
    Args:
        video_path: Path to video file
        model_path: Path to trained model
        device: 'cuda' or 'cpu'
    
    Returns:
        Dictionary with prediction results
    """
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    metadata = checkpoint['metadata']
    
    # Create model
    model = FrozenVideoClassifier(num_classes=metadata['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Extract frames
    print(f"Processing video: {video_path}")
    video_tensor = extract_frames_inference(video_path)
    video_tensor = video_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(video_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = outputs.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    # Get class name
    emotion = metadata['classes'][predicted_class]
    
    # Get top 3 predictions
    top3_prob, top3_idx = torch.topk(probabilities[0], k=min(3, len(metadata['classes'])))
    top3_emotions = [(metadata['classes'][idx.item()], prob.item()) 
                     for idx, prob in zip(top3_idx, top3_prob)]
    
    result = {
        'predicted_emotion': emotion,
        'confidence': confidence,
        'top3_predictions': top3_emotions,
        'all_probabilities': {metadata['classes'][i]: probabilities[0, i].item() 
                             for i in range(len(metadata['classes']))}
    }
    
    return result

def batch_predict(video_folder, model_path='video_classifier.pth', output_file='predictions.txt'):
    """Predict emotions for all videos in a folder"""
    video_folder = Path(video_folder)
    video_files = list(video_folder.glob("*.mp4")) + list(video_folder.glob("*.avi"))
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Found {len(video_files)} videos\n")
    
    results = []
    
    for video_file in video_files:
        try:
            result = predict_video_emotion(video_file, model_path, device)
            
            print(f"\n{'='*50}")
            print(f"Video: {video_file.name}")
            print(f"Predicted Emotion: {result['predicted_emotion']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"\nTop 3 Predictions:")
            for i, (emotion, prob) in enumerate(result['top3_predictions'], 1):
                print(f"  {i}. {emotion}: {prob:.2%}")
            
            results.append({
                'video': video_file.name,
                'prediction': result['predicted_emotion'],
                'confidence': result['confidence']
            })
            
        except Exception as e:
            print(f"\n❌ Error processing {video_file.name}: {e}")
    
    # Save results
    with open(output_file, 'w') as f:
        f.write("Video Emotion Classification Results\n")
        f.write("="*50 + "\n\n")
        for r in results:
            f.write(f"{r['video']}\t{r['prediction']}\t{r['confidence']:.2%}\n")
    
    print(f"\n✅ Results saved to {output_file}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Single video: python inference.py path/to/video.mp4")
        print("  Batch: python inference.py path/to/video/folder/")
        sys.exit(1)
    
    input_path = Path(sys.argv[1])
    
    if input_path.is_file():
        # Single video prediction
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        result = predict_video_emotion(input_path, device=device)
        
        print(f"\n{'='*50}")
        print(f"Video: {input_path.name}")
        print(f"Predicted Emotion: {result['predicted_emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nTop 3 Predictions:")
        for i, (emotion, prob) in enumerate(result['top3_predictions'], 1):
            print(f"  {i}. {emotion}: {prob:.2%}")
        print(f"{'='*50}\n")
    
    elif input_path.is_dir():
        # Batch prediction
        batch_predict(input_path)
    
    else:
        print(f"Error: {input_path} is not a valid file or directory")