#!/usr/bin/env python3
"""
Organize Brawl Stars videos - Custom script for your exact CSV format
Matches using 'id' or 'local_media_path' column to video filenames
"""

import pandas as pd
from pathlib import Path
import shutil

def clean_emotion(sentiment):
    """
    Map post_sentiment values to standard emotion folders
    
    Your CSV has: Joy, Anger, Sadness, Fear, Surprise, Disgust, Neutral, etc.
    We'll map them to simpler categories
    """
    sentiment = str(sentiment).lower().strip()
    
    # Define your emotion mapping
    emotion_map = {
        # Positive emotions
        'joy': 'joy',
        'happy': 'joy',
        'excitement': 'joy',
        'amusement': 'joy',
        'love': 'joy',
        
        # Negative emotions
        'anger': 'anger',
        'angry': 'anger',
        'rage': 'anger',
        'frustration': 'anger',
        
        'sadness': 'sadness',
        'sad': 'sadness',
        'disappointment': 'sadness',
        
        'fear': 'fear',
        'scared': 'fear',
        'anxiety': 'fear',
        
        'disgust': 'disgust',
        
        # Neutral/Other
        'surprise': 'surprise',
        'surprised': 'surprise',
        
        'neutral': 'neutral',
        'calm': 'neutral',
    }
    
    # Check if sentiment matches any key
    for key, mapped_emotion in emotion_map.items():
        if key in sentiment:
            return mapped_emotion
    
    # Default to original if no mapping found
    return sentiment if sentiment else 'unknown'

def organize_videos_simple(csv_path, videos_folder, output_folder='organized_videos'):
    """
    Super simple organizer for your exact CSV format
    """
    print("="*70)
    print("🎮 BRAWL STARS VIDEO ORGANIZER")
    print("="*70)
    
    # Load CSV
    print(f"\n📄 Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"   ✅ Loaded {len(df)} rows")
    
    # Verify required columns exist
    print(f"\n🔍 Checking CSV structure...")
    
    required_cols = ['id', 'post_sentiment']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"   ❌ Missing columns: {missing_cols}")
        print(f"   Available columns: {list(df.columns)}")
        return 0, 0, {}
    
    print(f"   ✅ Found 'id' column")
    print(f"   ✅ Found 'post_sentiment' column")
    
    # Check if local_media_path exists (bonus!)
    has_media_path = 'local_media_path' in df.columns
    if has_media_path:
        print(f"   ✅ Found 'local_media_path' column (bonus!)")
    
    # Load video files
    print(f"\n📂 Scanning videos folder: {videos_folder}")
    videos_folder = Path(videos_folder)
    video_files = list(videos_folder.glob("*.mp4")) + list(videos_folder.glob("*.avi"))
    print(f"   ✅ Found {len(video_files)} video files")
    
    # Create video mapping: filename_without_extension -> full_path
    video_map = {}
    for video_path in video_files:
        # Get filename without extension (e.g., "1ohrrt1" from "1ohrrt1.mp4")
        video_id = video_path.stem
        video_map[video_id] = video_path
    
    print(f"   ✅ Indexed {len(video_map)} videos")
    print(f"   Sample IDs: {list(video_map.keys())[:5]}")
    
    # Create output folder
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True, parents=True)
    
    # Organize videos
    print(f"\n📦 Organizing videos by emotion...")
    
    matched = 0
    unmatched = 0
    emotion_counts = {}
    unmatched_ids = []
    
    for idx, row in df.iterrows():
        # Get post ID from 'id' column
        post_id = str(row['id']).strip()
        
        # Get emotion from 'post_sentiment' column
        raw_emotion = row['post_sentiment']
        emotion = clean_emotion(raw_emotion)
        
        # Try to find matching video
        if post_id in video_map:
            video_path = video_map[post_id]
            
            # Create emotion folder
            emotion_folder = output_folder / emotion
            emotion_folder.mkdir(exist_ok=True)
            
            # Copy video to emotion folder
            dest_path = emotion_folder / video_path.name
            
            if not dest_path.exists():
                shutil.copy2(video_path, dest_path)
                matched += 1
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
                
                # Progress indicator
                if matched % 50 == 0:
                    print(f"   Progress: {matched} videos organized...")
        else:
            unmatched += 1
            if len(unmatched_ids) < 10:
                unmatched_ids.append(post_id)
    
    # Print results
    print(f"\n" + "="*70)
    print("✅ RESULTS")
    print("="*70)
    
    print(f"\n✅ Successfully organized: {matched} videos")
    print(f"❌ Could not match: {unmatched} videos")
    
    if matched > 0:
        print(f"\n📊 Emotion distribution:")
        for emotion, count in sorted(emotion_counts.items(), key=lambda x: -x[1]):
            print(f"   {emotion:15s}: {count:3d} videos")
        
        print(f"\n📁 Organized videos saved to: {output_folder.absolute()}")
        
        print(f"\n📂 Folder structure:")
        for emotion_dir in sorted(output_folder.iterdir()):
            if emotion_dir.is_dir():
                vid_count = len(list(emotion_dir.glob("*.mp4"))) + len(list(emotion_dir.glob("*.avi")))
                print(f"   {emotion_dir.name}/ ({vid_count} videos)")
    
    if unmatched > 0 and unmatched_ids:
        print(f"\n⚠️  Sample unmatched post IDs (first 10):")
        for post_id in unmatched_ids:
            exists_in_videos = "✓" if post_id in video_map else "✗"
            print(f"   {post_id} - In videos folder: {exists_in_videos}")
        
        if unmatched < matched:
            print(f"\n💡 Note: {matched} matched videos is enough for training!")
            print(f"   You can proceed even with {unmatched} unmatched videos.")
    
    print("\n" + "="*70)
    
    if matched > 0:
        print("\n🎉 SUCCESS! Videos are organized!")
        print(f"\n📝 Next steps:")
        print(f"   1. Check folder: {output_folder.absolute()}")
        print(f"   2. Edit prepare_data.py line 113:")
        print(f"      VIDEO_DIR = '{output_folder.absolute()}'")
        print(f"   3. Run: python prepare_data.py")
        print(f"   4. Run: python train_video_classifier.py")
        print(f"\n🚀 You're ready to train!")
    elif matched == 0:
        print("\n❌ No videos matched!")
        print("\n🔍 Debug info:")
        print(f"   CSV has {len(df)} rows")
        print(f"   Videos folder has {len(video_files)} files")
        print(f"   Sample CSV IDs: {df['id'].head().tolist()}")
        print(f"   Sample video IDs: {list(video_map.keys())[:5]}")
        print(f"\n💡 Check if CSV and videos are from the same dataset!")
    
    print("\n" + "="*70)
    
    return matched, unmatched, emotion_counts

if __name__ == "__main__":
    import sys
    
    print("\n🎮 BRAWL STARS VIDEO ORGANIZER")
    print("   Custom script for your CSV format (id + post_sentiment)\n")
    
    # Get paths
    if len(sys.argv) >= 3:
        csv_path = sys.argv[1]
        videos_folder = sys.argv[2]
    else:
        csv_path = input("📄 Path to CSV file: ").strip()
        videos_folder = input("📂 Path to videos folder: ").strip()
    
    # Validate
    csv_path = Path(csv_path)
    videos_folder = Path(videos_folder)
    
    if not csv_path.exists():
        print(f"\n❌ CSV not found: {csv_path}")
        sys.exit(1)
    
    if not videos_folder.exists():
        print(f"\n❌ Videos folder not found: {videos_folder}")
        sys.exit(1)
    
    # Run
    try:
        matched, unmatched, emotion_counts = organize_videos_simple(csv_path, videos_folder)
        
        if matched > 150:
            print("\n🎉 EXCELLENT! You have enough videos to train a good model!")
        elif matched > 100:
            print("\n👍 GOOD! You have enough videos to train a decent model!")
        elif matched > 50:
            print("\n⚠️  You can train with this, but results might be limited")
        elif matched == 0:
            print("\n❌ Something went wrong - no videos matched")
            print("   Please check that CSV and videos are from same source")
    
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()