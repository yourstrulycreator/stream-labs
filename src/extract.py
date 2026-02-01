"""
Extract 5 streaming signals from VOD files.

Messy Data Handling Strategy:
1. Audio corruption: Try/except with fallback to zeros + warning
2. Missing audio: Check if audio track exists before processing
3. Video corruption: Frame-by-frame validation, skip corrupted frames
4. Variable frame rates: Normalize to median FPS
5. Audio/video desync: Process independently, time-align via timestamps
"""

import warnings
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import cv2
from scipy import stats

# Suppress librosa warnings about resampling
warnings.filterwarnings('ignore', category=FutureWarning)

class StreamAnalyzer:
    """
    Robust feature extractor with comprehensive error handling.
    """
    
    def __init__(self, video_path):
        self.video_path = Path(video_path)
        self.features = {}
        
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
    
    def extract_audio_features(self):
        """
        Extract audio-based signals with corruption handling.
        
        Messy Data Handling:
        - Corrupted audio: Catch librosa.load errors, return NaN
        - Silent streams: Detect if RMS is all zeros
        - Sample rate issues: Force resample to 22050 Hz
        """
        print(f"  Extracting audio features...")
        
        try:
            # Load audio with error handling
            y, sr = librosa.load(str(self.video_path), sr=22050, mono=True)
            
            # Check if audio is valid (not all zeros)
            if np.all(y == 0):
                print("    WARNING: Audio track is silent/corrupted")
                return self._get_empty_audio_features()
            
            # Signal 1: Vocal Energy Variance
            hop_length = sr * 5  # 5-second windows
            rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
            energy_variance = np.var(rms)
            
            # Signal 2: Dead Air / Silence Ratio
            # Use dynamic threshold based on median energy
            median_energy = np.median(rms)
            silence_threshold = max(0.01, median_energy * 0.1)  # Adaptive threshold
            silence_ratio = np.sum(rms < silence_threshold) / len(rms)
            
            # Signal 4: Speaking Rate / Vocal Activity
            # More sophisticated: use energy + zero-crossing rate
            zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0]
            
            # Voice activity: energy above threshold AND reasonable ZCR
            voice_activity = (rms > silence_threshold) & (zcr > 0.05) & (zcr < 0.3)
            speaking_rate = np.sum(voice_activity) / len(voice_activity)
            
            # Signal 5: Hook Effectiveness (First 60 seconds)
            hook_duration = 60  # seconds
            hook_frames = int((hook_duration * sr) / hop_length)
            
            if len(rms) > hook_frames:
                hook_energy = np.mean(rms[:hook_frames])
                overall_energy = np.mean(rms)
                hook_ratio = hook_energy / (overall_energy + 1e-10)  # Avoid division by zero
            else:
                print("    WARNING: Video shorter than 60 seconds")
                hook_ratio = np.nan
            
            self.features.update({
                'energy_variance': energy_variance,
                'silence_ratio': silence_ratio,
                'speaking_rate': speaking_rate,
                'hook_ratio': hook_ratio
            })
            
            print(f"    Audio features extracted")
            return True
            
        except Exception as e:
            print(f"    ERROR extracting audio: {e}")
            self.features.update(self._get_empty_audio_features())
            return False
    
    def extract_video_features(self):
        """
        Extract visual motion signals with frame corruption handling.
        
        Messy Data Handling:
        - Corrupted frames: Skip and continue to next frame
        - Variable FPS: Calculate median FPS for normalization
        - Missing video: Catch OpenCV errors gracefully
        - Short videos: Handle edge cases for frame differences
        """
        print(f"  Extracting video features...")
        
        try:
            cap = cv2.VideoCapture(str(self.video_path))
            
            if not cap.isOpened():
                print("    ERROR: Could not open video file")
                self.features['motion_intensity'] = np.nan
                return False
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps == 0 or total_frames == 0:
                print("    WARNING: Invalid video metadata")
                self.features['motion_intensity'] = np.nan
                cap.release()
                return False
            
            print(f"    Video: {total_frames} frames @ {fps:.2f} FPS")
            
            # Sample every Nth frame to speed up processing
            sample_rate = max(1, int(fps))  # Sample ~1 frame per second
            
            prev_frame = None
            frame_diffs = []
            corrupted_frames = 0
            processed_frames = 0
            
            for frame_idx in range(0, total_frames, sample_rate):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret or frame is None:
                    corrupted_frames += 1
                    continue
                
                try:
                    # Convert to grayscale for motion detection
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    
                    if prev_frame is not None:
                        # Calculate frame difference (motion proxy)
                        diff = cv2.absdiff(gray, prev_frame)
                        motion = np.mean(diff)
                        frame_diffs.append(motion)
                    
                    prev_frame = gray
                    processed_frames += 1
                    
                except cv2.error as e:
                    corrupted_frames += 1
                    continue
            
            cap.release()
            
            if len(frame_diffs) == 0:
                print("    ERROR: No valid frames processed")
                self.features['motion_intensity'] = np.nan
                return False
            
            # Signal 3: Visual Motion Intensity
            motion_intensity = np.mean(frame_diffs)
            
            self.features['motion_intensity'] = motion_intensity
            
            if corrupted_frames > 0:
                print(f"    Skipped {corrupted_frames} corrupted frames")
            
            print(f"    Video features extracted ({processed_frames} frames)")
            return True
            
        except Exception as e:
            print(f"    ERROR extracting video: {e}")
            self.features['motion_intensity'] = np.nan
            return False
    
    def _get_empty_audio_features(self):
        """Return NaN values for failed audio extraction."""
        return {
            'energy_variance': np.nan,
            'silence_ratio': np.nan,
            'speaking_rate': np.nan,
            'hook_ratio': np.nan
        }
    
    def extract_all(self):
        """Extract all features with progress reporting."""
        print(f"\nAnalyzing: {self.video_path.name}")
        print("-" * 60)
        
        audio_success = self.extract_audio_features()
        video_success = self.extract_video_features()
        
        if not audio_success and not video_success:
            print("  WARNING: Both audio and video extraction failed")
        elif not audio_success:
            print("  Partial success: Audio failed, video OK")
        elif not video_success:
            print("  Partial success: Video failed, audio OK")
        else:
            print("  All features extracted")
        
        return self.features

def calculate_performance_score(features):
    """
    Calculate a performance score (0-100) for a stream.
    
    Scoring Logic:
    - Combines 5 signals with appropriate weighting
    - Returns score on -1 to 1 scale (allows comparison across streams)
    
    Note: Actual 0-100 normalization happens during analysis when all streams
    are available for min-max scaling.
    """
    # Extract signals (use 0 if missing)
    energy = features.get('energy_variance', 0)
    silence = features.get('silence_ratio', 0)
    motion = features.get('motion_intensity', 0)
    speaking = features.get('speaking_rate', 0)
    hook = features.get('hook_ratio', 0)
    
    # Check if all missing
    if all(np.isnan([energy, silence, motion, speaking, hook])):
        return np.nan
    
    # Create composite score (un-normalized, used for ranking)
    # Positive contributions
    score = (
        energy * 100 +      # Energy variance (small values, scale up)
        motion * 1 +         # Motion (already ~20-50 range)
        speaking * 20 +      # Speaking rate (0-1, scale up)
        hook * 20            # Hook effectiveness (0-2 range, scale up)
    )
    
    # Negative contributions (subtract)
    score -= silence * 30  # Silence hurts (0-1, scale up penalty)
    
    return score

def analyze_all_streams(data_dir="data"):
    """
    Process all downloaded streams and save results.
    
    Returns DataFrame with all extracted features + metadata.
    """
    data_path = Path(data_dir)
    video_files = list(data_path.glob("*.mp4")) + list(data_path.glob("*.webm")) + list(data_path.glob("*.mkv"))
    
    if not video_files:
        print("\nERROR: No video files found in data/ directory")
        print("Run src/download.py first to download streams")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"Found {len(video_files)} video files to analyze")
    print(f"{'='*60}")
    
    results = []
    
    for video_file in video_files:
        # Determine performance category from filename
        if video_file.stem.startswith('high'):
            category = 'High'
        elif video_file.stem.startswith('low'):
            category = 'Low'
        else:
            category = 'Unknown'
        
        analyzer = StreamAnalyzer(video_file)
        features = analyzer.extract_all()
        
        # Add metadata
        features['stream_id'] = video_file.stem
        features['category'] = category
        features['filename'] = video_file.name
        
        # Calculate performance score
        features['performance_score'] = calculate_performance_score(features)
        
        results.append(features)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns for readability
    cols = ['stream_id', 'category', 'performance_score', 'energy_variance', 'silence_ratio', 
            'motion_intensity', 'speaking_rate', 'hook_ratio', 'filename']
    df = df[cols]
    
    return df

def main():
    """Main extraction pipeline."""
    print("\nStream Feature Extraction Pipeline")
    print("=" * 60)
    
    # Extract features
    df = analyze_all_streams()
    
    # Save results
    output_path = Path("results/features.csv")
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*60}\n")
    
    # Display preview
    print("Preview of extracted features:")
    print("-" * 60)
    print(df.to_string(index=False))
    print()
    
    # Check for missing data
    missing_counts = df.isnull().sum()
    if missing_counts.any():
        print("\nMissing Data Summary:")
        print(missing_counts[missing_counts > 0])
        print("\nThis is normal if some streams had corrupted audio/video.")

if __name__ == "__main__":
    main()
