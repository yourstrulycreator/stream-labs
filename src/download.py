"""
Download stream VODs using yt-dlp with error handling for network issues.
"""

import subprocess
import sys
from pathlib import Path

# Stream URLs - replace these with your 4 selected streams
STREAMS = {
    "high_1": {
        "url": "https://www.youtube.com/watch?v=hlWcaNY1TWE",
        "label": "Druski and BenDadon Cop Stream"
    },
    "high_2": {
        "url": "https://www.youtube.com/watch?v=fr_Wl0UJSFs", 
        "label": "Rakai and Tota Play Football with Cristiano Jr"
    },
    "low_1": {
        "url": "https://www.youtube.com/watch?v=HTxBKt8TAXA",
        "label": "Enzo Meets Peller In Nigeria"
    },
    "low_2": {
        "url": "https://www.youtube.com/watch?v=mm8UmYKlI74",
        "label": "We Paid People To Laugh At Our Baad Jokes"
    }
}

def download_stream(stream_id, url, output_dir="data"):
    """
    Download stream with robust error handling.
    
    Data Messiness Handling:
    1. Network interruptions: --retries 10 for automatic retry
    2. Partial downloads: --continue to resume interrupted downloads
    3. Format unavailability: Fallback strategy from 360p -> 480p -> worst
    4. Missing segments: --ignore-errors to skip corrupted parts
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Download parameters optimized for reliability over quality
    cmd = [
        "yt-dlp",
        "--format", "worst[height>=360]/worst",  # Prefer 360p, fallback to worst available
        "--output", f"{output_dir}/{stream_id}.%(ext)s",
        "--retries", "10",  # Retry failed downloads
        "--fragment-retries", "10",  # Retry failed fragments
        "--continue",  # Resume partial downloads
        "--ignore-errors",  # Skip corrupted segments
        "--no-playlist",  # Only download single video
        "--extractor-args", "youtube:player_client=android",  # Bypass bot detection
        "--download-sections", "*0:00-15:00",  # First 15 minutes only
        url
    ]
    
    print(f"\n{'='*60}")
    print(f"Downloading: {STREAMS[stream_id]['label']}")
    print(f"Stream ID: {stream_id}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✓ Successfully downloaded {stream_id}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to download {stream_id}")
        print(f"Error: {e.stderr}")
        return False
    except FileNotFoundError:
        print("ERROR: yt-dlp not found. Install with: pip install yt-dlp")
        sys.exit(1)

def main():
    """Download all configured streams."""
    print("\nStream Download Manager")
    print("=" * 60)
    
    # Check if URLs have been configured
    if "YOUR_HIGH_PERFORMING" in STREAMS["high_1"]["url"]:
        print("\n  WARNING: Please update STREAMS dictionary with your video URLs")
        print("Edit src/download.py and replace placeholder URLs\n")
        return
    
    successful = 0
    failed = 0
    
    for stream_id in STREAMS.keys():
        if download_stream(stream_id, STREAMS[stream_id]["url"]):
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"Download Summary: {successful} successful, {failed} failed")
    print(f"{'='*60}\n")
    
    if failed > 0:
        print("⚠️  Some downloads failed. Check errors above.")
        print("You can re-run this script to retry failed downloads.")

if __name__ == "__main__":
    main()
