#!/usr/bin/env python3
"""
CPU-only underwater image enhancement.
Clean implementation without GPU dependencies for maximum compatibility.
"""

import cv2
import numpy as np
import time
import sys
import os

class UnderwaterEnhancerCPU:
    """CPU-only underwater image enhancement."""
    
    # Enhancement modes
    MODE_FULL = 'full'              # Original: red correction + 2%/98% contrast stretch
    MODE_RED_ONLY = 'red_only'      # Red channel correction only (no contrast stretch)
    MODE_GENTLE = 'gentle'          # Red correction + gentle stretch (0.5%/99.5% percentiles)
    
    def __init__(self, mode='full'):
        self.frame_times = []
        self.mode = mode
        
    def enhance_frame(self, frame):
        """Apply underwater enhancement algorithms to a single frame.
        
        Enhancement mode controls which processing steps are applied:
          - 'full': Red correction + aggressive contrast stretch (2%/98%)
          - 'red_only': Red correction only (no contrast stretch)
          - 'gentle': Red correction + gentle contrast stretch (0.5%/99.5%)
        """
        start_time = time.perf_counter()
        
        # Convert to float for processing
        frame_float = frame.astype(np.float32)
        
        # Split channels (BGR format)
        blue = frame_float[:, :, 0]
        green = frame_float[:, :, 1] 
        red = frame_float[:, :, 2]
        
        # Red channel correction (applied in all modes)
        red_mean = np.mean(red)
        green_mean = np.mean(green)
        mean_diff = (green_mean - red_mean) / 255.0
        
        if mean_diff > 0:
            # Apply red correction: red = red + (mean_g - mean_r) * (1 - red/255) * (green/255)
            red_norm = red / 255.0
            green_norm = green / 255.0
            correction = mean_diff * (1.0 - red_norm) * green_norm
            red = red + correction * 255.0
            red = np.clip(red, 0, 255)
        
        # Contrast stretching (mode-dependent)
        if self.mode == self.MODE_RED_ONLY:
            # No contrast stretch - just use corrected channels as-is
            enhanced_blue = blue
            enhanced_green = green
            enhanced_red = red
        elif self.mode == self.MODE_GENTLE:
            # Gentle contrast stretch with 0.5%/99.5% percentiles
            enhanced_blue = self._contrast_stretch(blue, low_pct=0.005, high_pct=0.995)
            enhanced_green = self._contrast_stretch(green, low_pct=0.005, high_pct=0.995)
            enhanced_red = self._contrast_stretch(red, low_pct=0.005, high_pct=0.995)
        else:
            # Full contrast stretching (original 2%/98%)
            enhanced_blue = self._contrast_stretch(blue)
            enhanced_green = self._contrast_stretch(green)
            enhanced_red = self._contrast_stretch(red)
        
        # Merge channels back
        result = np.stack([enhanced_blue, enhanced_green, enhanced_red], axis=2)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        # Record performance
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        self.frame_times.append(duration_ms)
        
        return result
    
    def _contrast_stretch(self, channel, low_pct=0.02, high_pct=0.98):
        """Apply contrast stretching using percentile-based thresholds.
        
        Args:
            channel: Single channel image as float array
            low_pct: Lower percentile for clipping (default 0.02 = 2%)
            high_pct: Upper percentile for clipping (default 0.98 = 98%)
        """
        # Calculate histogram
        channel_uint8 = np.clip(channel, 0, 255).astype(np.uint8)
        hist = cv2.calcHist([channel_uint8], [0], None, [256], [0, 256])
        
        # Calculate percentiles
        total_pixels = channel.shape[0] * channel.shape[1]
        low_count = int(low_pct * total_pixels)
        high_count = int(high_pct * total_pixels)
        
        # Find thresholds
        cumulative = 0
        low_thresh = 0
        for i in range(256):
            cumulative += hist[i]
            if cumulative >= low_count:
                low_thresh = i
                break
        
        cumulative = 0
        high_thresh = 255
        for i in range(256):
            cumulative += hist[i]
            if cumulative >= high_count:
                high_thresh = i
                break
        
        # Apply stretching
        if high_thresh > low_thresh:
            stretched = (channel - low_thresh) * 255.0 / (high_thresh - low_thresh)
            return np.clip(stretched, 0, 255)
        
        return channel
    
    def print_performance_stats(self):
        """Print performance statistics."""
        if not self.frame_times:
            return
        
        avg_time = sum(self.frame_times) / len(self.frame_times)
        min_time = min(self.frame_times)
        max_time = max(self.frame_times)
        avg_fps = 1000.0 / avg_time if avg_time > 0 else 0
        
        print(f"\n=== CPU Performance Statistics ===")
        print(f"Frames processed: {len(self.frame_times)}")
        print(f"Average time per frame: {avg_time:.2f} ms")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Min frame time: {min_time:.2f} ms (Max FPS: {1000.0/min_time:.2f})")
        print(f"Max frame time: {max_time:.2f} ms (Min FPS: {1000.0/max_time:.2f})")


def process_image(input_path, output_path):
    """Process a single image."""
    enhancer = UnderwaterEnhancerCPU()
    
    # Load image
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"Could not load image: {input_path}")
    
    print(f"Processing image: {input_path} ({image.shape[1]}x{image.shape[0]})")
    
    # Process with CPU
    enhanced = enhancer.enhance_frame(image)
    
    # Save result
    if not cv2.imwrite(output_path, enhanced):
        raise ValueError(f"Could not save enhanced image to: {output_path}")
    
    print(f"Enhanced image saved to: {output_path}")
    enhancer.print_performance_stats()


def process_video(input_path, output_path):
    """Process a video."""
    enhancer = UnderwaterEnhancerCPU()
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {input_path}")
    print(f"Resolution: {width}x{height}")
    print(f"Total frames: {total_frames}")
    print(f"Original FPS: {fps}")
    
    # Set up video writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise ValueError(f"Could not open video writer for: {output_path}")
    
    frame_count = 0
    start_time = time.time()
    
    print("Starting CPU processing...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame with CPU
            enhanced = enhancer.enhance_frame(frame)
            writer.write(enhanced)
            
            frame_count += 1
            
            # Progress reporting
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                print(f"Processed {frame_count}/{total_frames} frames (Current FPS: {current_fps:.2f})")
    
    finally:
        # Cleanup
        cap.release()
        writer.release()
    
    # Final statistics
    total_time = time.time() - start_time
    avg_fps = frame_count / total_time
    
    print(f"\nVideo processing completed!")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Enhanced video saved to: {output_path}")
    
    enhancer.print_performance_stats()


def main():
    """Main entry point for CPU underwater enhancement."""
    if len(sys.argv) != 3:
        print("Usage: python underwater_enhance_cpu.py <input_path> <output_path>")
        print("CPU-only underwater image enhancement")
        print("Compatible with any system - no GPU required")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    if not os.path.exists(input_path):
        print(f"Error: Input file does not exist: {input_path}")
        sys.exit(1)
    
    # Determine file type
    ext = os.path.splitext(input_path)[1].lower()
    
    try:
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            process_image(input_path, output_path)
        else:
            process_video(input_path, output_path)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 