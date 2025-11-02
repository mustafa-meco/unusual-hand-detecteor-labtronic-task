"""
Unit tests for preprocessing utilities.

Tests preprocessing functions including:
- Hand region cropping
- Resizing for low-resolution inputs  
- Blur detection
- CLAHE for lighting normalization
- Adaptive smoothing for low-res/noisy images (US2)
"""

import pytest
import numpy as np
import cv2

from src.utils.preprocessing import (
    crop_hand_region,
    resize_if_needed,
    detect_blur,
    apply_clahe,
    apply_gaussian_blur,
    apply_adaptive_smoothing,
    detect_extreme_lighting
)


class TestPreprocessing:
    """Test suite for preprocessing utilities."""
    
    def test_crop_hand_region_valid(self):
        """Test valid hand region cropping."""
        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:200, 150:250] = [255, 100, 50]  # Hand region
        
        # Crop region
        bbox = (150, 100, 100, 100)
        hand_crop = crop_hand_region(frame, bbox)
        
        # Verify crop
        assert hand_crop.shape == (100, 100, 3)
        assert np.all(hand_crop == [255, 100, 50])
    
    def test_crop_hand_region_out_of_bounds(self):
        """Test error on out-of-bounds bbox."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bbox = (600, 400, 100, 100)  # Exceeds frame bounds
        
        with pytest.raises(ValueError, match="out of frame bounds"):
            crop_hand_region(frame, bbox)
    
    def test_resize_if_needed_below_threshold(self):
        """Test upscaling for low-resolution hand crops."""
        # Create 25x25 hand crop (below 30px threshold)
        hand_crop = np.random.randint(0, 255, (25, 25, 3), dtype=np.uint8)
        
        resized, was_resized = resize_if_needed(hand_crop, min_size=30, upscale_threshold=30)
        
        # Should be upscaled
        assert was_resized is True
        # Min dimension should be at least 30px
        assert min(resized.shape[:2]) >= 30
        # Should preserve BGR channels
        assert resized.shape[2] == 3
    
    def test_resize_if_needed_above_threshold(self):
        """Test no resizing for sufficient resolution."""
        # Create 50x50 hand crop (above 30px threshold)
        hand_crop = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        resized, was_resized = resize_if_needed(hand_crop, min_size=30, upscale_threshold=30)
        
        # Should not be resized
        assert was_resized is False
        # Should return original
        assert np.array_equal(resized, hand_crop)
    
    def test_detect_blur_sharp_image(self):
        """Test blur detection on sharp image."""
        # Create sharp checkerboard pattern
        hand_crop = np.zeros((50, 50), dtype=np.uint8)
        hand_crop[::2, ::2] = 255
        hand_crop[1::2, 1::2] = 255
        
        blur_score = detect_blur(hand_crop)
        
        # Sharp image should have high blur score
        assert blur_score > 0.5
    
    def test_detect_blur_blurred_image(self):
        """Test blur detection on blurred image."""
        # Create sharp image then blur it
        hand_crop = np.zeros((50, 50), dtype=np.uint8)
        hand_crop[::2, ::2] = 255
        hand_crop[1::2, 1::2] = 255
        
        # Apply heavy blur
        blurred = cv2.GaussianBlur(hand_crop, (15, 15), 5.0)
        blur_score = detect_blur(blurred)
        
        # Blurred image should have low blur score
        assert blur_score < 0.3
    
    def test_apply_clahe(self):
        """Test CLAHE application."""
        # Create dark hand crop
        hand_crop = np.full((50, 50, 3), 30, dtype=np.uint8)
        
        enhanced = apply_clahe(hand_crop, clip_limit=2.0)
        
        # Enhanced image should have higher mean brightness
        assert enhanced.mean() > hand_crop.mean()
        # Should preserve shape
        assert enhanced.shape == hand_crop.shape
    
    def test_detect_extreme_lighting_dark(self):
        """Test dark lighting detection."""
        # Create dark hand crop
        hand_crop = np.full((50, 50, 3), 20, dtype=np.uint8)
        
        lighting = detect_extreme_lighting(hand_crop)
        
        assert lighting == "dark"
    
    def test_detect_extreme_lighting_bright(self):
        """Test bright lighting detection."""
        # Create bright hand crop
        hand_crop = np.full((50, 50, 3), 220, dtype=np.uint8)
        
        lighting = detect_extreme_lighting(hand_crop)
        
        assert lighting == "bright"
    
    def test_detect_extreme_lighting_normal(self):
        """Test normal lighting detection."""
        # Create normal hand crop
        hand_crop = np.full((50, 50, 3), 120, dtype=np.uint8)
        
        lighting = detect_extreme_lighting(hand_crop)
        
        assert lighting == "normal"
    
    # ===== US2: Low-Resolution Handling Tests =====
    
    def test_resize_low_res_25px(self):
        """Test bicubic upscaling for 25x25px hand (US2)."""
        # Create 25x25 low-res hand crop
        hand_crop = np.random.randint(0, 255, (25, 25, 3), dtype=np.uint8)
        
        resized, was_resized = resize_if_needed(hand_crop, min_size=30, upscale_threshold=30)
        
        # Should be upscaled
        assert was_resized is True
        # Should use bicubic interpolation (verified in implementation)
        # Min dimension should be at least 30px
        min_dim = min(resized.shape[:2])
        assert min_dim >= 30
        # Aspect ratio should be preserved
        orig_aspect = hand_crop.shape[0] / hand_crop.shape[1]
        new_aspect = resized.shape[0] / resized.shape[1]
        assert abs(orig_aspect - new_aspect) < 0.1
    
    def test_adaptive_smoothing_sharp_image(self):
        """Test adaptive smoothing applied to sharp/noisy image (US2)."""
        # Create sharp noisy image (high blur score)
        hand_crop = np.random.randint(100, 200, (30, 30, 3), dtype=np.uint8)
        hand_crop[::2, ::2] = 255  # Add high-frequency pattern
        
        smoothed, was_smoothed = apply_adaptive_smoothing(hand_crop, blur_threshold=0.5)
        
        # Sharp image should be smoothed
        assert was_smoothed is True
        # Smoothed image should be different from original
        assert not np.array_equal(smoothed, hand_crop)
    
    def test_adaptive_smoothing_blurred_image(self):
        """Test adaptive smoothing skipped for already blurred image (US2)."""
        # Create blurred image (low blur score)
        hand_crop = np.random.randint(0, 255, (30, 30, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(hand_crop, (15, 15), 5.0)
        
        result, was_smoothed = apply_adaptive_smoothing(blurred, blur_threshold=0.5)
        
        # Already blurred image should NOT be smoothed further
        assert was_smoothed is False
        # Result should be identical to input
        assert np.array_equal(result, blurred)
    
    def test_gaussian_blur_application(self):
        """Test Gaussian blur for noise reduction (US2)."""
        # Create noisy image
        hand_crop = np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
        
        blurred = apply_gaussian_blur(hand_crop, kernel_size=3)
        
        # Blurred image should be smoother (lower variance)
        orig_var = hand_crop.var()
        blur_var = blurred.var()
        assert blur_var < orig_var
        # Shape should be preserved
        assert blurred.shape == hand_crop.shape

