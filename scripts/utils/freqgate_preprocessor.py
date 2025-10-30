"""
FreqGate: Frequency-Domain Preprocessing for Underwater Images
Applies adaptive high-pass filtering to suppress haze
"""

import numpy as np

class FreqGatePreprocessor:
    """
    Frequency-aware preprocessing for underwater images
    Suppresses low-frequency haze via FFT filtering
    """
    def __init__(self, alpha=0.2, beta=0.8, sigma=30):
        """
        Args:
            alpha: Low-frequency weight (haze suppression)
            beta: High-frequency weight (edge enhancement)
            sigma: Gaussian filter radius
        """
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
    
    def process_channel(self, channel):
        """Process single channel with FFT"""
        # FFT
        fft = np.fft.fft2(channel)
        fft_shift = np.fft.fftshift(fft)
        
        # Create frequency weight map
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        
        y, x = np.ogrid[:rows, :cols]
        dist = np.sqrt((x - ccol)**2 + (y - crow)**2)
        
        # Gaussian high-pass filter
        max_dist = np.sqrt(crow**2 + ccol**2)
        normalized_dist = dist / max_dist
        
        # Adaptive frequency weighting
        freq_weight = self.alpha + self.beta * (
            1 - np.exp(-(normalized_dist**2) / (2 * (self.sigma/100)**2))
        )
        
        # Apply filter
        fft_filtered = fft_shift * freq_weight
        
        # Inverse FFT
        fft_ishift = np.fft.ifftshift(fft_filtered)
        enhanced = np.fft.ifft2(fft_ishift)
        enhanced = np.abs(enhanced).astype(np.float32)
        
        return enhanced
    
    def __call__(self, image):
        """
        Apply FreqGate to RGB image
        
        Args:
            image: numpy array [H, W, 3], uint8
        Returns:
            enhanced: numpy array [H, W, 3], uint8
        """
        img_float = image.astype(np.float32) / 255.0
        
        enhanced_channels = []
        for c in range(3):
            enhanced_channels.append(self.process_channel(img_float[:, :, c]))
        
        enhanced = np.stack(enhanced_channels, axis=-1)
        enhanced = np.clip(enhanced, 0, 1)
        enhanced = (enhanced * 255).astype(np.uint8)
        
        return enhanced
