"""Augmentation configuration management."""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Callable


@dataclass
class AugmentationConfig:
    """Configuration for augmentation parameters."""
    
    # Geometric augmentations
    horizontal_flip: bool = False
    horizontal_flip_prob: float = 0.5
    
    vertical_flip: bool = False
    vertical_flip_prob: float = 0.5
    
    rotate: bool = False
    rotate_prob: float = 0.5
    rotate_limit: int = 45
    
    rotate90: bool = False
    rotate90_prob: float = 0.5
    
    transpose: bool = False
    transpose_prob: float = 0.5
    
    elastic: bool = False
    elastic_prob: float = 0.5
    elastic_alpha: int = 100
    elastic_sigma: int = 5
    
    grid_distortion: bool = False
    grid_distortion_prob: float = 0.5
    
    optical_distortion: bool = False
    optical_distortion_prob: float = 0.5
    
    random_crop: bool = False
    random_crop_prob: float = 0.5
    crop_height: int = 400
    crop_width: int = 400
    
    resize: bool = False
    resize_height: int = 640
    resize_width: int = 640
    
    scale: bool = False
    scale_prob: float = 0.5
    scale_limit: float = 0.2
    
    translate: bool = False
    translate_prob: float = 0.5
    translate_x: float = 0.1
    translate_y: float = 0.1
    
    shear: bool = False
    shear_prob: float = 0.5
    shear_x: int = 10
    shear_y: int = 10
    
    perspective: bool = False
    perspective_prob: float = 0.5
    perspective_scale: float = 0.05
    
    # Color augmentations
    brightness: bool = False
    brightness_prob: float = 0.5
    brightness_limit: float = 0.2
    
    contrast: bool = False
    contrast_prob: float = 0.5
    contrast_limit: float = 0.2
    
    brightness_contrast: bool = False
    brightness_contrast_prob: float = 0.5
    
    hue: bool = False
    hue_prob: float = 0.5
    hue_shift: int = 20
    
    saturation: bool = False
    saturation_prob: float = 0.5
    saturation_shift: int = 30
    
    rgb_shift: bool = False
    rgb_shift_prob: float = 0.5
    rgb_r_shift: int = 20
    rgb_g_shift: int = 20
    rgb_b_shift: int = 20
    
    channel_shuffle: bool = False
    channel_shuffle_prob: float = 0.5
    
    channel_dropout: bool = False
    channel_dropout_prob: float = 0.5
    
    grayscale: bool = False
    grayscale_prob: float = 0.5
    
    invert: bool = False
    invert_prob: float = 0.5
    
    solarize: bool = False
    solarize_prob: float = 0.5
    
    equalize: bool = False
    equalize_prob: float = 0.5
    
    posterize: bool = False
    posterize_prob: float = 0.5
    posterize_bits: int = 4
    
    gaussian_blur: bool = False
    gaussian_blur_prob: float = 0.5
    blur_limit: int = 7
    
    motion_blur: bool = False
    motion_blur_prob: float = 0.5
    motion_blur_limit: int = 7
    
    median_blur: bool = False
    median_blur_prob: float = 0.5
    median_blur_limit: int = 5
    
    noise: bool = False
    noise_prob: float = 0.5
    noise_var_limit: tuple = (10.0, 50.0)
    
    iso_noise: bool = False
    iso_noise_prob: float = 0.5
    
    clahe: bool = False
    clahe_prob: float = 0.5
    clahe_clip_limit: float = 4.0
    
    sharpen: bool = False
    sharpen_prob: float = 0.5
    sharpen_alpha: float = 0.5
    sharpen_lightness: float = 0.5
    
    # Weather/Environmental
    rain: bool = False
    rain_prob: float = 0.5
    
    fog: bool = False
    fog_prob: float = 0.5
    
    sun_flare: bool = False
    sun_flare_prob: float = 0.5
    
    shadow: bool = False
    shadow_prob: float = 0.5
    
    # Advanced augmentations
    cutout: bool = False
    cutout_prob: float = 0.5
    cutout_holes: int = 8
    cutout_height: int = 20
    cutout_width: int = 20
    
    grid_dropout: bool = False
    grid_dropout_prob: float = 0.5
    
    mask_dropout: bool = False
    mask_dropout_prob: float = 0.5
    
    random_erasing: bool = False
    random_erasing_prob: float = 0.5
    erasing_scale: tuple = (0.02, 0.1)
    
    # Custom augmentations registry
    custom_augmentations: Dict[str, Callable] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {k: v for k, v in self.__dict__.items()}
    
    def get_custom_augmentation(self, name: str) -> Optional[Callable]:
        """Get custom augmentation by name."""
        return self.custom_augmentations.get(name)
    
    def register_custom_augmentation(self, name: str, transform: Callable) -> None:
        """Register custom augmentation transform."""
        self.custom_augmentations[name] = transform
    
    def get_active_augmentations(self) -> Dict[str, Dict[str, Any]]:
        """Get only active augmentations with their parameters."""
        active = {}
        
        # Geometric
        if self.horizontal_flip:
            active['HorizontalFlip'] = {'p': self.horizontal_flip_prob}
        if self.vertical_flip:
            active['VerticalFlip'] = {'p': self.vertical_flip_prob}
        if self.rotate:
            active['Rotate'] = {'limit': self.rotate_limit, 'p': self.rotate_prob}
        if self.rotate90:
            active['Rotate90'] = {'p': self.rotate90_prob}
        if self.transpose:
            active['Transpose'] = {'p': self.transpose_prob}
        if self.elastic:
            active['ElasticTransform'] = {
                'alpha': self.elastic_alpha,
                'sigma': self.elastic_sigma,
                'p': self.elastic_prob
            }
        if self.grid_distortion:
            active['GridDistortion'] = {'p': self.grid_distortion_prob}
        if self.optical_distortion:
            active['OpticalDistortion'] = {'p': self.optical_distortion_prob}
        if self.perspective:
            active['Perspective'] = {'scale': self.perspective_scale, 'p': self.perspective_prob}
        if self.shear:
            active['Affine'] = {
                'shear': {'x': (-self.shear_x, self.shear_x), 'y': (-self.shear_y, self.shear_y)},
                'p': self.shear_prob
            }
        if self.translate:
            active['ShiftScaleRotate'] = {
                'shift_limit_x': self.translate_x,
                'shift_limit_y': self.translate_y,
                'scale_limit': 0.0,
                'rotate_limit': 0,
                'p': self.translate_prob
            }
        if self.scale:
            active['RandomScale'] = {'scale_limit': self.scale_limit, 'p': self.scale_prob}
        if self.random_crop:
            active['RandomCrop'] = {
                'height': self.crop_height,
                'width': self.crop_width,
                'p': self.random_crop_prob
            }
        
        # Color
        if self.brightness:
            active['RandomBrightness'] = {'limit': self.brightness_limit, 'p': self.brightness_prob}
        if self.contrast:
            active['RandomContrast'] = {'limit': self.contrast_limit, 'p': self.contrast_prob}
        if self.brightness_contrast:
            active['RandomBrightnessContrast'] = {'p': self.brightness_contrast_prob}
        if self.hue:
            active['HueSaturationValue'] = {
                'hue_shift_limit': self.hue_shift,
                'sat_shift_limit': 0,
                'val_shift_limit': 0,
                'p': self.hue_prob
            }
        if self.saturation:
            active['HueSaturationValue'] = {
                'hue_shift_limit': 0,
                'sat_shift_limit': self.saturation_shift,
                'val_shift_limit': 0,
                'p': self.saturation_prob
            }
        if self.rgb_shift:
            active['RGBShift'] = {
                'r_shift_limit': self.rgb_r_shift,
                'g_shift_limit': self.rgb_g_shift,
                'b_shift_limit': self.rgb_b_shift,
                'p': self.rgb_shift_prob
            }
        if self.channel_shuffle:
            active['ChannelShuffle'] = {'p': self.channel_shuffle_prob}
        if self.channel_dropout:
            active['ChannelDropout'] = {'p': self.channel_dropout_prob}
        if self.grayscale:
            active['ToGray'] = {'p': self.grayscale_prob}
        if self.invert:
            active['InvertImg'] = {'p': self.invert_prob}
        if self.solarize:
            active['Solarize'] = {'p': self.solarize_prob}
        if self.equalize:
            active['Equalize'] = {'p': self.equalize_prob}
        if self.posterize:
            active['Posterize'] = {'num_bits': self.posterize_bits, 'p': self.posterize_prob}
        if self.gaussian_blur:
            active['GaussianBlur'] = {'blur_limit': self.blur_limit, 'p': self.gaussian_blur_prob}
        if self.motion_blur:
            active['MotionBlur'] = {'blur_limit': self.motion_blur_limit, 'p': self.motion_blur_prob}
        if self.median_blur:
            active['MedianBlur'] = {'blur_limit': self.median_blur_limit, 'p': self.median_blur_prob}
        if self.noise:
            active['GaussNoise'] = {'var_limit': self.noise_var_limit, 'p': self.noise_prob}
        if self.iso_noise:
            active['ISONoise'] = {'p': self.iso_noise_prob}
        if self.clahe:
            active['CLAHE'] = {'clip_limit': self.clahe_clip_limit, 'p': self.clahe_prob}
        if self.sharpen:
            active['Sharpen'] = {
                'alpha': (self.sharpen_alpha, self.sharpen_alpha),
                'lightness': (self.sharpen_lightness, self.sharpen_lightness),
                'p': self.sharpen_prob
            }
        
        # Environmental/Weather
        if self.rain:
            active['RandomRain'] = {'p': self.rain_prob}
        if self.fog:
            active['RandomFog'] = {'p': self.fog_prob}
        if self.sun_flare:
            active['RandomSunFlare'] = {'p': self.sun_flare_prob}
        if self.shadow:
            active['RandomShadow'] = {'p': self.shadow_prob}
        
        # Advanced
        if self.cutout:
            active['CoarseDropout'] = {
                'max_holes': self.cutout_holes,
                'max_height': self.cutout_height,
                'max_width': self.cutout_width,
                'p': self.cutout_prob
            }
        if self.grid_dropout:
            active['GridDropout'] = {'p': self.grid_dropout_prob}
        if self.mask_dropout:
            active['MaskDropout'] = {'p': self.mask_dropout_prob}
        if self.random_erasing:
            active['CoarseDropout'] = {
                'max_holes': 1,
                'max_height': int(640 * self.erasing_scale[1]),
                'max_width': int(640 * self.erasing_scale[1]),
                'min_height': int(640 * self.erasing_scale[0]),
                'min_width': int(640 * self.erasing_scale[0]),
                'p': self.random_erasing_prob
            }
        
        if self.resize:
            active['Resize'] = {
                'height': self.resize_height,
                'width': self.resize_width
            }
        
        return active
