"""Build Albumentations pipelines from configuration."""
import albumentations as A
from typing import List, Optional
from .config import AugmentationConfig


class AugmentationBuilder:
    """Build Albumentations Compose from configuration."""
    
    def __init__(self, config: AugmentationConfig):
        """
        Initialize builder with configuration.
        
        Args:
            config: AugmentationConfig instance
        """
        self.config = config
    
    def build(self) -> A.Compose:
        """
        Build Albumentations Compose pipeline.
        
        Returns:
            Albumentations Compose object with configured transforms
        """
        transforms = self._build_transforms()
        
        return A.Compose(
            transforms,  # type: ignore
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3,
                min_area=0.0
            )
        )
    
    def _build_transforms(self) -> List[A.BasicTransform]:
        """
        Build list of transforms from configuration.
        
        Returns:
            List of Albumentations transforms
        """
        transforms = []
        
        # Geometric augmentations
        if self.config.horizontal_flip:
            transforms.append(A.HorizontalFlip(p=self.config.horizontal_flip_prob))
        if self.config.vertical_flip:
            transforms.append(A.VerticalFlip(p=self.config.vertical_flip_prob))
        if self.config.rotate:
            transforms.append(A.Rotate(limit=self.config.rotate_limit, p=self.config.rotate_prob))
        if self.config.rotate90:
            transforms.append(A.RandomRotate90(p=self.config.rotate90_prob))
        if self.config.transpose:
            transforms.append(A.Transpose(p=self.config.transpose_prob))
        if self.config.elastic:
            transforms.append(A.ElasticTransform(
                alpha=self.config.elastic_alpha,
                sigma=self.config.elastic_sigma,
                p=self.config.elastic_prob
            ))
        if self.config.grid_distortion:
            transforms.append(A.GridDistortion(p=self.config.grid_distortion_prob))
        if self.config.optical_distortion:
            transforms.append(A.OpticalDistortion(p=self.config.optical_distortion_prob))
        if self.config.perspective:
            transforms.append(A.Perspective(scale=self.config.perspective_scale, p=self.config.perspective_prob))
        if self.config.shear:
            transforms.append(A.Affine(
                shear={'x': (-self.config.shear_x, self.config.shear_x),
                       'y': (-self.config.shear_y, self.config.shear_y)},
                p=self.config.shear_prob
            ))
        if self.config.translate:
            transforms.append(A.ShiftScaleRotate(
                shift_limit_x=self.config.translate_x,
                shift_limit_y=self.config.translate_y,
                scale_limit=0.0,
                rotate_limit=0,
                p=self.config.translate_prob
            ))
        if self.config.scale:
            transforms.append(A.RandomScale(scale_limit=self.config.scale_limit, p=self.config.scale_prob))
        if self.config.random_crop:
            transforms.append(A.RandomCrop(
                height=self.config.crop_height,
                width=self.config.crop_width,
                p=self.config.random_crop_prob
            ))
        
        # Color augmentations
        if self.config.brightness:
            transforms.append(A.RandomBrightnessContrast(brightness_limit=self.config.brightness_limit, contrast_limit=0, p=self.config.brightness_prob))
        if self.config.contrast:
            transforms.append(A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=self.config.contrast_limit, p=self.config.contrast_prob))
        if self.config.brightness_contrast:
            transforms.append(A.RandomBrightnessContrast(p=self.config.brightness_contrast_prob))
        if self.config.hue or self.config.saturation:
            transforms.append(A.HueSaturationValue(
                hue_shift_limit=self.config.hue_shift if self.config.hue else 0,
                sat_shift_limit=self.config.saturation_shift if self.config.saturation else 0,
                val_shift_limit=0,
                p=max(
                    self.config.hue_prob if self.config.hue else 0,
                    self.config.saturation_prob if self.config.saturation else 0
                )
            ))
        if self.config.rgb_shift:
            transforms.append(A.RGBShift(
                r_shift_limit=self.config.rgb_r_shift,
                g_shift_limit=self.config.rgb_g_shift,
                b_shift_limit=self.config.rgb_b_shift,
                p=self.config.rgb_shift_prob
            ))
        if self.config.channel_shuffle:
            transforms.append(A.ChannelShuffle(p=self.config.channel_shuffle_prob))
        if self.config.channel_dropout:
            transforms.append(A.ChannelDropout(p=self.config.channel_dropout_prob))
        if self.config.grayscale:
            transforms.append(A.ToGray(p=self.config.grayscale_prob))
        if self.config.invert:
            transforms.append(A.InvertImg(p=self.config.invert_prob))
        if self.config.solarize:
            transforms.append(A.Solarize(p=self.config.solarize_prob))
        if self.config.equalize:
            transforms.append(A.Equalize(p=self.config.equalize_prob))
        if self.config.posterize:
            transforms.append(A.Posterize(num_bits=self.config.posterize_bits, p=self.config.posterize_prob))
        if self.config.gaussian_blur:
            transforms.append(A.GaussianBlur(blur_limit=self.config.blur_limit, p=self.config.gaussian_blur_prob))
        if self.config.motion_blur:
            transforms.append(A.MotionBlur(blur_limit=self.config.motion_blur_limit, p=self.config.motion_blur_prob))
        if self.config.median_blur:
            transforms.append(A.MedianBlur(blur_limit=self.config.median_blur_limit, p=self.config.median_blur_prob))
        if self.config.noise:
            transforms.append(A.GaussNoise(p=self.config.noise_prob))
        if self.config.iso_noise:
            transforms.append(A.ISONoise(p=self.config.iso_noise_prob))
        if self.config.clahe:
            transforms.append(A.CLAHE(clip_limit=self.config.clahe_clip_limit, p=self.config.clahe_prob))
        if self.config.sharpen:
            transforms.append(A.Sharpen(
                alpha=(self.config.sharpen_alpha, self.config.sharpen_alpha),
                lightness=(self.config.sharpen_lightness, self.config.sharpen_lightness),
                p=self.config.sharpen_prob
            ))
        
        # Environmental/Weather
        if self.config.rain:
            transforms.append(A.RandomRain(p=self.config.rain_prob))
        if self.config.fog:
            transforms.append(A.RandomFog(p=self.config.fog_prob))
        if self.config.sun_flare:
            transforms.append(A.RandomSunFlare(p=self.config.sun_flare_prob))
        if self.config.shadow:
            transforms.append(A.RandomShadow(p=self.config.shadow_prob))
        
        # Advanced augmentations
        if self.config.cutout:
            transforms.append(A.GridDropout(
                ratio=0.5,
                p=self.config.cutout_prob
            ))
        if self.config.grid_dropout:
            transforms.append(A.GridDropout(p=self.config.grid_dropout_prob))
        if self.config.mask_dropout:
            transforms.append(A.MaskDropout(p=self.config.mask_dropout_prob))
        if self.config.random_erasing:
            transforms.append(A.GridDropout(
                ratio=0.5,
                p=self.config.random_erasing_prob
            ))
        
        # Custom augmentations
        for name, transform in self.config.custom_augmentations.items():
            if callable(transform):
                transforms.append(transform)
        
        # Always resize to maintain consistent output
        if self.config.resize:
            transforms.append(A.Resize(
                height=self.config.resize_height,
                width=self.config.resize_width
            ))
        
        return transforms
