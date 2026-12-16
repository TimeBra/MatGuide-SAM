from src.segment_anything.utils.transforms import ResizeLongestSide
from src.lora import LoRA_sam
import numpy as np
import torch
import PIL


class Samprocessor:
    """
    Processor that transforms the image with ResizeLongestSide and prepares it for SAM.
        Arguments:
            sam_model: Model of SAM with LoRA weights initialised
        
        Return:
            inputs (dict): dict in the input format of SAM containing:
                image: Image preprocessed
                original_size: original image size

    """
    def __init__(self, sam_model: LoRA_sam):
        super().__init__()
        self.model = sam_model
        self.transform = ResizeLongestSide(sam_model.image_encoder.img_size)
        self.reset_image()

    def __call__(self, image: PIL.Image, original_size: tuple, prompt=None) -> dict:
        # Processing of the image
        image_torch = self.process_image(image, original_size)

        inputs = {"image": image_torch, 
                  "original_size": original_size}
        
        return inputs


    def process_image(self, image: PIL.Image, original_size: tuple) -> torch.tensor:
        """
        Preprocess the image to make it to the input format of SAM

        Arguments:
            image: Image loaded in PIL
            original_size: tuple of the original image size (H,W)

        Return:
            (tensor): Tensor of the image preprocessed
        """
        nd_image = np.array(image)
        input_image = self.transform.apply_image(nd_image)
        # Keep SAM-compatible 0-255 range, but cast to float for downstream conv modules.
        input_image_torch = torch.as_tensor(input_image, device=self.device, dtype=torch.float32)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
        return input_image_torch

    @property
    def device(self) -> torch.device:
        return self.model.device

    def reset_image(self) -> None:
        """Resets the currently set image."""
        self.is_image_set = False
        self.features = None
        self.orig_h = None
        self.orig_w = None
        self.input_h = None
        self.input_w = None
