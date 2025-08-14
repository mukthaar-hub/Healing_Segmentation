import os
import sys
import logging
import cv2
import numpy as np
from PIL import Image
import torch
from segment_anything import sam_model_registry, SamPredictor

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Config:
    IMAGE_PATH = r"D:\Healing_Segmentation\Datas\Input\pic.png"
    SAM_CHECKPOINT = r"D:\Healing_Segmentation\pretrained_models\SAM model\sam_vit_h_4b8939.pth"
    OUTPUT_DIR = r"D:\Healing_Segmentation\Datas\Output"

    try:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        if DEVICE == "cuda":
            torch.zeros(1).cuda()  # Test CUDAStep 1: Enable Version Control in PyCharm

    Open your project in PyCharm.

    Go to the menu: VCS → Enable Version Control Integration…

    In the popup, select Git and click OK.

        This initializes a local Git repository in your project.

        You should now see a small Git widget in the bottom-right corner of PyCharm.Step 1: Enable Version Control in PyCharm

    Open your project in PyCharm.

    Go to the menu: VCS → Enable Version Control Integration…

    In the popup, select Git and click OK.

        This initializes a local Git repository in your project.

        You should now see a small Git widget in the bottom-right corner of PyCharm.Step 1: Enable Version Control in PyCharm

    Open your project in PyCharm.

    Go to the menu: VCS → Enable Version Control Integration…

    In the popup, select Git and click OK.

        This initializes a local Git repository in your project.

        You should now see a small Git widget in the bottom-right corner of PyCharm.
    except Exception as e:
        logger.warning(f"CUDA not available: {e}")
        DEVICE = "cpu"

    MODEL_TYPE = "vit_h"
    MIN_AREA = 1000
    MAX_AREA_RATIO = 0.5
    WINDOW_NAME = "Object Removal Tool"

def check_system_requirements():
    if Config.DEVICE == "cuda":
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")

def main():
    try:
        check_system_requirements()
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

        # Load image
        logger.info("Loading image...")
        image = cv2.imread(Config.IMAGE_PATH)
        if image is None:
            raise FileNotFoundError(f"Image not found at {Config.IMAGE_PATH}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load SAM model
        logger.info(f"Loading SAM model (device: {Config.DEVICE})")
        sam = sam_model_registry[Config.MODEL_TYPE](checkpoint=Config.SAM_CHECKPOINT)
        sam.to(Config.DEVICE)
        predictor = SamPredictor(sam)
        predictor.set_image(image_rgb)

        # Mouse click to select object
        coords = []
        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                coords.clear()
                coords.append((x, y))
                logger.info(f"Point selected at: ({x}, {y})")
                cv2.destroyAllWindows()

        cv2.namedWindow(Config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.imshow(Config.WINDOW_NAME, image)
        cv2.setMouseCallback(Config.WINDOW_NAME, click_event, coords)
        logger.info("Click on the object to remove...")
        cv2.waitKey(0)

        if not coords:
            raise ValueError("No point selected!")

        # Generate mask from SAM
        logger.info("Generating masks...")
        masks, scores, _ = predictor.predict(
            point_coords=np.array(coords),
            point_labels=np.array([1]),
            multimask_output=True
        )

        # Pick best mask
        best_mask = None
        for mask, score in zip(masks, scores):
            mask_uint8 = (mask.astype(np.uint8) * 255)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            area_ratio = area / (image.shape[0] * image.shape[1])
            if area > Config.MIN_AREA and area_ratio < Config.MAX_AREA_RATIO:
                best_mask = np.zeros_like(mask_uint8)
                cv2.drawContours(best_mask, [largest_contour], -1, 255, thickness=-1)
                break

        if best_mask is None:
            raise ValueError("No suitable mask found!")

        # Inpainting with OpenCV (CPU)
        logger.info("Running inpainting...")
        mask_binary = (best_mask > 0).astype(np.uint8) * 255
        result = cv2.inpaint(image, mask_binary, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

        # Save result
        output_path = os.path.join(Config.OUTPUT_DIR, "result.png")
        cv2.imwrite(output_path, result)
        logger.info(f"Result saved to: {output_path}")

        # Show result
        cv2.imshow("Result", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        logger.error(f"Error: {e}")
        return False
    return True

if __name__ == "__main__":
    if not main():
        sys.exit(1)
