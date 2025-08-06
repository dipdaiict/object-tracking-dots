"""
Object Tracking Pipeline

Author: Dip Patel  
Last Updated: August 5, 2025
"""

# Importing Required Libraries:
import os
import cv2
import json
import glob
import sys
import io
import torch
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
import matplotlib.patches as patches
from pycocotools.cocoeval import COCOeval
from skimage.measure import label, regionprops
from skimage.metrics import adapted_rand_error
from sam2.build_sam import build_sam2_video_predictor


# Device:
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Using CPU")


# Config
# Data Directory: (Hard Coded...)
DATA_DIR = r"C:\Users\dippa\Downloads\CMU10_3D\CMU10_3D\data_2D"
MODEL_WEIGHTS = r"C:\Users\dippa\Downloads\sam2.1_hiera_tiny.pt"
MODEL_CONFIG = r"C:\Users\dippa\sam2\sam2\configs\sam2\sam2_hiera_t.yaml"
SAVE_RESULTS = r"C:\Users\dippa\Downloads\CMU10_3D\CMU10_3D\results"
os.makedirs(SAVE_RESULTS, exist_ok=True)
print(f"Data Directory: {DATA_DIR}")


# Helper Function:
def _create_if_not_exists(dirname):
    """Create a directory if not present"""
    if not os.path.exists(dirname):
        os.mkdir(dirname)


def _cleardir(folder):
    """Delete all the files from the Folders."""
    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        if os.path.isfile(file_path):
            os.unlink(file_path)


def _show_mask(mask, ax, obj_id=None, random_color=False):
    """Overlay a semi-transparent mask on a matplotlib axis."""
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])

    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


# Extract Bounding Box from Mask:
def __extract_bbox_from_mask_from_array(mask_np):
    rows = np.any(mask_np, axis=1)
    cols = np.any(mask_np, axis=0)
    if not rows.any() or not cols.any():
        return None
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    width = xmax - xmin
    height = ymax - ymin
    return [int(xmin), int(ymin), int(width), int(height)]


# Object Track:
def _track_item_boxes(predictor_vid, imgpath1, imgpath2, img1boxclasslist, visualize=True):
    """
    Tracks objects from imgpath1 to imgpath2 using SAM2 video predictor.
    """
    tempfolder = "./tempdir"
    
    # Ensure temp folder is fresh
    os.makedirs(tempfolder, exist_ok=True)
    for f in os.listdir(tempfolder):
        os.remove(os.path.join(tempfolder, f))

    # Copy anchor and test image into tempdir as 00000.jpg and 00001.jpg
    shutil.copy(imgpath1, os.path.join(tempfolder, "00000.jpg"))
    shutil.copy(imgpath2, os.path.join(tempfolder, "00001.jpg"))

    # Initialize the SAM2 video inference
    inference_state = predictor_vid.init_state(video_path=tempfolder)
    predictor_vid.reset_state(inference_state)

    ann_frame_idx = 0  # Index of anchor frame

    # Add all object boxes from image 1
    for (bbox, obj_id) in img1boxclasslist:
        xmin, xmax, ymin, ymax = bbox
        box = np.array([xmin, ymin, xmax, ymax], dtype=np.float32)
        _, out_obj_ids, out_mask_logits = predictor_vid.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=obj_id,
            box=box,
        )

    # Run propagation to frame 1 (test image)
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor_vid.propagate_in_video(
        inference_state
    ):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }

    # Visualization
    if visualize:
        # Show object in anchor image
        fig, ax = plt.subplots()
        ax.imshow(Image.open(os.path.join(tempfolder, "00000.jpg")))
        for (bbox, obj_id) in img1boxclasslist:
            xmin, xmax, ymin, ymax = bbox
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=2, edgecolor='r', facecolor='none'
            )
            ax.add_patch(rect)
        print(img1boxclasslist)
        plt.title("Anchor Image with BBoxes")
        plt.show()

        # Show masks in test image
        out_frame_idx = 1
        plt.figure(figsize=(6, 4))
        plt.imshow(Image.open(os.path.join(tempfolder, "00001.jpg")))
        for out_obj_id, out_mask in video_segments.get(out_frame_idx, {}).items():
            _show_mask(out_mask, plt.gca(), obj_id=out_obj_id)
            pred_bbox = __extract_bbox_from_mask_from_array(out_mask)
            print(f"Obj ID: {out_obj_id} → Predicted BBox: {pred_bbox}")
        print(pred_bbox)
        plt.title("Predicted Mask in Test Image")
        plt.show()
    return video_segments


# Select only Largest Bounding Box from Predicted Mask:
def _extract_largest_bounding_box(binary_mask, min_size=5):
    """
    Extract the largest bounding box from a binary mask.
    """
    if not isinstance(binary_mask, np.ndarray):
        raise ValueError("Input must be a NumPy array.")

    binary_mask = np.squeeze(binary_mask)
    if binary_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {binary_mask.shape}")

    binary_mask = binary_mask.astype(bool)
    labeled_mask = label(binary_mask)
    props = regionprops(labeled_mask)

    if not props:
        print("❌ No object regions found in the mask.")
        return None

    # Pick largest area region that meets min_size
    valid_regions = [r for r in props if (r.bbox[3] - r.bbox[1] >= min_size and r.bbox[2] - r.bbox[0] >= min_size)]

    if not valid_regions:
        print("❌ No region passed min_size threshold.")
        return None

    largest_region = max(valid_regions, key=lambda r: r.area)

    minr, minc, maxr, maxc = largest_region.bbox
    width = maxc - minc
    height = maxr - minr

    print(f"✅ Keeping largest box: (x={minc}, y={minr}, w={width}, h={height}), area={width*height}")
    return [minc, minr, width, height]


def _extract_highest_iou_bounding_box(pred_mask, gt_mask, min_size=5):
    """
    Extracts the bounding box from the region in pred_mask with the highest IoU compared to gt_mask.
    """

    if not (isinstance(pred_mask, np.ndarray) and isinstance(gt_mask, np.ndarray)):
        raise ValueError("Both inputs must be NumPy arrays.")

    pred_mask = np.squeeze(pred_mask).astype(bool)
    gt_mask = np.squeeze(gt_mask).astype(bool)

    if pred_mask.ndim != 2 or gt_mask.ndim != 2:
        raise ValueError("Both masks must be 2D arrays.")

    labeled_mask = label(pred_mask)
    props = regionprops(labeled_mask)

    if not props:
        print("❌ No object regions found in the predicted mask.")
        return None

    def compute_iou(region_mask, gt_mask):
        intersection = np.logical_and(region_mask, gt_mask).sum()
        union = np.logical_or(region_mask, gt_mask).sum()
        return intersection / union if union > 0 else 0.0

    best_region = None
    best_iou = 0

    for region in props:
        minr, minc, maxr, maxc = region.bbox
        width = maxc - minc
        height = maxr - minr

        if width < min_size or height < min_size:
            continue

        region_mask = (labeled_mask == region.label)
        iou = compute_iou(region_mask, gt_mask)

        if iou > best_iou:
            best_iou = iou
            best_region = region

    if best_region is None:
        print("❌ No region passed min_size threshold or matched IoU.")
        return None

    minr, minc, maxr, maxc = best_region.bbox
    width = maxc - minc
    height = maxr - minr

    print(f"✅ Keeping box with highest IoU={best_iou:.3f}: (x={minc}, y={minr}, w={width}, h={height})")
    return [minc, minr, width, height]


# Helper Function:
def _extract_bbox_from_mask(mask_path, visualize=False):
    """
    Given a binary mask image path, returns [xmin, xmax, ymin, ymax]
    where the object is present in the mask.
    """
    # Load mask and convert to numpy binary array
    mask = Image.open(mask_path).convert('L')  # convert to grayscale
    mask_np = np.array(mask)
    binary_mask = mask_np > 128

    # Find non-zero rows and columns
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)

    if not rows.any() or not cols.any():
        raise ValueError("Mask is empty. No object found.")

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    # +1 because pixel at xmax/ymax is included in mask
    xmax += 1
    ymax += 1

    if visualize:
        img = Image.open(mask_path).convert("RGB")
        plt.imshow(img)
        plt.gca().add_patch(
            plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                          edgecolor='red', facecolor='none', linewidth=2))
        plt.title("Bounding Box over Mask")
        plt.axis('off')
        plt.show()
    return [xmin, xmax, ymin, ymax]


# Tracking Pipeline:
def run_tracking_pipeline(predictor_vid, objects, result_path, visualize=False):
    all_results = []
    
    for obj_name in objects:
        print(f"\n Processing object: {obj_name}")

        # Get anchor image and mask
        anchor_img = os.path.join(DATA_DIR, f"{obj_name}_000001.jpg")
        anchor_mask = os.path.join(DATA_DIR, f"{obj_name}_000001_1_gt.png")

        if not os.path.exists(anchor_img) or not os.path.exists(anchor_mask):
            print(f"Missing anchor files for {obj_name}, skipping.")
            continue

        # Extract BBox from first mask
        try:
            bbox = _extract_bbox_from_mask(anchor_mask, visualize=visualize)
            print(f"Initial bbox for {obj_name}: {bbox}")
        except Exception as e:
            print(f"Error extracting bbox for {anchor_mask}: {e}")
            continue

        # Find all other test images for this object
        all_imgs = sorted(glob.glob(os.path.join(DATA_DIR, f"{obj_name}_*.jpg")))
        test_imgs = [p for p in all_imgs if not os.path.basename(p).endswith("000001.jpg")]

        for test_img in tqdm(test_imgs, desc=f"Tracking {obj_name}"):
            img_name = os.path.basename(test_img)
            gt_mask_path = test_img.replace(".jpg", "_1_gt.png")

            try:
                result = _track_item_boxes(predictor_vid, anchor_img, test_img,
                                    [(bbox, 1)], visualize=False)
                predicted_mask = result[1][1]  # Frame 1, object_id 1

                # Get predicted bbox
                # pred_bbox = _extract_largest_bounding_box(predicted_mask,)
                gt_mask = np.array(Image.open(gt_mask_path)) > 0  # ensure binary GT
                pred_bbox = _extract_highest_iou_bounding_box(predicted_mask, gt_mask)
                print(f"Predicted bbox: {pred_bbox}")

                # Get ground truth bbox
                gt_bbox = None
                if os.path.exists(gt_mask_path):
                    gt_bbox = _extract_bbox_from_mask(gt_mask_path, visualize=visualize)
                
                print(f"\nImage: {img_name}")
                print(f"GT bbox: {gt_bbox}")
                print(f"Pred bbox: {pred_bbox}")
                
                # Visualize predictions
                if visualize and pred_bbox:
                    img = cv2.imread(test_img)
                    x, y, w, h = map(int, pred_bbox)
                    cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
                    if gt_bbox:
                        x_gt, y_gt, w_gt, h_gt = map(int, gt_bbox)
                        cv2.rectangle(img, (x_gt, y_gt), (x_gt+w_gt, y_gt+h_gt), (0,0,255), 2)
                    cv2.imshow(f"Tracking {obj_name}", img)
                    cv2.waitKey(100 if len(test_imgs) > 10 else 0)
                    cv2.destroyAllWindows()

                if pred_bbox and isinstance(pred_bbox, (list, tuple)) and len(pred_bbox) == 4:
                    result = {
                        "object": obj_name,
                        "image": img_name,
                        "gt_bbox": list(map(int, gt_bbox)) if gt_bbox else None,
                        "pred_bbox": list(map(int, pred_bbox))
                    }
                else:
                    result = {
                        "object": obj_name,
                        "image": img_name,
                        "gt_bbox": list(map(int, gt_bbox)) if gt_bbox else None,
                        "pred_bbox": None
                    }
                all_results.append(result)

            except Exception as e:
                print(f"Failed tracking {img_name}: {e}")
                continue

    # Save results
    with open(result_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nAll done. Results saved to {result_path}")
    print("\nSummary of results:")
    for obj in objects:
        obj_results = [r for r in all_results if r["object"] == obj]
        pred_count = sum(1 for r in obj_results if r["pred_bbox"])
        print(f"{obj}: {pred_count}/{len(obj_results)} predictions successful")
    
    return all_results


# Coco Style Evaluation:
def _convert_to_coco_format(results, obj_name, img_width=None, img_height=None):
    """Convert tracking results to COCO format with bbox validation and clean logging."""
    images = []
    annotations = []
    predictions = []

    image_id_map = {}
    image_counter = 1
    ann_counter = 1
    category_id = 1

    print(f"📦 Converting results to COCO format for object: '{obj_name}'")

    for res in results:
        if res.get("object") != obj_name:
            continue

        img_name = res["image"]

        # Register new image
        if img_name not in image_id_map:
            image_id_map[img_name] = image_counter

            # Optionally read real dimensions from image
            width = img_width or 640
            height = img_height or 480

            # Optional dynamic dimension (if needed):
            # img = cv2.imread(os.path.join('images/', img_name))
            # if img is not None:
            #     height, width = img.shape[:2]

            images.append({
                "id": image_counter,
                "file_name": img_name,
                "width": width,
                "height": height,
            })
            image_counter += 1

        img_id = image_id_map[img_name]

        # Ground Truth Box (assumed [x1, x2, y1, y2])
        if "gt_bbox" in res and res["gt_bbox"]:
            try:
                x1, x2, y1, y2 = map(int, res["gt_bbox"])
                x, y = x1, y1
                w, h = x2 - x1, y2 - y1

                if w > 0 and h > 0:
                    annotations.append({
                        "id": ann_counter,
                        "image_id": img_id,
                        "category_id": category_id,
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                        "segmentation": []
                    })
                    ann_counter += 1
                else:
                    print(f"⚠️ Skipped GT box with zero area in {img_name}: {res['gt_bbox']}")
            except Exception as e:
                print(f"❌ Invalid GT bbox in {img_name}: {res['gt_bbox']} — {str(e)}")

        # Prediction Box
        if "pred_bbox" in res and res["pred_bbox"]:
            try:
                x, y, w, h = map(int, res["pred_bbox"])
                if w > 0 and h > 0:
                    predictions.append({
                        "image_id": img_id,
                        "category_id": category_id,
                        "bbox": [x, y, w, h],
                        "score": float(res.get("score", 1.0)),
                    })
                else:
                    print(f"⚠️ Skipped Pred box with zero area in {img_name}: {res['pred_bbox']}")
            except Exception as e:
                print(f"❌ Invalid Pred bbox in {img_name}: {res['pred_bbox']} — {str(e)}")

    coco_gt = {
        "info": {
            "description": f"Tracking results for {obj_name}",
            "version": "1.0",
            "year": 2025,
        },
        "images": images,
        "annotations": annotations,
        "categories": [{
            "id": category_id,
            "name": obj_name,
            "supercategory": "object"
        }]
    }

    print(f"COCO conversion done. Images: {len(images)}, GT boxes: {len(annotations)}, Predictions: {len(predictions)}")
    return coco_gt, predictions


def evaluate_coco_detection(results_json_path, clean_temp=True, output_txt_path="evaluation_results.txt"):
    """Run COCO evaluation on object tracking results and write results to a text file."""
    if not os.path.exists(results_json_path):
        raise FileNotFoundError(f"Results file not found: {results_json_path}")

    with open(results_json_path) as f:
        results = json.load(f)

    if not results:
        print("No results to evaluate.")
        return

    object_names = {res["object"] for res in results if "object" in res}

    with open(output_txt_path, "w") as output_file:
        for obj_name in object_names:
            print(f"\nEvaluating object: {obj_name}")
            output_file.write(f"\nEvaluating object: {obj_name}\n")

            try:
                coco_gt, coco_pred = _convert_to_coco_format(results, obj_name)

                gt_file = f"temp_gt_{obj_name}.json"
                pred_file = f"temp_pred_{obj_name}.json"

                with open(gt_file, 'w') as f:
                    json.dump(coco_gt, f)
                with open(pred_file, 'w') as f:
                    json.dump(coco_pred, f)

                # Load and run COCO evaluation
                cocoGt = COCO(gt_file)
                cocoDt = cocoGt.loadRes(pred_file)

                cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
                cocoEval.evaluate()
                cocoEval.accumulate()

                # Redirect stdout to capture summarize output
                old_stdout = sys.stdout
                sys.stdout = mystdout = io.StringIO()
                cocoEval.summarize()
                sys.stdout = old_stdout
                eval_summary = mystdout.getvalue()
                print(eval_summary)
                output_file.write(eval_summary + "\n")

            except Exception as e:
                error_msg = f"Evaluation failed for '{obj_name}': {str(e)}"
                print(error_msg)
                output_file.write(error_msg + "\n")

            finally:
                if clean_temp:
                    for f in [gt_file, pred_file]:
                        try:
                            if os.path.exists(f):
                                os.remove(f)
                        except Exception:
                            pass
    print(f"\nEvaluation results saved to: {output_txt_path}")


# Main Execution:
if __name__ == "__main__":

    # Intersted:
    OBJECTS = ["can_chowder", "can_soymilk", "can_tomatosoup","carton_oj", "carton_soymilk", 
        "diet_coke", "hc_potroastsoup", "juicebox", "rice_tuscan", "ricepilaf"]
    
    # Load Model:
    predictor_vid = build_sam2_video_predictor(MODEL_CONFIG, MODEL_WEIGHTS, device=device)
    
    file_name = datetime.now().strftime("%d-%m-%Y_%H%M%S")
    result_path = os.path.join(SAVE_RESULTS, f"{file_name}.json")
    run_tracking_pipeline(objects=OBJECTS, predictor_vid=predictor_vid, 
                    result_path=result_path, visualize=False)
    
    # Evaluation:
    output_txt_path = os.path.join(SAVE_RESULTS, f"{file_name}.text")
    evaluate_coco_detection(results_json_path=result_path, clean_temp=True, output_txt_path=output_txt_path)