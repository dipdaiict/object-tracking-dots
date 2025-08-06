
---

# Object Tracking using SAM2 with COCO Evaluation

---

### `__extract_bbox_from_mask_from_array(mask_np)`

Finds the smallest rectangle (bounding box) that surrounds the object in a binary mask.

* **Input**
  `mask_np`: A binary numpy array where the object pixels are `True` (or 1) and the background is `False` (or 0).

* **Returns**
  A list of 4 integers representing the bounding box in `[x, y, width, height]` format, where:

  * `x`, `y` → top-left corner of the box
  * `width`, `height` → size of the box
    Returns `None` if the mask is empty (no object present).

---

### `_track_item_boxes(predictor_vid, imgpath1, imgpath2, img1boxclasslist, visualize=True)`

Tracks object(s) from the first image to the second image using the SAM2 video tracking model.

* **Inputs**

  * `predictor_vid`: The SAM2 video tracking predictor object.
  * `imgpath1`: Path to the anchor image (where the object is known).
  * `imgpath2`: Path to the test image (where the object will be tracked).
  * `img1boxclasslist`: List of tuples. Each tuple contains:

    * `[xmin, xmax, ymin, ymax]`: The bounding box of the object.
    * `object_id`: A number to identify the object.
  * `visualize` *(default=True)*: If True, it shows visual output for debugging and understanding.

* **What it Does**

  * Creates a temporary folder and places the two images as `00000.jpg` and `00001.jpg`.
  * Initializes the SAM2 model using these images.
  * Registers the known object(s) from the first image using bounding boxes.
  * Runs prediction (propagation) on the second image.
  * Visualizes results (if enabled).
  * Uses `__extract_bbox_from_mask_from_array()` to extract bounding boxes from predicted masks.

* **Returns**

    * `video_segments`: A dictionary that contains the predicted object masks.

    * The keys are frame numbers (like 0, 1).
    * The values are dictionaries with:

        * object ID as the key
        * the predicted mask (numpy array) as the value
---

### `_extract_largest_bounding_box(binary_mask, min_size=5)`

Finds and returns the **largest object** (bounding box) from a binary mask.

#### Input:

* `binary_mask`: A 2D NumPy array where the object is marked as 1 or True.
* `min_size`: Minimum width and height allowed for the object (default is 5).

#### What it does:

* Looks for all object regions in the mask.
* Filters out small objects (smaller than `min_size`).
* From the remaining ones, picks the **largest object** (by area).
* Returns the bounding box around this largest object.

#### Returns:

* A list: `[x, y, width, height]` of the largest box.
* Returns `None` if no valid object found.

---

### `_extract_highest_iou_bounding_box(pred_mask, gt_mask, min_size=5)`

Finds the object region in the predicted mask that **best matches** the ground truth mask (based on IoU).

#### Input:

* `pred_mask`: The predicted binary mask (2D NumPy array).
* `gt_mask`: The ground truth binary mask (2D NumPy array).
* `min_size`: Minimum width and height for a region to be considered (default is 5).

#### What it does:

* Breaks predicted mask into regions.
* Filters out small regions.
* Calculates **IoU (Intersection over Union)** between each region and the ground truth mask.
* Picks the region with the **highest IoU**.
* Returns the bounding box around that region.

#### Returns:

* A list: `[x, y, width, height]` of the best-matching region.
* Returns `None` if no good match is found.


## `_extract_bbox_from_mask(mask_path, visualize=False)`

### Input:

* `mask_path` *(str)*: Path to a binary mask image where the object is marked (white) and background is black.
* `visualize` *(bool, optional)*: If `True`, displays the mask and its bounding box on screen (for debugging/viewing).

### Output:

* A list of 4 integers: `[xmin, xmax, ymin, ymax]`
  These represent the corners of the object's bounding box in the image.
* Returns `None` if the mask is empty (i.e., no object is found).


## `run_tracking_pipeline(...)`

Tracks objects across frames.

### Inputs:

* `predictor_vid`: Your SAM2 predictor refined for both images and video.
* `objects`: List of object names to track (e.g., `["can_juice"]`).
* `result_path`: Where to save prediction results (as JSON).
* `visualize`: If `True`, shows images with predicted + ground truth boxes drawn.

### What it does:

1. Loads the anchor image and anchor mask for each object.
2. Extracts the bounding box from the mask.
3. For every test image:

   * Runs the tracker (`_track_item_boxes`) to get predicted masks.
   * Compares the predicted mask with the ground truth mask using **IoU**.
   * Extracts and stores both ground truth and predicted bounding boxes.
4. Saves all results in a JSON file.

### Output:

* A list of prediction dictionaries (also saved to a `.json` file)


## `_convert_to_coco_format(results, obj_name, img_width, img_height)`

Converts the results from tracking to **COCO format**.

### Returns:

* `coco_gt`: Ground truth in COCO format.
* `predictions`: Model predictions in COCO format (with optional score).

---

## `evaluate_coco_detection(...)`

Runs **COCO-style evaluation** (like mAP) using the COCO API.

### What it does:

* Converts your prediction results into COCO format.
* Runs official COCO evaluation tools.
* Prints and saves the results to a `.txt` file.

## Notes

* Model prediction and evaluation were performed using **CUDA version 11.8** with the **SAM2 small model**.
* Functions starting with an underscore (`_`) are internal helper functions. This is a **Python naming convention** that suggests the function is used only inside that script or module.
* There are **two blank lines between functions** for readability, following **PEP8** (Python coding style guide) best practices.
---