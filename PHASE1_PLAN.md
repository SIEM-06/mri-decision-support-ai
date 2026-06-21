# Phase 1 Plan — MRI Slice → Pre-trained Model → Heatmap

**Goal:** Load a single sample MRI slice, run it through a pre-trained local model (e.g., U-Net), and output a simple heatmap. 100% local (AMD GPU or CPU), no external APIs.

## Roadmap

1. **Environment setup**
   - Create a virtual environment and `pip install -r requirements.txt`.
   - Verify backend: detect ROCm / DirectML / CPU and select the device at runtime.

2. **Acquire a sample MRI**
   - Place one open-source sample volume (`.nii` / `.nii.gz`) into `data/`.
   - Confirm it loads with `nibabel` and inspect shape/orientation.

3. **Slice extraction**
   - Select a representative 2D axial slice from the 3D volume (e.g., middle index).
   - Save/cache it for quick iteration.

4. **Preprocessing**
   - Normalize intensities (min-max or z-score) to the model's expected range.
   - Resize to the model input size; convert to a tensor with correct channel/batch dims.

5. **Load pre-trained model**
   - Place a pre-trained U-Net checkpoint in `models/`.
   - Load weights locally, move model to the selected device, set `eval()` mode.

6. **Inference**
   - Forward-pass the preprocessed slice (no gradient).
   - Obtain the raw output map (segmentation logits / probability map).

7. **Heatmap generation**
   - Apply sigmoid/softmax, then a colormap (e.g., `cv2.applyColorMap` / matplotlib `jet`).
   - Overlay the heatmap on the original grayscale slice with adjustable opacity.

8. **Output**
   - Save the overlay to `data/` (or display it).
   - Sanity-check that activated regions are spatially plausible.

## Deliverable
A reproducible local pipeline: **sample slice in → heatmap overlay out**, ready to be wired into the Streamlit UI in Phase 2.
