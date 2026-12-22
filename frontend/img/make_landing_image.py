"""Draw the picture on the start screen from the bundled sample scan.

    python frontend/img/make_landing_image.py

One FLAIR slice (where the whole tumour is largest) with the outline of the model's
own mask. Nothing is invented: every line follows the stored mask, only smoothed
because the picture is shown larger than the scan. Source and licence: README.md here.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parents[1] / "backend" / "assets" / "sample"
SCALE = 4                   # output pixels per scan pixel
MARGIN = 6                  # empty scan pixels kept around the brain
# Same colours as the masks on screen (LAYERS in common.js). Outer regions first, so inner lines stay visible.
OUTLINES = [((1, 2, 4), (239, 159, 39)), ((1, 4), (226, 75, 74)), ((1,), (55, 138, 221))]


def main() -> None:
    masks = np.asarray(nib.load(SAMPLE / "seg_1.nii.gz").dataobj)
    k = int((masks > 0).sum(axis=(0, 1)).argmax())
    # Stored as LPS: the first axis runs to the patient's left, the second to the back. Transposed, the
    # picture follows the radiological convention: the patient's right is on the left.
    flair = np.asarray(nib.load(SAMPLE / "flair.nii.gz").dataobj)[:, :, k].T.astype(float)
    labels = masks[:, :, k].T

    rows, cols = np.nonzero(flair)
    box = np.s_[rows.min() - MARGIN:rows.max() + MARGIN, cols.min() - MARGIN:cols.max() + MARGIN]
    flair, labels = flair[box], labels[box]

    grey = np.clip(ndimage.zoom(flair, SCALE, order=3) / np.percentile(flair[flair > 0], 99.7), 0, 1)
    picture = np.repeat(grey[..., None] * 255, 3, axis=2)
    for values, colour in OUTLINES:
        field = ndimage.zoom(ndimage.gaussian_filter(np.isin(labels, values).astype(float), 0.7), SCALE, order=1)
        # Distance (in output pixels) to the half-way line of the smoothed mask, turned into a soft 3 px stroke.
        inside = field > 0.5
        distance = np.where(inside, ndimage.distance_transform_edt(inside),
                            ndimage.distance_transform_edt(~inside)) - 0.5
        stroke = np.clip(2.0 - distance, 0, 1)[..., None]
        picture = picture * (1 - stroke) + np.array(colour) * stroke

    image = Image.fromarray(np.rint(picture).astype(np.uint8))
    image.save(HERE / "ornek-kesit.webp", quality=86, method=6)
    print(json.dumps({"slice": k + 1, "of": masks.shape[2], "size": image.size}))


if __name__ == "__main__":
    main()
