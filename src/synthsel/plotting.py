"""Helpers to draw axial slices of NIfTI volumes with one fixed orientation.

Every volume is reoriented to RAS (axis 0 = left to right, axis 1 = posterior to anterior, axis 2 =
feet to head), so an axial slice is `volume[:, :, z]`. After `np.rot90` the anterior side is up
and the patient's right is on the right of the image.
"""

import nibabel as nib
import numpy as np


def load_ras(path) -> tuple[np.ndarray, tuple[float, ...]]:
    """Volume reoriented to RAS, with its voxel size (mm) along the reoriented axes."""
    img = nib.as_closest_canonical(nib.load(path))
    return np.asanyarray(img.dataobj), img.header.get_zooms()[:3]


def to_ras(array: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, tuple[float, ...]]:
    """Same as `load_ras` for an array already in memory with the affine of its file."""
    img = nib.as_closest_canonical(nib.Nifti1Image(array, affine))
    return np.asanyarray(img.dataobj), img.header.get_zooms()[:3]


def axial(volume: np.ndarray, z: int) -> np.ndarray:
    """Axial slice of a RAS volume, anterior up and patient's right on the image right."""
    return np.rot90(volume[:, :, z])


def mark_orientation(ax) -> None:
    """Write A, P, L and R on the edges of an axial image drawn with `axial`."""
    for text, xy, ha, va in (("A", (0.5, 0.98), "center", "top"),
                             ("P", (0.5, 0.02), "center", "bottom"),
                             ("L", (0.02, 0.5), "left", "center"),
                             ("R", (0.98, 0.5), "right", "center")):
        ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, color="yellow",
                fontsize=9, fontweight="bold")
