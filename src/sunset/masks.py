"""Sky mask creation and management for sunset prediction.

Each PhenoCam site needs a sky mask that defines which pixels belong to the sky.
Cameras are generally fixed, so one mask per site (or per site per year if the
camera was re-aimed) is sufficient. The mask is drawn by hand and saved as a PNG.

The mask is used for:
- Pixel-based color scoring (only sky pixels count)
- CLIP embedding extraction (only sky region)
- Quality filtering (sky fraction check)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class SkyMask:
    """Sky mask for a single site (and optionally a date range)."""
    site_id: str
    mask_path: Path
    image_width: int
    image_height: int
    valid_from: date = field(default_factory=lambda: date(2000, 1, 1))
    valid_to: date = field(default_factory=lambda: date(2100, 12, 31))
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "site_id": self.site_id,
            "mask_path": str(self.mask_path),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "valid_from": self.valid_from.isoformat(),
            "valid_to": self.valid_to.isoformat(),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SkyMask":
        return cls(
            site_id=d["site_id"],
            mask_path=Path(d["mask_path"]),
            image_width=d["image_width"],
            image_height=d["image_height"],
            valid_from=date.fromisoformat(d["valid_from"]),
            valid_to=date.fromisoformat(d["valid_to"]),
            notes=d.get("notes", ""),
        )

    def load_mask(self) -> np.ndarray:
        """Load mask as boolean array (True = sky)."""
        mask_img = cv2.imread(str(self.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise FileNotFoundError(f"Mask not found: {self.mask_path}")
        # Normalize to boolean: non-zero = sky
        return mask_img > 0

    def is_valid_for(self, check_date: date) -> bool:
        """Check if mask is valid for a given date."""
        return self.valid_from <= check_date <= self.valid_to

    def sky_fraction(self) -> float:
        """Return fraction of pixels that are sky."""
        mask = self.load_mask()
        return float(np.mean(mask))

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply mask to image, zeroing out non-sky pixels.

        Args:
            image: Input image (H, W) or (H, W, C)

        Returns:
            Masked image with same shape
        """
        mask = self.load_mask()
        if image.ndim == 3:
            mask = mask[:, :, np.newaxis]
        return image * mask


# Default mask directory
DEFAULT_MASK_DIR = Path("data/masks")


def get_mask_path(site_id: str, mask_dir: Path = DEFAULT_MASK_DIR) -> Path:
    """Get the standard mask file path for a site."""
    return mask_dir / f"{site_id}_sky_mask.png"


def get_mask_metadata_path(site_id: str, mask_dir: Path = DEFAULT_MASK_DIR) -> Path:
    """Get the metadata JSON path for a site mask."""
    return mask_dir / f"{site_id}_sky_mask.json"


def save_mask(
    site_id: str,
    mask: np.ndarray,
    image_width: int,
    image_height: int,
    mask_dir: Path = DEFAULT_MASK_DIR,
    valid_from: Optional[date] = None,
    valid_to: Optional[date] = None,
    notes: str = "",
) -> SkyMask:
    """Save a sky mask to disk with metadata.

    Args:
        site_id: Site identifier
        mask: Boolean array (True = sky), shape (H, W)
        image_width: Width of source images
        image_height: Height of source images
        mask_dir: Directory to save mask
        valid_from: Start date for mask validity
        valid_to: End date for mask validity
        notes: Optional notes

    Returns:
        SkyMask object
    """
    mask_dir.mkdir(parents=True, exist_ok=True)

    mask_path = get_mask_path(site_id, mask_dir)
    meta_path = get_mask_metadata_path(site_id, mask_dir)

    # Save mask as PNG (0 = non-sky, 255 = sky)
    mask_img = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(mask_path), mask_img)

    # Save metadata
    sky_mask = SkyMask(
        site_id=site_id,
        mask_path=mask_path,
        image_width=image_width,
        image_height=image_height,
        valid_from=valid_from or date(2000, 1, 1),
        valid_to=valid_to or date(2100, 12, 31),
        notes=notes,
    )

    with open(meta_path, 'w') as f:
        json.dump(sky_mask.to_dict(), f, indent=2)

    logger.info(f"Saved sky mask for {site_id}: {mask_path} (sky fraction: {sky_mask.sky_fraction():.3f})")
    return sky_mask


def load_mask(site_id: str, mask_dir: Path = DEFAULT_MASK_DIR) -> Optional[SkyMask]:
    """Load a sky mask from disk.

    Returns None if not found.
    """
    meta_path = get_mask_metadata_path(site_id, mask_dir)
    if not meta_path.exists():
        return None

    with open(meta_path) as f:
        data = json.load(f)

    return SkyMask.from_dict(data)


def list_masks(mask_dir: Path = DEFAULT_MASK_DIR) -> list[SkyMask]:
    """List all available sky masks."""
    masks = []
    for meta_path in mask_dir.glob("*_sky_mask.json"):
        with open(meta_path) as f:
            data = json.load(f)
        masks.append(SkyMask.from_dict(data))
    return masks


def create_mask_interactive(
    reference_image: Path,
    site_id: str,
    mask_dir: Path = DEFAULT_MASK_DIR,
) -> SkyMask:
    """Interactive tool to draw a sky mask on a reference image.

    Uses OpenCV to let the user draw polygons. Press 'n' for new polygon,
    's' to save, 'q' to quit without saving.

    Args:
        reference_image: Path to a reference image from the site
        site_id: Site identifier
        mask_dir: Directory to save mask

    Returns:
        SkyMask object
    """
    img = cv2.imread(str(reference_image))
    if img is None:
        raise FileNotFoundError(f"Could not load reference image: {reference_image}")

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    overlay = img.copy()

    drawing = False
    current_polygon = []
    polygons = []

    def draw_polygons(display_img, polys, current):
        """Draw all completed polygons and current one."""
        temp = display_img.copy()
        # Completed polygons
        for poly in polys:
            pts = np.array(poly, dtype=np.int32)
            cv2.fillPoly(temp, [pts], (0, 255, 0))
            cv2.polylines(temp, [pts], True, (0, 255, 0), 2)
        # Current polygon
        if len(current) > 1:
            pts = np.array(current, dtype=np.int32)
            cv2.polylines(temp, [pts], False, (0, 255, 255), 2)
        for pt in current:
            cv2.circle(temp, pt, 3, (0, 255, 255), -1)
        return temp

    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, current_polygon
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            current_polygon.append((x, y))
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            # Just update display
            pass
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            current_polygon.append((x, y))

    cv2.namedWindow(f"Draw Sky Mask - {site_id}", cv2.WINDOW_NORMAL)
    cv2.resizeWindow(f"Draw Sky Mask - {site_id}", min(1200, w), min(800, h))
    cv2.setMouseCallback(f"Draw Sky Mask - {site_id}", mouse_callback)

    print("\n=== Sky Mask Drawing Tool ===")
    print("Left-click: Add vertex to current polygon")
    print("'n': Finish current polygon, start new one")
    print("'u': Undo last vertex")
    print("'c': Clear all polygons")
    print("'s': Save mask and exit")
    print("'q': Quit without saving")
    print()

    while True:
        display = draw_polygons(overlay, polygons, current_polygon)
        # Blend with original
        alpha = 0.4
        blended = cv2.addWeighted(img, 1 - alpha, display, alpha, 0)

        # Add status text
        sky_pixels = sum(len(p) for p in polygons) + len(current_polygon)
        cv2.putText(blended, f"Polygons: {len(polygons)} | Vertices: {sky_pixels}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(blended, "Click to add vertices | n=new poly | u=undo | c=clear | s=save | q=quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(f"Draw Sky Mask - {site_id}", blended)
        key = cv2.waitKey(10) & 0xFF

        if key == ord('n'):  # Finish polygon
            if len(current_polygon) >= 3:
                polygons.append(current_polygon.copy())
                # Fill in mask
                pts = np.array(current_polygon, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)
                current_polygon = []
                print(f"  Added polygon {len(polygons)} with {len(pts)} vertices")
            else:
                print("  Need at least 3 vertices for a polygon")
        elif key == ord('u'):  # Undo last vertex
            if current_polygon:
                current_polygon.pop()
                print("  Undid last vertex")
            elif polygons:
                last = polygons.pop()
                # Rebuild mask
                mask.fill(0)
                for poly in polygons:
                    pts = np.array(poly, dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)
                print(f"  Removed polygon (had {len(last)} vertices)")
        elif key == ord('c'):  # Clear all
            polygons = []
            current_polygon = []
            mask.fill(0)
            print("  Cleared all polygons")
        elif key == ord('s'):  # Save
            if polygons or current_polygon:
                # Add current polygon if it has enough vertices
                if len(current_polygon) >= 3:
                    polygons.append(current_polygon.copy())
                    pts = np.array(current_polygon, dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)

                cv2.destroyAllWindows()

                sky_fraction = float(np.mean(mask > 0))
                print(f"\nSaving mask with {len(polygons)} polygons")
                print(f"Sky fraction: {sky_fraction:.3f}")

                return save_mask(
                    site_id=site_id,
                    mask=mask > 0,
                    image_width=w,
                    image_height=h,
                    mask_dir=mask_dir,
                    notes=f"Created interactively from {reference_image.name}",
                )
            else:
                print("  No polygons drawn - nothing to save")
        elif key == ord('q') or key == 27:  # Quit
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("User cancelled mask creation")

    cv2.destroyAllWindows()
    return None


def apply_mask_to_image(
    image_path: Path,
    site_id: str,
    output_path: Optional[Path] = None,
    mask_dir: Path = DEFAULT_MASK_DIR,
) -> np.ndarray:
    """Apply sky mask to an image and optionally save result.

    Args:
        image_path: Path to input image
        site_id: Site identifier
        output_path: Optional path to save masked image
        mask_dir: Directory containing masks

    Returns:
        Masked image array
    """
    sky_mask = load_mask(site_id, mask_dir)
    if sky_mask is None:
        raise FileNotFoundError(f"No sky mask found for site {site_id}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    # Resize mask if needed
    mask = sky_mask.load_mask()
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    # Apply mask
    if img.ndim == 3:
        masked = img.copy()
        masked[~mask] = 0
    else:
        masked = img.copy()
        masked[~mask] = 0

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), masked)

    return masked


def get_sky_pixels(image_path: Path, site_id: str, mask_dir: Path = DEFAULT_MASK_DIR) -> np.ndarray:
    """Extract sky pixel values from an image.

    Returns:
        Array of shape (N, 3) with BGR values of sky pixels
    """
    sky_mask = load_mask(site_id, mask_dir)
    if sky_mask is None:
        raise FileNotFoundError(f"No sky mask found for site {site_id}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    mask = sky_mask.load_mask()
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    sky_pixels = img[mask]
    return sky_pixels


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test: list existing masks
    masks = list_masks()
    print(f"Found {len(masks)} existing masks:")
    for m in masks:
        print(f"  {m.site_id}: {m.mask_path} ({m.image_width}x{m.image_height}) sky={m.sky_fraction():.3f}")