from pathlib import Path
import argparse
import random

import cv2
import numpy as np
from ultralytics import YOLO


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "test_imgs" / "crops_tight"
)


def order_box_points(points):
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def crop_oriented_box(image, gray, points):
    points = np.asarray(points, dtype=np.float32).reshape((4, 2))
    image_height, image_width = image.shape[:2]
    x0 = max(0, int(np.floor(points[:, 0].min())))
    y0 = max(0, int(np.floor(points[:, 1].min())))
    x1 = min(image_width, int(np.ceil(points[:, 0].max())) + 1)
    y1 = min(image_height, int(np.ceil(points[:, 1].max())) + 1)
    if x0 >= x1 or y0 >= y1:
        return None

    image_roi = image[y0:y1, x0:x1]
    gray_roi = gray[y0:y1, x0:x1]
    local_points = points - np.array([x0, y0], dtype=np.float32)
    polygon = np.rint(local_points).astype(np.int32)
    mask = np.zeros(image_roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)

    edges = np.roll(points, -1, axis=0) - points
    side_lengths = np.linalg.norm(edges, axis=1)
    length = float(side_lengths.max())
    width = float(side_lengths.min())
    if width == 0:
        return None

    ordered = order_box_points(local_points)
    horizontal = max(
        np.linalg.norm(ordered[1] - ordered[0]),
        np.linalg.norm(ordered[2] - ordered[3]),
    )
    vertical = max(
        np.linalg.norm(ordered[2] - ordered[1]),
        np.linalg.norm(ordered[3] - ordered[0]),
    )
    if horizontal < vertical:
        ordered = np.roll(ordered, -1, axis=0)
        horizontal, vertical = vertical, horizontal

    crop_width = max(1, int(round(horizontal)))
    crop_height = max(1, int(round(vertical)))
    destination = np.array(
        [
            [0, 0],
            [crop_width - 1, 0],
            [crop_width - 1, crop_height - 1],
            [0, crop_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered, destination)
    crop = cv2.warpPerspective(image_roi, transform, (crop_width, crop_height))
    tight_mask = cv2.warpPerspective(
        mask,
        transform,
        (crop_width, crop_height),
        flags=cv2.INTER_NEAREST,
    )
    brightness = cv2.mean(gray_roi, mask=mask)[0]
    return crop, tight_mask, length / width, brightness


def process_image(model, image_path, output_dir, debug=False):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    result = model.predict(source=image, verbose=False)[0]
    if result.obb is None:
        return

    corners = result.obb.xyxyxyxy.cpu().numpy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, points in enumerate(corners, start=1):
        result = crop_oriented_box(image, gray, points)
        if result is None:
            continue
        crop, mask, ratio, brightness = result
        crop_path = output_dir / f"{image_path.stem}_screw_{index:03}_tight.png"
        if not cv2.imwrite(str(crop_path), crop):
            raise OSError(f"Could not save crop: {crop_path}")

        print(
            f"{image_path}: screw {index}, "
            f"length/width={ratio:.2f}, "
            f"brightness={brightness:.1f}, crop={crop_path}"
        )

        if debug:
            debug_dir = output_dir / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            included_pixels = cv2.bitwise_and(crop, crop, mask=mask)
            preview = np.hstack((crop, mask_view, included_pixels))
            debug_path = debug_dir / f"{image_path.stem}_screw_{index:03}_tight.png"
            if not cv2.imwrite(str(debug_path), preview):
                raise OSError(f"Could not save debug crop: {debug_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    debug_images = set(random.sample(args.images, min(3, len(args.images))))
    for image_path in args.images:
        process_image(model, image_path, args.output_dir, debug=image_path in debug_images)


if __name__ == "__main__":
    main()