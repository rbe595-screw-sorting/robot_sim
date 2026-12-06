"""Browse images in test_imgs and add or change class labels in their filenames."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox


IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
MANIFEST_NAME = ".classify_labels.json"


def natural_sort_key(value: str) -> list[tuple[int, int | str]]:
    return [
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    ]


def label_slug(label: str) -> str:
    slug = re.sub(r"[^\w-]+", "_", label.strip(), flags=re.UNICODE).strip("_-")
    if not slug:
        raise ValueError("Enter a class label using letters or numbers.")
    return slug


class ImageLabeler:
    def __init__(self, image_dir: Path) -> None:
        self.image_dir = image_dir
        self.manifest_path = image_dir / MANIFEST_NAME
        self.records = self._load_manifest()
        self.images: list[str] = []
        self.current_paths: dict[str, Path] = {}
        self.labels: dict[str, str] = {}
        self.drafts: dict[str, str] = {}

        used_paths: set[str] = set()
        for original_name, record in self.records.items():
            current_path = image_dir / record["filename"]
            if current_path.is_file():
                self.images.append(original_name)
                self.current_paths[original_name] = current_path
                self.labels[original_name] = record["label"]
                used_paths.add(current_path.name)

        for path in image_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.casefold() in IMAGE_EXTENSIONS
                and path.name not in used_paths
            ):
                self.images.append(path.name)
                self.current_paths[path.name] = path
                self.labels[path.name] = ""

        self.images.sort(key=natural_sort_key)
        self.index = 0

        self.figure = plt.figure(figsize=(12, 7))
        self.image_axis = self.figure.add_axes([0.04, 0.28, 0.61, 0.62])
        self.image_axis.axis("off")
        self.group_axis = self.figure.add_axes([0.7, 0.22, 0.27, 0.7])
        self.group_axis.axis("off")
        self.group_text = self.group_axis.text(
            0,
            1,
            "",
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
            wrap=True,
        )

        self.previous_button = Button(
            self.figure.add_axes([0.05, 0.12, 0.14, 0.06]), "Previous"
        )
        self.next_button = Button(self.figure.add_axes([0.21, 0.12, 0.14, 0.06]), "Next")
        self.label_box = TextBox(
            self.figure.add_axes([0.38, 0.12, 0.38, 0.06]), "Class: "
        )
        self.apply_button = Button(
            self.figure.add_axes([0.79, 0.12, 0.18, 0.06]), "Label + Next"
        )
        self.status = self.figure.text(0.5, 0.04, "", ha="center")

        self.previous_button.on_clicked(lambda _event: self._move(-1))
        self.next_button.on_clicked(lambda _event: self._move(1))
        self.apply_button.on_clicked(lambda _event: self._apply_and_next())
        self.label_box.on_submit(self._apply_and_next)
        self.label_box.on_text_change(self._remember_draft)

        if self.images:
            self._show_current()
        else:
            self.status.set_text(f"No images found in {image_dir}")
            self.image_axis.text(
                0.5, 0.5, "No supported images found", ha="center", va="center"
            )
            self._refresh_groups()

    def _load_manifest(self) -> dict[str, dict[str, str]]:
        if not self.manifest_path.exists():
            return {}

        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read label manifest {self.manifest_path}: {error}"
            ) from error

        if not isinstance(data, dict):
            raise ValueError(f"Invalid label manifest: {self.manifest_path}")

        records: dict[str, dict[str, str]] = {}
        for original_name, record in data.items():
            if (
                not isinstance(original_name, str)
                or Path(original_name).name != original_name
                or not isinstance(record, dict)
                or not isinstance(record.get("filename"), str)
                or Path(record["filename"]).name != record["filename"]
                or not isinstance(record.get("label"), str)
            ):
                raise ValueError(f"Invalid entry in label manifest: {original_name!r}")
            records[original_name] = {
                "filename": record["filename"],
                "label": record["label"],
            }
        return records

    def _remember_draft(self, text: str) -> None:
        if self.images:
            self.drafts[self.images[self.index]] = text

    def _move(self, offset: int) -> None:
        if not self.images:
            return
        self.drafts[self.images[self.index]] = self.label_box.text
        self.index = max(0, min(len(self.images) - 1, self.index + offset))
        self._show_current()

    def _show_current(self) -> None:
        original_name = self.images[self.index]
        current_path = self.current_paths[original_name]
        self.image_axis.clear()
        self.image_axis.axis("off")
        try:
            self.image_axis.imshow(mpimg.imread(current_path))
        except (OSError, SyntaxError, ValueError) as error:
            self.image_axis.text(
                0.5, 0.5, f"Could not display image:\n{error}", ha="center", va="center"
            )

        label = self.drafts.get(original_name, self.labels[original_name])
        self.label_box.set_val(label)
        self.figure.suptitle(
            f"{self.index + 1}/{len(self.images)}  {current_path.name}"
        )
        self.status.set_text("Type a class label, then choose Label + Next.")
        self._refresh_groups()
        self.figure.canvas.draw_idle()

    def _refresh_groups(self) -> None:
        groups: dict[str, list[str]] = {}
        unlabeled: list[str] = []
        for original_name in self.images:
            label = self.labels[original_name]
            filename = self.current_paths[original_name].name
            if label:
                groups.setdefault(label, []).append(filename)
            else:
                unlabeled.append(filename)

        lines = ["GROUPS"]
        for label in sorted(groups, key=natural_sort_key):
            lines.append(f"\n{label} ({len(groups[label])})")
            lines.extend(f"  {filename}" for filename in groups[label])
        lines.append(f"\nUnlabeled ({len(unlabeled)})")
        lines.extend(f"  {filename}" for filename in unlabeled)
        self.group_text.set_text("\n".join(lines))

    def _write_manifest(self, records: dict[str, dict[str, str]]) -> Path:
        temporary_path = self.manifest_path.with_name(
            f"{self.manifest_path.name}.tmp"
        )
        temporary_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return temporary_path

    def _apply_and_next(self, _text: str | None = None) -> None:
        if not self.images:
            return

        original_name = self.images[self.index]
        try:
            clean_label = label_slug(self.label_box.text)
            original_path = Path(original_name)
            target_path = self.image_dir / (
                f"{original_path.stem}_{clean_label}{original_path.suffix}"
            )
            current_path = self.current_paths[original_name]
            if target_path.exists() and target_path != current_path:
                raise FileExistsError(f"Target already exists: {target_path.name}")

            updated_records = dict(self.records)
            updated_records[original_name] = {
                "filename": target_path.name,
                "label": self.label_box.text.strip(),
            }
            temporary_path = self._write_manifest(updated_records)
            renamed = False
            try:
                if current_path != target_path:
                    current_path.rename(target_path)
                    renamed = True
                temporary_path.replace(self.manifest_path)
            except OSError:
                if renamed:
                    target_path.rename(current_path)
                raise
            finally:
                temporary_path.unlink(missing_ok=True)

            self.records = updated_records
            self.current_paths[original_name] = target_path
            self.labels[original_name] = self.label_box.text.strip()
            self.drafts.pop(original_name, None)
            self._move(1)
        except (OSError, ValueError) as error:
            self.status.set_text(f"Could not label image: {error}")
            self.figure.canvas.draw_idle()


def main() -> None:
    image_dir = Path(__file__).resolve().parents[1] / "test_imgs" / "obb_crops"
    if not image_dir.is_dir():
        raise SystemExit(f"Image directory does not exist: {image_dir}")

    labeler = ImageLabeler(image_dir)
    plt.show()


if __name__ == "__main__":
    main()