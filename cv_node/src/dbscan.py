import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from hdbscan import HDBSCAN
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PACKAGE_DIR / "data.txt"
CROP_DIR = PACKAGE_DIR / "test_imgs" / "crops"
LABELS_PATH = CROP_DIR / ".classify_labels.json"
PLOT_PATH = PACKAGE_DIR / "dbscan_plot_leaf.png"
CLUSTER_SHEETS_DIR = PACKAGE_DIR / "dbscan_cluster_bins"

MIN_CLUSTER_SIZE_VALUES = (3, 4, 5, 6, 8, 10, 12, 15, 20)
MIN_SAMPLES_VALUES: tuple[int | None, ...] = (None, 1, 2, 3, 5, 8, 10)
CLUSTER_SELECTION_METHOD = "leaf"
SAMPLES_PATTERN = re.compile(
    r": screw (\d+), length/width=([-+]?\d*\.?\d+), "
    r"brightness=([-+]?\d*\.?\d+), crop=(.+)$"
)


def load_dataset() -> tuple[np.ndarray, list[str], list[Path], np.ndarray]:
    try:
        manifest = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read crop labels from {LABELS_PATH}: {error}") from error

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid crop label manifest: {LABELS_PATH}")

    feature_rows: list[tuple[float, float]] = []
    sample_names: list[str] = []
    crop_paths: list[Path] = []
    human_labels: list[str | None] = []

    try:
        lines = DATA_PATH.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"Could not read feature data from {DATA_PATH}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        match = SAMPLES_PATTERN.search(line)
        if not match:
            if line.strip():
                raise ValueError(f"Could not parse {DATA_PATH}:{line_number}: {line}")
            continue

        source_name = Path(line.split(": screw ", 1)[0]).name
        screw_number = match.group(1)
        ratio = float(match.group(2))
        brightness = float(match.group(3))
        original_crop_name = Path(match.group(4).strip()).name
        record = manifest.get(original_crop_name)

        if record is not None and (
            not isinstance(record, dict)
            or not isinstance(record.get("filename"), str)
            or not isinstance(record.get("label"), str)
        ):
            raise ValueError(f"Invalid crop label entry for {original_crop_name}")

        current_crop_name = (
            record["filename"] if record is not None else original_crop_name
        )
        crop_path = CROP_DIR / current_crop_name
        if not crop_path.is_file():
            raise FileNotFoundError(f"Crop image not found: {crop_path}")

        feature_rows.append((ratio, brightness))
        sample_names.append(f"{source_name} #{screw_number}")
        crop_paths.append(crop_path)
        human_labels.append(record["label"] if record is not None else None)

    if not feature_rows:
        raise ValueError(f"No valid samples found in {DATA_PATH}")
    if not any(label is not None for label in human_labels):
        raise ValueError(f"No labeled crop samples found in {LABELS_PATH}")

    return (
        np.asarray(feature_rows, dtype=float),
        sample_names,
        crop_paths,
        np.asarray(human_labels, dtype=object),
    )


def score_clustering(
    human_labels: np.ndarray, predicted_labels: np.ndarray
) -> dict[str, int | float]:
    labeled = np.fromiter(
        (label is not None for label in human_labels),
        dtype=bool,
        count=len(human_labels),
    )
    truth = human_labels[labeled]
    predicted = predicted_labels[labeled]
    if not len(truth):
        raise ValueError("No labeled samples are available for benchmarking")

    classes = sorted(set(truth))
    clusters = sorted(set(predicted) - {-1})
    contingency = np.zeros((len(classes), len(clusters)), dtype=int)
    for class_index, class_name in enumerate(classes):
        for cluster_index, cluster_id in enumerate(clusters):
            contingency[class_index, cluster_index] = np.count_nonzero(
                (truth == class_name) & (predicted == cluster_id)
            )

    if contingency.size:
        class_indices, cluster_indices = linear_sum_assignment(-contingency)
        correct = int(contingency[class_indices, cluster_indices].sum())
    else:
        correct = 0

    labeled_count = len(truth)
    error_count = labeled_count - correct
    noise_count = int(np.count_nonzero(predicted == -1))
    return {
        "error_count": error_count,
        "error_rate": error_count / labeled_count,
        "labeled_count": labeled_count,
        "noise_count": noise_count,
        "noise_rate": noise_count / labeled_count,
        "cluster_count": len(clusters),
    }


def benchmark_parameters(
    features: np.ndarray, human_labels: np.ndarray
) -> tuple[
    dict[str, int | float | None],
    list[dict[str, int | float | None]],
]:
    results: list[dict[str, int | float | None]] = []
    for min_cluster_size in MIN_CLUSTER_SIZE_VALUES:
        for min_samples in MIN_SAMPLES_VALUES:
            predicted = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_method=CLUSTER_SELECTION_METHOD,
            ).fit_predict(features)
            metrics = score_clustering(human_labels, predicted)
            results.append(
                {
                    "min_cluster_size": min_cluster_size,
                    "min_samples": min_samples,
                    **metrics,
                }
            )

    best = min(
        results,
        key=lambda result: (
            result["error_rate"],
            result["noise_count"],
            result["cluster_count"],
            result["min_cluster_size"],
            -1 if result["min_samples"] is None else result["min_samples"],
        ),
    )
    return best, results


def print_benchmark(
    best: dict[str, int | float | None],
    results: list[dict[str, int | float | None]],
    total_samples: int,
    human_labels: np.ndarray,
) -> None:
    labeled_count = int(best["labeled_count"])
    unlabeled_count = total_samples - labeled_count
    label_counts = {
        label: int(np.count_nonzero(human_labels == label))
        for label in sorted(set(human_labels) - {None})
    }
    print(f"Feature rows clustered: {total_samples}")
    print(f"Labeled crop rows scored: {labeled_count}")
    print(f"Unlabeled crop rows excluded from error score: {unlabeled_count}")
    print(f"Ground-truth label counts: {label_counts}")
    print(
        "Error metric: one-to-one cluster/class matching on these labeled rows; "
        "noise counts as an error (in-sample agreement, not held-out accuracy)."
    )
    print(
        "Best grid result: "
        f"min_cluster_size={best['min_cluster_size']}, "
        f"min_samples={best['min_samples']}, "
        f"method={CLUSTER_SELECTION_METHOD}, "
        f"error={best['error_rate']:.2%} "
        f"({best['error_count']}/{labeled_count}), "
        f"noise={best['noise_count']}/{labeled_count} "
        f"({best['noise_rate']:.2%}), "
        f"clusters={best['cluster_count']}"
    )
    print(
        "Top parameter settings "
        "(error, min_cluster_size, min_samples, noise, clusters):"
    )
    for result in sorted(
        results,
        key=lambda item: (
            item["error_rate"],
            item["noise_count"],
            item["cluster_count"],
            item["min_cluster_size"],
            -1 if item["min_samples"] is None else item["min_samples"],
        ),
    )[:10]:
        print(
            f"  {result['error_rate']:.2%}, "
            f"min_cluster_size={result['min_cluster_size']}, "
            f"min_samples={result['min_samples']}, "
            f"noise={result['noise_count']}, clusters={result['cluster_count']}"
        )


def plot_results(
    raw_features: np.ndarray,
    human_labels: np.ndarray,
    predicted_labels: np.ndarray,
    best: dict[str, int | float | None],
    results: list[dict[str, int | float | None]],
) -> plt.Figure:
    figure, (data_axis, benchmark_axis) = plt.subplots(
        1,
        2,
        figsize=(15, 7),
        gridspec_kw={"width_ratios": (1.25, 1)},
    )
    cluster_ids = sorted(set(predicted_labels) - {-1})
    color_map = plt.get_cmap("tab20")
    cluster_colors = {
        cluster_id: color_map(index % color_map.N)
        for index, cluster_id in enumerate(cluster_ids)
    }
    classes = sorted(label for label in set(human_labels) if label is not None)
    marker_options = ("o", "s", "^", "D", "P", "v", "<", ">", "h", "*")
    class_markers = {
        class_name: marker_options[index % len(marker_options)]
        for index, class_name in enumerate(classes)
    }

    for cluster_id in cluster_ids:
        for class_name in classes + [None]:
            members = predicted_labels == cluster_id
            members &= human_labels == class_name
            if np.any(members):
                marker = class_markers.get(class_name, "X")
                data_axis.scatter(
                    raw_features[members, 0],
                    raw_features[members, 1],
                    color=cluster_colors[cluster_id],
                    marker=marker,
                    s=48,
                    alpha=0.85,
                )

    noise = predicted_labels == -1
    if np.any(noise):
        data_axis.scatter(
            raw_features[noise, 0],
            raw_features[noise, 1],
            color="black",
            marker="x",
            s=55,
            label="Noise",
        )

    data_axis.set_xlabel("Length / width ratio")
    data_axis.set_ylabel("Brightness")
    data_axis.set_title(f"All {len(raw_features)} crop samples")
    data_axis.grid(True, alpha=0.25)

    cluster_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=cluster_colors[cluster_id],
            label=f"Cluster {cluster_id}",
        )
        for cluster_id in cluster_ids
    ]
    if np.any(noise):
        cluster_handles.append(
            Line2D([], [], marker="x", linestyle="None", color="black", label="Noise")
        )
    class_handles = [
        Line2D(
            [],
            [],
            marker=class_markers[class_name],
            linestyle="None",
            color="black",
            label=f"Class {class_name}",
        )
        for class_name in classes
    ]
    if any(label is None for label in human_labels):
        class_handles.append(
            Line2D(
                [],
                [],
                marker="X",
                linestyle="None",
                color="black",
                label="Unlabeled",
            )
        )
    cluster_legend = data_axis.legend(
        handles=cluster_handles,
        title="Cluster color",
        loc="upper left",
        fontsize=8,
    )
    data_axis.add_artist(cluster_legend)
    data_axis.legend(
        handles=class_handles,
        title="Manual label marker",
        loc="upper right",
        fontsize=8,
    )

    error_matrix = np.asarray(
        [
            [
                next(
                    float(result["error_rate"])
                    for result in results
                    if result["min_cluster_size"] == min_cluster_size
                    and result["min_samples"] == min_samples
                )
                * 100
                for min_cluster_size in MIN_CLUSTER_SIZE_VALUES
            ]
            for min_samples in MIN_SAMPLES_VALUES
        ]
    )
    image = benchmark_axis.imshow(
        error_matrix,
        aspect="auto",
        origin="lower",
        cmap="viridis_r",
    )
    benchmark_axis.set_yticks(
        np.arange(len(MIN_SAMPLES_VALUES)),
        labels=[
            "auto" if value is None else str(value)
            for value in MIN_SAMPLES_VALUES
        ],
    )
    benchmark_axis.set_xticks(
        np.arange(len(MIN_CLUSTER_SIZE_VALUES)),
        labels=[str(value) for value in MIN_CLUSTER_SIZE_VALUES],
    )
    benchmark_axis.set_xlabel("min_cluster_size")
    benchmark_axis.set_ylabel("min_samples")
    benchmark_axis.set_title(
        f"Best-mapped error rate ({CLUSTER_SELECTION_METHOD})"
    )
    for row in range(len(MIN_SAMPLES_VALUES)):
        for column in range(len(MIN_CLUSTER_SIZE_VALUES)):
            benchmark_axis.text(
                column,
                row,
                f"{error_matrix[row, column]:.0f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if error_matrix[row, column] > 45 else "black",
            )
    best_row = MIN_SAMPLES_VALUES.index(best["min_samples"])
    best_column = MIN_CLUSTER_SIZE_VALUES.index(int(best["min_cluster_size"]))
    benchmark_axis.add_patch(
        Rectangle(
            (best_column - 0.5, best_row - 0.5),
            1,
            1,
            fill=False,
            edgecolor="red",
            linewidth=2,
        )
    )
    figure.colorbar(image, ax=benchmark_axis, label="Error rate (%)")
    figure.suptitle(
        f"HDBSCAN best: min_cluster_size={best['min_cluster_size']}, "
        f"min_samples={best['min_samples']}, "
        f"error={best['error_rate']:.2%} "
        f"({best['error_count']}/{best['labeled_count']} labeled); "
        f"{len(raw_features) - int(best['labeled_count'])} unlabeled samples excluded"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return figure


def save_cluster_sheets(
    labels: np.ndarray,
    sample_names: list[str],
    raw_features: np.ndarray,
    crop_paths: list[Path],
    human_labels: np.ndarray,
) -> None:
    if not (
        len(sample_names)
        == len(raw_features)
        == len(crop_paths)
        == len(labels)
        == len(human_labels)
    ):
        raise ValueError(
            "Sample names, features, crop paths, labels, and manual labels must align"
        )

    CLUSTER_SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    columns = 4
    per_page = 20

    for cluster_id in sorted(set(labels)):
        members = np.flatnonzero(labels == cluster_id)
        group_name = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
        file_stem = "noise" if cluster_id == -1 else f"cluster_{cluster_id:02d}"

        for start in range(0, len(members), per_page):
            page_members = members[start : start + per_page]
            rows = math.ceil(len(page_members) / columns)
            figure, axes = plt.subplots(
                rows, columns, figsize=(16, 4 * rows), squeeze=False
            )
            for axis in axes.flat:
                axis.axis("off")

            for axis, index in zip(axes.flat, page_members):
                with Image.open(crop_paths[index]) as crop:
                    axis.imshow(crop.copy())
                label = "unlabeled" if human_labels[index] is None else human_labels[index]
                axis.set_title(
                    f"{sample_names[index]} | class {label}\n"
                    f"L/W {raw_features[index, 0]:.2f} | "
                    f"B {raw_features[index, 1]:.1f}",
                    fontsize=8,
                )

            page = start // per_page + 1
            figure.suptitle(f"{group_name} - page {page}")
            figure.tight_layout(rect=(0, 0, 1, 0.96))
            suffix = f"_page_{page:02d}" if len(members) > per_page else ""
            figure.savefig(CLUSTER_SHEETS_DIR / f"{file_stem}{suffix}.png", dpi=150)
            plt.close(figure)

    print(f"Saved grouped crop sheets to {CLUSTER_SHEETS_DIR}")


def main() -> None:
    raw_features, sample_names, crop_paths, human_labels = load_dataset()
    features = StandardScaler().fit_transform(raw_features)
    best, results = benchmark_parameters(features, human_labels)
    best_min_samples = best["min_samples"]
    if best_min_samples is not None:
        best_min_samples = int(best_min_samples)
    labels = HDBSCAN(
        min_cluster_size=int(best["min_cluster_size"]),
        min_samples=best_min_samples,
        cluster_selection_method=CLUSTER_SELECTION_METHOD,
    ).fit_predict(features)

    print_benchmark(best, results, len(raw_features), human_labels)
    figure = plot_results(raw_features, human_labels, labels, best, results)
    figure.savefig(PLOT_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved HDBSCAN plot to {PLOT_PATH}")
    save_cluster_sheets(
        labels, sample_names, raw_features, crop_paths, human_labels
    )
    plt.show()


if __name__ == "__main__":
    main()
