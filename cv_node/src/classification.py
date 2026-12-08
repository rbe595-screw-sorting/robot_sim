#!/usr/bin/env python3

import time
from collections import defaultdict, deque

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from std_msgs.msg import Int32MultiArray

from message_filters import Subscriber, ApproximateTimeSynchronizer

from screw_sorting_interfaces.msg import ScrewDetection, ScrewDetectionArray
from screw_sorting_interfaces.srv import SaveTrack

from sklearn.preprocessing import StandardScaler
import hdbscan
from std_srvs.srv import Trigger

from pathlib import Path
import yaml


class ScrewClassification(Node):

    def __init__(self):
        super().__init__('screw_classification')

        self.declare_parameter('cluster_init_file', '/home/lankford/Documents/VisionBasedRoboticManipulation/ScrewSorting/workspace/cv_node/weights/cluster_init.yaml')

        cluster_init_file = self.get_parameter(
            'cluster_init_file'
        ).value

        self.bridge = CvBridge()

        self.annotated_pub = self.create_publisher(
            Image,
            '/screw_classification/annotated_image',
            10
)
        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        self.declare_parameter('min_cluster_size', 3)
        self.declare_parameter('min_samples', 2)
        self.declare_parameter('max_samples_per_track', 30)
        self.declare_parameter('track_timeout', 3.0)
        self.declare_parameter('debug', False)

        self.min_cluster_size = self.get_parameter(
            'min_cluster_size'
        ).value

        self.min_samples = self.get_parameter(
            'min_samples'
        ).value

        self.max_samples = self.get_parameter(
            'max_samples_per_track'
        ).value

        self.track_timeout = self.get_parameter(
            'track_timeout'
        ).value

        self.debug = self.get_parameter('debug').value


        self.save_clusters_srv = self.create_service(
            Trigger,
            '/screw_classification/save_clusters',
            self.save_clusters_callback
        )

        # persistent_id -> list of feature observations
        self.persistent_features = {}

        # persistent_id -> currently associated camera track_id
        # None means the original camera track is no longer active.
        self.persistent_track_ids = {}

        self.next_persistent_id = 0
        # cluster_id -> initial feature observations
        self.initial_cluster_observations = {}

        # --------------------------------------------------
        # Services
        # --------------------------------------------------

        self.save_track_srv = self.create_service(
            SaveTrack,
            '/screw_classification/save_track',
            self.save_track_callback
        )

        # --------------------------------------------------
        # State
        # --------------------------------------------------

        self.bridge = CvBridge()

        # track_id -> feature observations
        self.track_features = defaultdict(
            lambda: deque(maxlen=self.max_samples)
        )

        # track_id -> last observation time
        self.last_seen = {}

        # track_id -> cluster assignment
        self.cluster_labels = {}

        # --------------------------------------------------
        # Subscribers
        # --------------------------------------------------

        self.image_sub = Subscriber(
            self,
            Image,
            '/camera/camera/color/image_raw'
        )

        self.detection_sub = Subscriber(
            self,
            ScrewDetectionArray,
            '/screw_detections'
        )

        self.sync = ApproximateTimeSynchronizer(
            [self.image_sub, self.detection_sub],
            queue_size=10,
            slop=0.1
        )

        self.sync.registerCallback(self.process_frame)

        # --------------------------------------------------
        # Publishers
        # --------------------------------------------------

        self.cluster_pub = self.create_publisher(
            Int32MultiArray,
            '/screw_clusters',
            10
        )

        self.get_logger().info(
            'Screw classification node initialized'
        )

        self.stable_cluster_centroids = {}
        self.next_cluster_id = 0

        self.cluster_feature_scales = np.array(
            [0.5, 40.0, 40.0, 40.0, 40.0],
            dtype=np.float32
        )

        self.cluster_match_threshold = 3.0

        self.cluster_names = {}

        if cluster_init_file:
            self.load_initial_clusters(cluster_init_file)

    # ======================================================
    # Image processing
    # ======================================================

    def save_clusters_callback(self, request, response):
        try:
            self.save_clusters_to_yaml(
                self.get_parameter('cluster_init_file').value
            )

            response.success = True
            response.message = 'Current classified screw features saved to YAML.'

        except Exception as e:
            response.success = False
            response.message = f'Failed to save clusters: {e}'

            self.get_logger().error(response.message)

        return response
    def save_clusters_to_yaml(self, filepath):
        filepath = Path(filepath).expanduser()

        clusters = {}

        for track_id, cluster_id in self.cluster_labels.items():
            if cluster_id == -1:
                continue

            if track_id not in self.track_features:
                continue

            if cluster_id not in clusters:
                clusters[cluster_id] = []

            clusters[cluster_id].extend(
                sample.tolist()
                for sample in self.track_features[track_id]
            )

        data = {
            'version': 1,
            'feature_order': [
                'aspect_ratio',
                'brightness',
                'blue',
                'green',
                'red'
            ],
            'clusters': [
                {
                    'id': int(cluster_id),
                    'name': self.cluster_names.get(
                        cluster_id,
                        f'cluster_{cluster_id}'
                    ),
                    'observations': observations
                }
                for cluster_id, observations in sorted(clusters.items())
            ]
        }

        filepath.parent.mkdir(parents=True, exist_ok=True)

        with filepath.open('w') as f:
            yaml.safe_dump(data, f, sort_keys=False)

        self.get_logger().info(
            f'Saved {sum(len(c["observations"]) for c in data["clusters"])} '
            f'observations across {len(clusters)} clusters to {filepath}'
        )
    def assign_to_nearest_centroid(self, features):
        labels = []

        if not self.stable_cluster_centroids:
            return [-1] * len(features)

        cluster_ids = list(self.stable_cluster_centroids.keys())

        centroids = np.array([
            self.stable_cluster_centroids[cid]
            for cid in cluster_ids
        ])

        distances = np.linalg.norm(
            (features[:, None, :] - centroids[None, :, :])
            / self.cluster_feature_scales,
            axis=2
        )

        for row in distances:
            nearest_idx = np.argmin(row)
            nearest_distance = row[nearest_idx]

            if nearest_distance <= self.cluster_match_threshold:
                labels.append(cluster_ids[nearest_idx])
            else:
                labels.append(-1)

        return labels
    def load_initial_clusters(self, filepath):
        filepath = Path(filepath).expanduser()

        if not filepath.exists():
            self.get_logger().error(
                f"Cluster initialization file does not exist: {filepath}"
            )
            return

        try:
            with filepath.open('r') as f:
                data = yaml.safe_load(f)

            if not isinstance(data, dict):
                raise ValueError("YAML root must be a dictionary")

            clusters = data.get('clusters', [])

            if not isinstance(clusters, list):
                raise ValueError("'clusters' must be a list")

            loaded_count = 0

            for cluster in clusters:
                cluster_id = int(cluster['id'])
                observations = np.asarray(
                    cluster['observations'],
                    dtype=np.float32
                )

                if observations.ndim != 2 or observations.shape[1] != 5:
                    raise ValueError(
                        f"Cluster {cluster_id} observations must have "
                        "shape (N, 5)"
                    )

                if len(observations) == 0:
                    raise ValueError(
                        f"Cluster {cluster_id} has no observations"
                    )

                if not np.all(np.isfinite(observations)):
                    raise ValueError(
                        f"Cluster {cluster_id} contains invalid feature values"
                    )

                if cluster_id in self.stable_cluster_centroids:
                    raise ValueError(
                        f"Duplicate cluster ID: {cluster_id}"
                    )

                # Initialize this cluster using its median observation.
                self.initial_cluster_observations[cluster_id] = observations

                centroid = np.median(observations, axis=0)
                self.stable_cluster_centroids[cluster_id] = centroid

                self.cluster_names[cluster_id] = cluster.get(
                    'name',
                    f'cluster_{cluster_id}'
                )

                self.next_cluster_id = max(
                    self.next_cluster_id,
                    cluster_id + 1
                )

                loaded_count += 1

                self.get_logger().info(
                    f"Loaded cluster {cluster_id} "
                    f"({self.cluster_names[cluster_id]}): "
                    f"{len(observations)} observations"
                )

            self.get_logger().info(
                f"Initialized {loaded_count} clusters from {filepath}"
            )

        except Exception as e:
            self.get_logger().error(
                f"Failed to load cluster initialization file: {e}"
            )
    def assign_stable_cluster_ids(self, labels, track_ids, features):

        from scipy.optimize import linear_sum_assignment

        # Find newly discovered clusters (ignore noise)
        new_cluster_ids = [
            label for label in np.unique(labels)
            if label != -1
        ]

        if not new_cluster_ids:
            return {}

        # Calculate centroid of each new cluster
        new_centroids = {}

        for cluster_id in new_cluster_ids:

            members = features[labels == cluster_id]

            new_centroids[cluster_id] = np.median(
                members,
                axis=0
            )

        # No previous clusters: assign new IDs
        if not self.stable_cluster_centroids:

            mapping = {}

            for cluster_id in new_cluster_ids:

                stable_id = self.next_cluster_id
                self.next_cluster_id += 1

                mapping[cluster_id] = stable_id

                self.stable_cluster_centroids[stable_id] = (
                    new_centroids[cluster_id].copy()
                )

            return mapping

        # --------------------------------------------------
        # Match new clusters against previous clusters
        # --------------------------------------------------

        old_ids = list(self.stable_cluster_centroids.keys())

        old_centroids = np.array([
            self.stable_cluster_centroids[cid]
            for cid in old_ids
        ])

        current_centroids = np.array([
            new_centroids[cid]
            for cid in new_cluster_ids
        ])

        # Normalize distances using fixed feature scales
        distances = np.linalg.norm(
            (
                old_centroids[:, None, :]
                - current_centroids[None, :, :]
            ) / self.cluster_feature_scales,
            axis=2
        )

        # Find globally optimal one-to-one assignments
        old_indices, new_indices = linear_sum_assignment(distances)

        mapping = {}
        matched_new = set()

        for old_idx, new_idx in zip(old_indices, new_indices):

            distance = distances[old_idx, new_idx]

            if distance > self.cluster_match_threshold:
                continue

            stable_id = old_ids[old_idx]
            temporary_id = new_cluster_ids[new_idx]

            mapping[temporary_id] = stable_id
            matched_new.add(temporary_id)

            # Gradually update the stored centroid
            alpha = 0.2

            self.stable_cluster_centroids[stable_id] = (
                (1.0 - alpha) * old_centroids[old_idx]
                + alpha * current_centroids[new_idx]
            )

        # Assign new IDs to unmatched clusters
        for cluster_id in new_cluster_ids:

            if cluster_id in matched_new:
                continue

            stable_id = self.next_cluster_id
            self.next_cluster_id += 1

            mapping[cluster_id] = stable_id

            self.stable_cluster_centroids[stable_id] = (
                new_centroids[cluster_id].copy()
            )

        return mapping
    
    def save_track_callback(self, request, response):

        track_id = request.track_id

        if track_id not in self.track_features:
            response.success = False
            response.message = f'Track {track_id} has no observations'
            response.persistent_id = -1
            return response

        samples = list(self.track_features[track_id])

        if not samples:
            response.success = False
            response.message = f'Track {track_id} has no valid features'
            response.persistent_id = -1
            return response

        persistent_id = self.next_persistent_id
        self.next_persistent_id += 1

        # Copy observations into persistent storage
        self.persistent_features[persistent_id] = [
            sample.copy() for sample in samples
        ]

        # Associate this persistent sample with its current camera track
        self.persistent_track_ids[persistent_id] = track_id

        response.success = True
        response.message = (
            f'Saved track {track_id} as persistent sample {persistent_id}'
        )
        response.persistent_id = persistent_id

        self.get_logger().info(response.message)

        self.cluster_tracks()

        return response

    def annotate_image(self, image, detections, cluster_labels):
        annotated = image.copy()

        colors = [
            (0, 255, 0),
            (255, 0, 0),
            (0, 165, 255),
            (255, 0, 255),
            (255, 255, 0),
            (0, 255, 255),
            (128, 0, 255),
            (255, 128, 0),
        ]

        for detection in detections:
            track_id = detection.track_id

            # Get cluster assignment
            cluster_id = cluster_labels.get(track_id, -1)

            # Convert flattened corners into polygon
            corners = np.array(
                detection.corners,
                dtype=np.float32
            ).reshape(4, 2).astype(np.int32)

            # Choose color based on cluster
            if cluster_id == -1:
                color = (128, 128, 128)
                label = f"ID {track_id}: Noise"
            else:
                color = colors[cluster_id % len(colors)]
                label = f"ID {track_id}: Cluster {cluster_id}"

            # Draw oriented bounding box
            cv2.polylines(
                annotated,
                [corners],
                True,
                color,
                2
            )

            # Label above bounding box
            x = int(np.min(corners[:, 0]))
            y = int(np.min(corners[:, 1])) - 8

            cv2.putText(
                annotated,
                label,
                (x, max(y, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return annotated
    def order_box_points(self, points):
        center = points.mean(axis=0)
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        ordered = points[np.argsort(angles)]
        start = int(np.argmin(ordered.sum(axis=1)))
        return np.roll(ordered, -start, axis=0)
    
    def crop_oriented_box(self, image, gray, points):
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

        ordered = self.order_box_points(local_points)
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
        # Mean grayscale brightness
        brightness = cv2.mean(gray_roi, mask=mask)[0]

        # Mean BGR color inside the oriented bounding box
        mean_color = cv2.mean(image_roi, mask=mask)[:3]

        return crop, tight_mask, length / width, brightness, mean_color


    def process_frame(self, image_msg, detection_msg):

        image = self.bridge.imgmsg_to_cv2(
            image_msg,
            desired_encoding='bgr8'
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        now = time.monotonic()

        # Process every detected screw
        for detection in detection_msg.detections:

            track_id = detection.track_id

            corners = np.asarray(
                detection.corners,
                dtype=np.float32
            ).reshape(4, 2)

            # Crop oriented bounding box
            result = self.crop_oriented_box(
                image,
                gray,
                corners
            )

            if result is None:
                continue

            crop, mask, ratio, brightness, mean_color = result

            # Extract features
            features = np.array([
                ratio,
                brightness,
                mean_color[0],  # Blue
                mean_color[1],  # Green
                mean_color[2],  # Red
            ], dtype=np.float32)

            if not np.all(np.isfinite(features)):
                continue

            # Store features under tracked ID
            self.track_features[track_id].append(features)
            self.last_seen[track_id] = now

            if self.debug:
                self.get_logger().info(
                    f'Track {track_id}: '
                    f'ratio={ratio:.2f}, '
                    f'brightness={brightness:.1f}, '
                    f'BGR=({mean_color[0]:.1f}, '
                    f'{mean_color[1]:.1f}, '
                    f'{mean_color[2]:.1f})'
                )

        # Remove stale tracks
        self.remove_stale_tracks(now)

        # Update clustering
        self.cluster_tracks()

        # Annotate current frame using latest cluster assignments
        annotated = self.annotate_image(
            image,
            detection_msg.detections,
            self.cluster_labels
        )

        # Publish annotated image
        annotated_msg = self.bridge.cv2_to_imgmsg(
            annotated,
            encoding='bgr8'
        )

        annotated_msg.header = image_msg.header
        self.annotated_pub.publish(annotated_msg)
        

    # ======================================================
    # Track management
    # ======================================================
    def remove_stale_tracks(self, now):

        expired = [
            track_id
            for track_id, last_seen in self.last_seen.items()
            if now - last_seen > self.track_timeout
        ]

        for track_id in expired:

            self.track_features.pop(track_id, None)
            self.last_seen.pop(track_id, None)

            # Remove association, but NEVER delete persistent features
            for persistent_id, associated_track in self.persistent_track_ids.items():

                if associated_track == track_id:
                    self.persistent_track_ids[persistent_id] = None

            self.cluster_labels.pop(track_id, None)
    # ======================================================
    # Feature aggregation
    # ======================================================

    def aggregate_features(self):

        aggregated_ids = []
        features = []

        # Track IDs currently associated with persistent samples
        associated_tracks = set()

        # --------------------------------------------------
        # Persistent samples
        # --------------------------------------------------

        for persistent_id, persistent_samples in self.persistent_features.items():

            samples = list(persistent_samples)

            track_id = self.persistent_track_ids.get(persistent_id)

            # Include current observations if the associated track is visible
            if track_id is not None and track_id in self.track_features:

                samples.extend(self.track_features[track_id])
                associated_tracks.add(track_id)

                # Use camera track ID while visible
                cluster_key = track_id

            else:
                # Negative IDs identify persistent samples
                cluster_key = -(persistent_id + 1)

            if not samples:
                continue

            aggregated = np.median(
                np.asarray(samples),
                axis=0
            )

            aggregated_ids.append(cluster_key)
            features.append(aggregated)

        # --------------------------------------------------
        # Transient-only tracks
        # --------------------------------------------------

        for track_id, samples in self.track_features.items():

            # Avoid counting a saved track twice
            if track_id in associated_tracks:
                continue

            if not samples:
                continue

            aggregated = np.median(
                np.asarray(samples),
                axis=0
            )

            aggregated_ids.append(track_id)
            features.append(aggregated)

        if not features:
            return [], np.empty((0, 5))

        return aggregated_ids, np.asarray(features)

    # ======================================================
    # HDBSCAN clustering
    # ======================================================

    def cluster_tracks(self):

        track_ids, live_features = self.aggregate_features()

        if len(track_ids) == 0:
            self.cluster_labels = {}
            self.publish_clusters()
            return

        # --------------------------------------------------
        # Build initial dataset and retain known cluster IDs
        # --------------------------------------------------

        initial_features = []
        initial_cluster_ids = []

        for cluster_id, observations in self.initial_cluster_observations.items():

            initial_features.extend(observations)
            initial_cluster_ids.extend(
                [cluster_id] * len(observations)
            )

        if initial_features:
            initial_features = np.asarray(
                initial_features,
                dtype=np.float32
            )

            combined_features = np.vstack([
                initial_features,
                live_features
            ])

        else:
            combined_features = live_features

        # --------------------------------------------------
        # Run HDBSCAN
        # --------------------------------------------------

        if len(combined_features) < self.min_cluster_size:
            self.cluster_labels = {
                track_id: -1 for track_id in track_ids
            }
            self.publish_clusters()
            return

        scaler = StandardScaler()
        normalized = scaler.fit_transform(combined_features)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric='euclidean'
        )

        combined_labels = clusterer.fit_predict(normalized)

        # --------------------------------------------------
        # Associate HDBSCAN clusters with YAML cluster IDs
        # --------------------------------------------------

        label_votes = {}

        for hdbscan_label, known_cluster_id in zip(
            combined_labels[:len(initial_features)],
            initial_cluster_ids
        ):

            if hdbscan_label == -1:
                continue

            if hdbscan_label not in label_votes:
                label_votes[hdbscan_label] = {}

            label_votes[hdbscan_label][known_cluster_id] = (
                label_votes[hdbscan_label].get(known_cluster_id, 0) + 1
            )

        # Each HDBSCAN cluster inherits the most common YAML ID
        hdbscan_to_stable = {}

        for hdbscan_label, votes in label_votes.items():
            hdbscan_to_stable[hdbscan_label] = max(
                votes,
                key=votes.get
            )

        # --------------------------------------------------
        # Classify live screws
        # --------------------------------------------------

        live_labels = combined_labels[len(initial_features):]

        nearest_labels = self.assign_to_nearest_centroid(
            live_features
        )

        self.cluster_labels = {}

        for track_id, hdbscan_label, nearest_label in zip(
            track_ids,
            live_labels,
            nearest_labels
        ):

            if hdbscan_label in hdbscan_to_stable:
                stable_id = hdbscan_to_stable[hdbscan_label]

            else:
                # HDBSCAN noise or an unrecognized cluster:
                # fall back to the YAML reference centroids.
                stable_id = nearest_label

            self.cluster_labels[track_id] = stable_id

        self.publish_clusters()

    # ======================================================
    # Publishing
    # ======================================================

    def publish_clusters(self):

        msg = Int32MultiArray()

        # Flat pairs:
        # [track_id, cluster_id, track_id, cluster_id, ...]

        for track_id, cluster_id in self.cluster_labels.items():

            msg.data.append(int(track_id))
            msg.data.append(int(cluster_id))

        self.cluster_pub.publish(msg)

        if self.debug:

            for track_id, cluster_id in self.cluster_labels.items():

                self.get_logger().info(
                    f'Screw {track_id} -> Cluster {cluster_id}'
                )


def main(args=None):

    rclpy.init(args=args)

    node = ScrewClassification()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()