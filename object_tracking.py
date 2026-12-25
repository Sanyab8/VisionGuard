import cv2
import numpy as np
from ultralytics import YOLO
import os
import subprocess
import imageio_ffmpeg


def track_video(video_path, output_path, heatmap_path):

    # Load YOLO with fresh tracking state for this video.
    model = YOLO("yolo11n.pt")

    # Open the uploaded video.
    cap = cv2.VideoCapture(video_path)

    # Retrieve the video's frame rate and dimensions.
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Reject a video we cannot read correctly.
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video")

    # Create a path for the intermediate annotated video.
    raw_path = os.path.join(
        os.path.dirname(video_path),
        "tracked_raw.mp4"
    )

    # Select the video encoding format.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Create an object that writes video frames to disk.
    writer = cv2.VideoWriter(
        raw_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise ValueError("Could not create annotated video")

    # Store each object's movement history.
    trajectories = {}

    # Store each tracking ID and its detected category.
    tracked_objects = {}

    # Create a NumPy array for accumulated activity.
    heatmap = np.zeros((height, width), dtype=np.float32)

    try:
        while True:

            # Read the next video frame.
            success, frame = cap.read()

            if not success:
                break

            # Detect objects and maintain their tracking IDs.
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )

            # Draw YOLO's bounding boxes and labels.
            annotated_frame = results[0].plot()

            for box in results[0].boxes:

                # Skip objects that have no tracking ID.
                if box.id is None:
                    continue

                track_id = int(box.id.item())

                # Retrieve the object's predicted category.
                class_id = int(box.cls.item())
                class_name = model.names[class_id]

                # Retrieve the bounding box coordinates.
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Calculate the center of the bounding box.
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                # Initialize history for newly tracked objects.
                if track_id not in trajectories:

                    trajectories[track_id] = []

                    tracked_objects[track_id] = class_name

                # Store the object's current position.
                trajectories[track_id].append(
                    (center_x, center_y)
                )

                # Record activity within the image boundaries.
                if 0 <= center_x < width and 0 <= center_y < height:
                    heatmap[center_y, center_x] += 1

            # Draw each object's movement history.
            for track_id, points in trajectories.items():

                for i in range(1, len(points)):

                    cv2.line(
                        annotated_frame,
                        points[i - 1],
                        points[i],
                        (0, 255, 0),
                        2
                    )

            # Save the annotated frame into our output video.
            writer.write(annotated_frame)

    finally:

        # Close the video reader and writer.
        cap.release()
        writer.release()

    # Smooth the activity map.
    blurred = cv2.GaussianBlur(heatmap, (51, 51), 0)

    # Convert the values to the image range of 0–255.
    normalized = cv2.normalize(
        blurred, None, 0, 255, cv2.NORM_MINMAX
    )

    normalized = normalized.astype(np.uint8)

    # Apply heatmap colors.
    colored_heatmap = cv2.applyColorMap(
        normalized, cv2.COLORMAP_JET
    )

    # Save the heatmap as an image file.
    if not cv2.imwrite(heatmap_path, colored_heatmap):
        raise ValueError("Could not save heatmap")

    # Convert the temporary video to browser-compatible H.264.
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel", "error",
        "-i", raw_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-an",
        output_path
    ], check=True)

    # Count the tracked objects in each category.
    class_counts = {}

    for class_name in tracked_objects.values():

        if class_name not in class_counts:
            class_counts[class_name] = 0

        class_counts[class_name] += 1

    # Return our object analysis statistics.
    return {
        "total_objects": len(tracked_objects),
        "class_counts": class_counts,
        "trajectories": trajectories
    }