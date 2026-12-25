from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles

from video_qa import analyze_video
from object_tracking import track_video

import tempfile
import os
import shutil
import uuid


app = FastAPI()

# Create a directory for generated videos and heatmaps.
os.makedirs("outputs", exist_ok=True)

# Allow the frontend to retrieve files from this directory.
app.mount(
    "/outputs",
    StaticFiles(directory="outputs"),
    name="outputs"
)


@app.get("/")
def home():
    return {"message": "VisionGuard API is running"}


@app.post("/analyze")
def analyze(
    file: UploadFile = File(...),
    question: str = Form(...)
):

    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an MP4 video"
        )

    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question"
        )

    with tempfile.TemporaryDirectory() as temp_dir:

        video_path = os.path.join(temp_dir, "video.mp4")

        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Generate a unique identifier for this analysis.
        analysis_id = uuid.uuid4().hex

        # Construct unique output filenames.
        video_name = f"{analysis_id}.mp4"
        heatmap_name = f"{analysis_id}.png"

        # Construct the actual output file paths.
        output_path = os.path.join("outputs", video_name)
        heatmap_path = os.path.join("outputs", heatmap_name)

        try:

            # Perform semantic search and question answering.
            results = analyze_video(
                video_path,
                question,
                file.filename
            )

            # Perform detection, tracking and activity analysis.
            tracking = track_video(
                video_path,
                output_path,
                heatmap_path
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error)
            )

        # Add tracking information to our existing results.
        results["tracking"] = tracking

        # Add the URLs of the generated files.
        results["annotated_video"] = f"/outputs/{video_name}"
        results["heatmap"] = f"/outputs/{heatmap_name}"

        return results