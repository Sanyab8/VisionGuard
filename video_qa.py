import torch
from transformers import CLIPModel, CLIPProcessor
from transformers import BlipProcessor, BlipForQuestionAnswering
import cv2
import faiss
import numpy as np
import base64

from db import create_tables, add_video, save_answer


model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)
model.eval()

blip_name = "Salesforce/blip-vqa-base"

blip_processor = BlipProcessor.from_pretrained(blip_name)
blip_model = BlipForQuestionAnswering.from_pretrained(blip_name)
blip_model.eval()


def analyze_video(video_path, question, filename):

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError("Could not read video FPS")

    frame_interval = max(1, round(fps))

    frames = []
    timestamps = []
    frame_index = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index % frame_interval == 0:
            frames.append(frame)
            timestamps.append(frame_index / fps)

        frame_index += 1

    cap.release()

    if not frames:
        raise ValueError("No frames extracted")

    create_tables()
    video_id = add_video(filename, fps, len(frames))

    image_embeddings = []

    with torch.no_grad():
        for frame in frames:

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            inputs = processor(
                images=rgb_frame,
                return_tensors="pt"
            )

            features = model.get_image_features(**inputs)

            if not torch.is_tensor(features):
                features = features.pooler_output

            image_embeddings.append(features)

    image_embeddings = torch.cat(image_embeddings, dim=0)

    image_vectors = image_embeddings.cpu().numpy().astype(np.float32)

    faiss.normalize_L2(image_vectors)

    dimension = image_vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(image_vectors)

    text_inputs = processor(
        text=[question],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        text_embedding = model.get_text_features(**text_inputs)

        if not torch.is_tensor(text_embedding):
            text_embedding = text_embedding.pooler_output

    query_vector = text_embedding.cpu().numpy().astype(np.float32)

    faiss.normalize_L2(query_vector)

    k = min(3, index.ntotal)

    scores, indices = index.search(query_vector, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        frame = frames[idx]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        blip_inputs = blip_processor(
            images=rgb_frame,
            text=question,
            return_tensors="pt"
        )

        with torch.no_grad():
            output = blip_model.generate(**blip_inputs)

        answer = blip_processor.decode(
            output[0],
            skip_special_tokens=True
        )

        save_answer(
            video_id,
            question,
            answer,
            float(timestamps[idx]),
            float(score)
        )

        success, buffer = cv2.imencode(".jpg", frame)

        image_string = ""

        if success:
            image_string = base64.b64encode(buffer.tobytes()).decode("utf-8")

        results.append({
            "timestamp": float(timestamps[idx]),
            "similarity": float(score),
            "answer": answer,
            "image": image_string
        })

    return {
        "video_id": video_id,
        "question": question,
        "results": results
    }