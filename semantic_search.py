import torch
from transformers import CLIPModel, CLIPProcessor
from transformers import BlipProcessor, BlipForQuestionAnswering
import cv2
import faiss
import numpy as np
from db import create_tables, add_video, save_answer



model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

model.eval()

# Load BLIP
blip_name = "Salesforce/blip-vqa-base"

blip_processor = BlipProcessor.from_pretrained(blip_name)
blip_model = BlipForQuestionAnswering.from_pretrained(blip_name)

blip_model.eval()

# Extract video frames
cap = cv2.VideoCapture("sample.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise SystemExit("Could not determine video FPS")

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
    raise SystemExit("No frames extracted")

create_tables()

video_id = add_video("sample.mp4", fps, len(frames))

print("Video ID:", video_id)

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

# Create FAISS index
image_vectors = image_embeddings.cpu().numpy().astype(np.float32)

faiss.normalize_L2(image_vectors)

dimension = image_vectors.shape[1]
index = faiss.IndexFlatIP(dimension)

index.add(image_vectors)

print("Indexed vectors:", index.ntotal)

# Receive question
question = input("Ask a question about the video: ")

text_inputs = processor(
    text=[question],
    return_tensors="pt",
    padding=True,
    truncation=True
)

# Generate question embedding
with torch.no_grad():
    text_embedding = model.get_text_features(**text_inputs)

    if not torch.is_tensor(text_embedding):
        text_embedding = text_embedding.pooler_output

query_vector = text_embedding.cpu().numpy().astype(np.float32)

faiss.normalize_L2(query_vector)

# Retrieve relevant frames
k = min(3, index.ntotal)

scores, indices = index.search(query_vector, k)

# Answer questions using BLIP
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

    print("Timestamp:", timestamps[idx])
    print("Similarity:", score)
    print("Question:", question)
    print("Answer:", answer)
    print("--------------------")

    cv2.imshow("Retrieved Frame", frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()