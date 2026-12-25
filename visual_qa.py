import torch
import cv2
from transformers import BlipProcessor, BlipForQuestionAnswering

model_name = "Salesforce/blip-vqa-base"

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForQuestionAnswering.from_pretrained(model_name)

cap = cv2.VideoCapture("sample.mp4")

success, frame = cap.read()

cap.release()

if not success:
    raise SystemExit("Could not read video frame")

rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BAYER_BG2RGB)

question = input("Ask a question about the image: ")

inputs = processor(
    images=rgb_frame,
    text=question,
    return_tensors="pt"
)
with torch.no_grad():
    output = model.generate(**inputs)
answer = processor.decode(output[0],
                          skip_special_token=True)

print("Question:", question)

print("Answer:", answer)

cv2.imshow("Frame", frame)

cv2.waitKey(0)

cv2.destroyAllWindows()
