import cv2

image = cv2.imread("image.png")

if image is None:
    raise SystemExit("Could not load image.png. Check the filename and folder.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Original shape:", image.shape)
print("Grayscale shape:", gray.shape)

cv2.imshow("Original", image)
cv2.imshow("Grayscale", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()