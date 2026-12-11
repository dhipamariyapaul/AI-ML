import cv2

img = cv2.imread("nature2.png")

# Resize image
img = cv2.resize(img, (600, 400))

# Apply Gaussian Blur
gaussianImg = cv2.GaussianBlur(img, (41, 41), 0)
gaussianImg1 = cv2.GaussianBlur(img, (21, 21), 0)

# Display images
cv2.imshow("original", img)
cv2.imshow("gaussianImg", gaussianImg)
cv2.imshow("gaussianImg1", gaussianImg1)


cv2.waitKey(10000)
cv2.destroyAllWindows()