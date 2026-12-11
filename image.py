import cv2

img1 = cv2.imread("nature2.png")

cv2.imshow('show', img1)
cv2.waitKey(0)
cv2.destroyAllWindows()