import cv2
image=cv2.imread("nature2.png")
grayImage=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)

cv2.imshow('original',image)
cv2.imshow('Gray',grayImage)
cv2.imwrite('graynew.jpeg',grayImage)
cv2.waitKey(1000)
cv2.destroyAllWindows()