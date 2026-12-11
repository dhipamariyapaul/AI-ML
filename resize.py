#Resize the popping window


import cv2
image=cv2.imread("nature2.png")
image=cv2.resize(image,(600,400))
grayImage=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
cv2.namedWindow('original',cv2.WINDOW_NORMAL)
cv2.namedWindow('gray',cv2.WINDOW_NORMAL)
cv2.imshow('original', image)
cv2.imshow('gray', grayImage)
cv2.waitKey(10000)
cv2.destroyAllWindows()