import cv2
img=cv2.imread("nature2.png")
gaussianImg=cv2.GaussianBlur(img,(41,41),0)
gaussianImg1=cv2.GaussianBlur(img,(21,21),0)
gaussianImg2=cv2.GaussianBlur(img,(11,11),0)
cv2.imshow("original",img)
cv2.imshow("gaussianImg",gaussianImg)
cv2.imshow("gaussianImg1",gaussianImg1)
cv2.imshow("gaussianImg2",gaussianImg2)
cv2.waitKey(10000)
cv2.destroyAllWindows()










