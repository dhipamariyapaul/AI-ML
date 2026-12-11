import cv2
img=cv2.imread("nature2.png",0)
#otsu's thresholding
ret, thresh_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Optimal threshold value:",ret)
cv2.imshow("original",img)
cv2.imshow("otsu's thresholding",thresh_img)
cv2.waitKey(10000)
cv2.destroyAllWindows()