import cv2
img=cv2.imread("flower.png",cv2.IMREAD_GRAYSCALE)

_,th_binary=cv2.threshold(img,127,255,cv2.THRESH_BINARY)
_,th_binary_inv=cv2.threshold(img,127,255,cv2.THRESH_BINARY_INV)
_,th_trunc=cv2.threshold(img,127,255,cv2.THRESH_TRUNC)
_,th_tozero=cv2.threshold(img,127,255,cv2.THRESH_TOZERO)
_,th_tozero_inv=cv2.threshold(img,127,255,cv2.THRESH_TOZERO_INV)

cv2.imshow("original",img)
cv2.imshow("Binary",th_binary)
cv2.imshow("Binary_Inverse",th_binary_inv)
cv2.imshow("Trunc",th_trunc)
cv2.imshow("To_Zero",th_tozero)
cv2.imshow("To_Zero_Inverse",th_tozero_inv)

cv2.waitKey(100000)
cv2.destroyAllWindows()
