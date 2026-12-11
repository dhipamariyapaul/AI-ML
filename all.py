import cv2
from matplotlib import pyplot as plt

img=cv2.imread("nature2.png",0)
gaussianImg=cv2.GaussianBlur(img,(41,41),0)
cv2.imshow("original",img)
cv2.imshow("gaussianImg",gaussianImg)

minthresh=100
maxthresh=200
edges=cv2.Canny(img,minthresh,maxthresh)
plt.subplot(121),plt.imshow(img,cmap='binary')
plt.title('Original Image'),plt.xticks([]),plt.yticks([])
plt.subplot(122),plt.imshow(edges,cmap='gray')
plt.title('Edge Image'),plt.xticks([]),plt.yticks([])
plt.show()

img1=cv2.imread("flower.png",cv2.IMREAD_GRAYSCALE)
_,th_binary=cv2.threshold(img1,127,255,cv2.THRESH_BINARY)
_,th_binary_inv=cv2.threshold(img1,127,255,cv2.THRESH_BINARY_INV)
_,th_trunc=cv2.threshold(img1,127,255,cv2.THRESH_TRUNC)
_,th_tozero=cv2.threshold(img1,127,255,cv2.THRESH_TOZERO)
_,th_tozero_inv=cv2.threshold(img1,127,255,cv2.THRESH_TOZERO_INV)
cv2.imshow("original",img)
cv2.imshow("Binary",th_binary)
cv2.imshow("Binary_Inverse",th_binary_inv)
cv2.imshow("Trunc",th_trunc)
cv2.imshow("To_Zero",th_tozero)
cv2.imshow("To_Zero_Inverse",th_tozero_inv)

image=cv2.imread("nature2.png")
image=cv2.resize(image,(600,400))
grayImage=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
cv2.namedWindow('original',cv2.WINDOW_NORMAL)
cv2.namedWindow('gray',cv2.WINDOW_NORMAL)
cv2.imshow('original', image)
cv2.imshow('gray', grayImage)
cv2.waitKey(10000)

cv2.waitKey(10000)
cv2.destroyAllWindows()










