import numpy as np
import cv2
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--image', type=str, default='birdsandflowers.jpg', help='Path to the input image')
args = parser.parse_args()

img=cv2.imread(args.image)
Z=img.reshape((-1,3))
Z=np.float32(Z)

criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,10,1.0)

for K in [4, 8, 12]:
    ret,label,center=cv2.kmeans(Z,K,None,criteria,10,cv2.KMEANS_RANDOM_CENTERS)
    center=np.uint8(center)
    res=center[label.flatten()]
    res2=res.reshape((img.shape))
    if K == 4:
        res2_a = res2
        cv2.putText(res2_a,"K=4",(50,50),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)
    elif K == 8:
        res2_b = res2
        cv2.putText(res2_b,"K=8",(50,50),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)
    elif K == 12:
        res2_c = res2
        cv2.putText(res2_c,"K=12",(50,50),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)


cv2.putText(img,"input",(50,50),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)

# Force identical width and height for a clean grid
grid_size = (400, 300)  # (width, height)
processed_images = [img, res2_a, res2_b, res2_c]  # Example list of images to form a 2x2 grid
resized = [cv2.resize(img, grid_size) for img in processed_images]

top_row = cv2.hconcat([resized[0], resized[1]])
bottom_row = cv2.hconcat([resized[2], resized[3]])
grid = cv2.vconcat([top_row, bottom_row])

cv2.putText(grid,"282658015",(500,570),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)

cv2.imshow('grid', grid)
cv2.waitKey(0)
cv2.destroyAllWindows()