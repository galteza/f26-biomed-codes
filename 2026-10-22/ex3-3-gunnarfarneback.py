import cv2
import numpy as np

FLOW_W = 10
FLOW_H=10

img_pre=cv2.imread('sunflower_1.jpg')
img_now=cv2.imread('sunflower_3.jpg')

img_pre_g=
img_now_g=

# convert two color images (img_pre,img_now) to grayscale images (img_pre_g,img_now_g)

flow = cv2.calcOpticalFlowFarneback(img_pre_g,img_now_g,None,0.5,3,30,3,3,1.1,0)

rows,cols,ch=img_now.shape

for y in range(0,cols,FLOW_H):
    for x in range(0,rows,FLOW_H):
        ps=(y,x)
        pe=(ps[0]+int(flow[x][y][0]),ps[1]+int(flow[x][y][1]))
        cv2.line(img_now,ps,pe,(0,0,255),2)

# ps=np.empty((0,2),np.float32)

# for y in range(0,cols,FLOW_H):
#     for x in range(0,rows,FLOW_W):
#         pp=np.array([[y,x]],np.float32)
#         ps=np.vstack([ps,pp])

# pe,status,error=cv2.calcOpticalFlowPyrLK(img_pre_g,img_now_g,ps,None)
# for i in range(len(ps)):
#     cv2.line(img_now, )
# # show flow vectors from (ps[i][0],ps[1][1]) to (pe[i][0],pe[i][1]) by red allows with 1 width

cv2.imshow('opticalflow',img_now)
cv2.waitKey(0)
cv2.destroyAllWindows()
