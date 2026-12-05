import cv2
import numpy as np
import argparse

parser=argparse.ArgumentParser(description="Image registration")
parser.add_argument("file1", help="File 1")
parser.add_argument("file2", help="File 2")
parser.add_argument("file3", help="File 3")
args = parser.parse_args()
filenames=[args.file1, args.file2, args.file3]

colors=[(0,0,255),(255,0,0)]
best=20

img_src=[]
img_srcw=[]

for i in range(2):
    img=cv2.imread(filenames[i],1)
    cv2.rectangle(img,(0,0),(img.shape[1],img.shape[0]),colors[i],2)
    padded=np.zeros((img.shape[0]*2,img.shape[1]*2,img.shape[2]),dtype=np.uint8)
    roi=padded[img.shape[0]//2:img.shape[0]//2+img.shape[0],img.shape[1]//2:img.shape[1]//2+img.shape[1]]
    roi[:] = img
    img_src.append(img)
    img_srcw.append(padded)

detector=cv2.AKAZE_create()
kpts1,desc1=detector.detectAndCompute(img_srcw[0],None)
kpts2,desc2=detector.detectAndCompute(img_srcw[1],None)

print(len(kpts1),len(kpts2))

if len(kpts1) < best or len(kpts2) < best:
    print(f"few keypoints: {len(kpts1)} or {len(kpts2)} < {best}")
    exit()

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
matches = matcher.match(desc1,desc2)

print(f"best = {best}")
print(f"match size = {len(matches)}")
if len(matches) < best:
    print("few matchpoints")

matches = sorted(matches, key=lambda x: x.distance)[:best]
print(f"match size = {len(matches)}")

img_match=cv2.drawMatches(img_srcw[0],kpts1,img_srcw[1],kpts2,matches,None)
cv2.namedWindow('matches',cv2.WINDOW_NORMAL)
cv2.resizeWindow('matches',960,540)
cv2.imshow("matches", img_match)

points_src=np.float32([kpts1[m.queryIdx].pt for m in matches])
points_dst=np.float32([kpts2[m.trainIdx].pt for m in matches])

H, _ = cv2.findHomography(points_src, points_dst)

img_per = cv2.warpPerspective(img_srcw[0], H, (img_srcw[0].shape[1], img_srcw[0].shape[0]))

img_reg = cv2.addWeighted(img_per,0.5,img_srcw[1],0.5,0.0)


cv2.namedWindow('registration',cv2.WINDOW_NORMAL)
cv2.resizeWindow('registration',960,540)
cv2.imshow("registration", img_reg)
cv2.waitKey(0)
cv2.destroyAllWindows()