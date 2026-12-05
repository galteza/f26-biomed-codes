import cv2
import numpy as np
import math
import time
import argparse

class Particle:
    def __init__(self, pos,vel,like,wgt,keep):
        self.pos=np.array(pos,dtype=np.float64)
        self.vel=np.array(vel,dtype=np.float64)
        self.like=like
        self.wgt=wgt
        self.keep=keep

def main():
    parser = argparse.ArgumentParser(description="Particle filter tracking")
    parser.add_argument("--video", help="Import video")
    
    args = parser.parse_args()

    cap=cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Cannot open the video")
        return

    num_particles = 3000
    ret,img_src=cap.read()
    if not ret:
        print("Cannot retrieve frame")
        return

    win="main"
    cv2.namedWindow(win)
    rng=np.random.default_rng(int(time.time()))

    height,width=img_src.shape[:2]
    P=[]

    for _ in range(num_particles):
        x=rng.uniform(0,width)
        y=rng.uniform(0,height)
        P.append(Particle((x,y),(0.0,0.0),1.0,0.0,False))

    center=np.array([width/2,height/2],dtype=np.float64)

    while True:
        for p in P:
            p.pos += p.vel

        ret,img_src=cap.read()
        if not ret:
            break
        img_hsv=cv2.cvtColor(img_src,cv2.COLOR_BGR2HSV)
        h_channel,s_channel,_=cv2.split(img_hsv)

        for p in P:
            x,y=map(int,p.pos)
            if 0<=x<width and 0<=y<height:
                h=h_channel[y,x]
                s=s_channel[y,x]
                len_h=abs(70-h)
                len_s=abs(200-s)
                like=(len_h/180)*0.8 + (len_s/255)*0.2
                p.like=1-like
            else:
                p.like=0
        P.sort(key=lambda p:p.like)

        thresh_like=0.9
        thresh_keep=len(P)//100
        for i,p in enumerate(P):
            p.keep=p.likee>thresh_like or i>(len(P)-thresh_keep)

        P=[p for p in P if p.keep]

        l_sum = sum(p.like for p in P)
        if l_sum ==0:
            break
        for p in P:
            p.wgt=p.like/l_sum

        Pnew=[]
        for p in P:
            num_new=int(p.wgt*(num_particles-len(P)))
            for _ in range(num_new):
                r=rng.normal(0,height+width)*(1-p.like)
                ang=rng.uniform(-math.pi,math.pi)
                dx=r*math.cos(ang)
                dy=r*math.sin(ang)
                new_pos=p.pos+np.array([dx,dy])
                new_vel=new_pos-p.pos
                Pnew.append(Particle(new_pos,new_vel,p.like,p.wgt,False))

        P.extend(Pnew)

        for p in P:
            x,y=map(int,p.pos)
            if 0<=x<width and 0 <= y < height:
                cv2.circle(img_src,(x,y),2,(0,0,255),-1)

        for p in Pnew:
            x,y = map(int,p.pos)
            cv2.circle(img_src,(x,y),2,(255,0,0),-1)

        center=sum(p.pos for p in P)/len(P)
        cx,cy=int(center[0]),int(center[1])
        cv2.line(img_src,(cx,0),(cx,height),(0,255,255),3)
        cv2.line(img_src,(0,cy),(width,cy),(0,255,255),3)

        cv2.imshow(win,img_src)
        if cv2.waitKey(1) & 0xFF==ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()