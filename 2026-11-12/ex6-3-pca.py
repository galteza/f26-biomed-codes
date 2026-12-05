import numpy as np
import cv2
import os

file_path = 'iris.data'

if not os.path.exists(file_path):
    print(f"ERROR: {file_path} file not found")
    exit(1)

data=np.genfromtxt(file_path,delimiter=',',dtype=np.float32)

features=data[:,:-1]
labels=data[:,-1].astype(np.int32)

features=cv2.normalize(features,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)

mean, eigenvectors=cv2.PCACompute(features,mean=None,maxComponents=2)
result=cv2.PCAProject(features,mean,eigenvectors)

with open('data_iris.txt', 'w') as f:
    for i in range(result.shape[0]):
        f.write(f"{labels[i]}, {result[i,0]}, {result[i,1]}\n")

print("PCA results written to data_iris.txt")