import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

file_path = 'data_redwine_quality.data.txt'

if not os.path.exists(file_path):
    print(f"ERROR: {file_path} file not found")
    exit(1)

data=np.genfromtxt(file_path,delimiter=',',dtype=np.float32)

features=data[:,:-1]
labels=data[:,-1].astype(np.int32)

features=cv2.normalize(features,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)

mean, eigenvectors=cv2.PCACompute(features,mean=None,maxComponents=3)
result=cv2.PCAProject(features,mean,eigenvectors)

with open('data_redwine_quality.txt', 'w') as f:
    for i in range(result.shape[0]):
        f.write(f"{labels[i]}, {result[i,0]}, {result[i,1]}\n")

print("PCA results written to data_redwine_quality.txt")

figure = plt.figure()
ax = figure.add_subplot(111)
for i in range(result.shape[0]):
    ax.scatter(result[i,0], result[i,1], c=f"C{labels[i]}")
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
ax.legend(handles=[plt.Line2D([0], [0], color=f"C{i}", lw=2) for i in np.unique(labels)],
          labels=[str(i) for i in np.unique(labels)])
ax.set_title('PCA of Red Wine Quality Data')
plt.show()