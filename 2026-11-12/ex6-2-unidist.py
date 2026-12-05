import numpy as np
import cv2
import math

num_data = 200

class1 = np.random.normal(loc=0.0, scale=0.5, size=(num_data,2))

r=0.6*np.random.normal(loc=1.0,scale=1.0,size=(num_data,)) + 5.0
angle=2.0*np.pi*np.random.uniform(low=0.0,high=1.0,size=(num_data,))
x2=r*np.cos(angle)
y2=r*np.sin(angle)
class2=np.column_stack((x2,y2))

labels_class1=np.zeros((num_data,1),dtype=int)
labels_class2=np.ones((num_data,1),dtype=int)

data=np.vstack((class1,class2))
labels=np.vstack((labels_class1,labels_class2))
output=np.hstack((data,labels))

np.savetxt("data_2.txt",output,fmt="%.6f %.6f %d")
