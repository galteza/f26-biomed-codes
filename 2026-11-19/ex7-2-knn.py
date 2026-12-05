import cv2
import numpy as np
import os

file_path='iris.data'

if not os.path.exists(file_path):
    print("ERROR: iris.data file not found")
    exit(1)

raw_data=np.genfromtxt(file_path,delimiter=',',dtype=str)

data=raw_data[:,:4].astype(np.float32)

label_names,label_indices=np.unique(raw_data[:,4],return_inverse=True)
labels=label_indices.astype(np.int32).reshape(-1,1) #150x1

knn=cv2.ml.KNearest_create()
knn.setDefaultK(3)
knn.setIsClassifier(True)
knn.setAlgorithmType(cv2.ml.KNEAREST_BRUTE_FORCE)
knn.train(data,cv2.ml.ROW_SAMPLE,labels)

test_sample1=np.array([[5.0,3.6,1.4,0.2]],dtype=np.float32)
_,response1=knn.predict(test_sample1)
print(f"knn::response1 --> {int(response1[0][0])} ({label_names[int(response1[0][0])]})")

knn.save('knn.xml')

knn=cv2.ml.KNearest_load('knn.xml')
test_sample2=np.array([[5.8,2.7,4.1,1.0]],dtype=np.float32)
_,response2=knn.predict(test_sample2)
print(f"knn::response2 --> {int(response2[0][0])} ({label_names[int(response2[0][0])]})")

knn=cv2.ml.KNearest_load('knn.xml')
test_sample3=np.array([[6.4,3.1,5.5,1.8]],dtype=np.float32)
_,response=knn.predict(test_sample3)
print(f"knn::response3 --> {int(response[0][0])} ({label_names[int(response[0][0])]})")

"""
Output is:

knn::response1 --> 0 (Iris-setosa)
knn::response2 --> 1 (Iris-versicolor)
knn::response3 --> 2 (Iris-virginica)

"""