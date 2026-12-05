import cv2
import numpy as np
import os

file_path='../2026-11-19/iris.data'

if not os.path.exists(file_path):
    print("ERROR: iris.data file not found.")
    exit(1)

raw_data=np.genfromtxt(file_path,delimiter=',',dtype=str)

data=raw_data[:,:4].astype(np.float32)

label_names,label_indices=np.unique(raw_data[:,4],return_inverse=True)
labels=label_indices.astype(np.int32).reshape(-1,1)

X=data
y=labels

X=np.array(X,dtype=np.float32)
y=np.array(y,dtype=np.int32).reshape(-1,1)

train_data=cv2.ml.TrainData_create(X,cv2.ml.ROW_SAMPLE,y)

# SVM model

svm=cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_POLY)
svm.setDegree(3)
svm.setGamma(1)
svm.setCoef0(0)
svm.setC(1.0)
svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,1000,0.01))


svm.train(train_data)

test_sample1=np.array([[5.0,3.6,1.3,0.25]],dtype=np.float32)
test_sample2=np.array([[5.8,2.7,4.1,1.0]],dtype=np.float32)
test_sample3=np.array([[6.4,3.1,5.5,1.8]],dtype=np.float32)

def predict_sample(svm,sample,label_names):
    _,result=svm.predict(sample)
    idx=int(result[0][0])
    return idx,label_names[idx]

for i,sample in enumerate([test_sample1,test_sample2,test_sample3],1):
    idx,name=predict_sample(svm,sample,label_names)
    print(f"SVM response{i} --> {idx} ({name})")

support_vectors=svm.getSupportVectors()
print("Support Vectors:")
print(support_vectors)