import cv2
import numpy as np
import os

file_path='../2026-11-19/iris.data'

if not os.path.exists(file_path):
    print("ERROR: iris.data file not found.")
    exit(1)

raw_data = np.genfromtxt(file_path, delimiter=',',dtype=str)

data = raw_data[:,:4].astype(np.float32)

label_names,label_indices=np.unique(raw_data[:,4],return_inverse=True)
labels=label_indices.astype(np.int32).reshape(-1,1)

X = data
y = labels

bayes = cv2.ml.NormalBayesClassifier_create()

bayes.train(X,cv2.ml.ROW_SAMPLE,y)

# Iris-setosa

test_sample1=np.array([[5.0,3.6,1.3,0.25]],dtype=np.float32)

_,result=bayes.predict(test_sample1)

predicted_class_index=int(result[0][0])
predicted_class_name=label_names[predicted_class_index]

print("NBC response 1 -->", predicted_class_index, f"({predicted_class_name})")

# Iris-versicolor

test_sample2=np.array([[5.8,2.7,4.1,1.0]], dtype=np.float32)

_,result=bayes.predict(test_sample2)

predicted_class_index=int(result[0][0])
predicted_class_name=label_names[predicted_class_index]

print("NBC response 2 -->", predicted_class_index, f"({predicted_class_name})")

# Iris-virginica

test_sample3=np.array([[6.4,3.1,5.5,1.8]], dtype=np.float32)

_,result=bayes.predict(test_sample3)

predicted_class_index=int(result[0][0])
predicted_class_name=label_names[predicted_class_index]

print("NBC response 3 -->", predicted_class_index, f"({predicted_class_name})")