import numpy as np

num_data=200

class1=np.zeros((num_data,2))
class2=np.zeros((num_data,2))

labels = np.zeros(2*num_data,dtype=int)

np.random.seed()

class1[:,0] = np.random.normal(0.0,0.5,num_data)
class1[:,1] = np.random.normal(0.0,0.5, num_data)

class2[:,0] = np.random.normal(5.0,2.0,num_data)
class2[:,1] = np.random.normal(1.0,2.0,num_data)

labels[:num_data] = 0
labels[num_data:] = 1

with open('data.txt','w') as fout:
    for i in range(num_data):
        fout.write(f"{class1[i,0]},{class1[i,1]},{labels[i]}\n")
    for i in range(num_data):
        fout.write(f"{class2[i,0]},{class2[i,1]},{labels[i+num_data]}\n")