import numpy as np
import pandas as pd

a=np.array([1,2,3])+np.array([4,5,6])

d ={
	'id': [1, 2, 3, 4, 5],
	'name': ['akshay', 'akshay1', 'akshay2', 'akshay3', 'akshay4'],
	'height': [170, 165, 180, 175, 160],
	'weight': [65, 70, 75, 68, 60]
}
df=pd.DataFrame(d)
useful_data=df.drop(columns=['id','name'],axis=0)
print(df)

learning_rate = 0.0001
m =  2.4916536267508773 
c=1.0555828247366756
# c = 0.01
epochs = 10000
y=m*useful_data['weight']+c
print(y)
for epoch in range(epochs):
	y = m * useful_data['weight'] + c
	error = useful_data['height'] - y
	loss = np.mean(error ** 2)
	print(f"Epoch {epoch}: Loss = {loss}")

	
	dm = -2 * np.mean(error * useful_data['weight'])
	dc = -2 * np.mean(error)

	
	m = m - learning_rate * dm
	c = c - learning_rate * dc
	print(f"weight {m} ,intercept :{c}")