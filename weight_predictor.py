import joblib
import numpy as np
model=joblib.load("Ai_model.pkl")
y=model.predict(np.array([[25,170,1,3]]))
print(y)