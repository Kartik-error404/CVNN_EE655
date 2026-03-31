import os
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

print("Fetching AT&T dataset...")
faces = fetch_olivetti_faces()
X = faces.images
y = faces.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

desktop_path = os.path.expanduser("~/Desktop/Capstone_Demo_Faces")
os.makedirs(desktop_path, exist_ok=True)

print(f"Saving 5 test faces to: {desktop_path}")

for i in range(5):
    img = X_test[i]
    true_id = y_test[i]
    
    filename = os.path.join(desktop_path, f"Test_Face_{i+1}__TrueID_{true_id}.png")
    
    plt.imsave(filename, img, cmap='gray')
