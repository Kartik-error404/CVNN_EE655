import os
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

print("Fetching AT&T dataset...")
faces = fetch_olivetti_faces()
X = faces.images
y = faces.target

# We MUST use random_state=42 to guarantee these are the exact same test images
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Find the path to your Desktop and create a dedicated folder
desktop_path = os.path.expanduser("~/Desktop/Capstone_Demo_Faces")
os.makedirs(desktop_path, exist_ok=True)

print(f"Saving 5 test faces to: {desktop_path}")

# Extract and save the first 5 images from the test array
for i in range(5):
    img = X_test[i]
    true_id = y_test[i]
    
    # Name the file with its True Subject ID so you can verify the prediction live
    filename = os.path.join(desktop_path, f"Test_Face_{i+1}__TrueID_{true_id}.png")
    
    # Save as a grayscale PNG
    plt.imsave(filename, img, cmap='gray')
