import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

"""def apply_fft(inputs):
    def _fft_logic(x):
        x = tf.squeeze(x, axis=-1)
        x_complex = tf.cast(x, tf.complex64)
        fft_x = tf.signal.fft2d(x_complex)
        fft_x = tf.signal.fftshift(fft_x, axes=[1, 2])
        fft_x = fft_x / 4096.0
        return tf.expand_dims(fft_x, axis=-1)
    
    return layers.Lambda(_fft_logic)(inputs)"""

"""def apply_fft(inputs):
    def _fft_logic(x):
        x = tf.squeeze(x, axis=-1)
        x_complex = tf.cast(x, tf.complex64)
        
        # 1. Take FFT and shift
        fft_x = tf.signal.fft2d(x_complex)
        fft_x = tf.signal.fftshift(fft_x, axes=[1, 2])
        
        # 2. Extract Magnitude and Phase
        magnitude = tf.math.abs(fft_x)
        phase = tf.math.angle(fft_x)
        
        # 3. Log-scale the magnitude to squash the blinding DC spike
        # We add 1.0 to prevent log(0) errors
        log_mag = tf.math.log(magnitude + 1.0) 
        
        # 4. Reconstruct the complex tensor using Euler's formula
        real_part = log_mag * tf.math.cos(phase)
        imag_part = log_mag * tf.math.sin(phase)
        fft_x_squashed = tf.complex(real_part, imag_part)
        
        return tf.expand_dims(fft_x_squashed, axis=-1)
    
    return layers.Lambda(_fft_logic)(inputs)"""

def apply_spatial_complex(inputs):
    def _make_complex(x):
        # 1. The Real Part is just the raw normalized pixels
        x_real = tf.cast(x, tf.float32)
        
        # 2. Compute the Sobel Edges (returns dx and dy gradients)
        edges = tf.image.sobel_edges(x)
        
        # 3. Calculate the magnitude of the edges: sqrt(dx^2 + dy^2)
        # tf.image.sobel_edges returns shape (batch, h, w, channels, 2)
        edge_mag = tf.math.sqrt(tf.math.square(edges[..., 0]) + tf.math.square(edges[..., 1]))
        
        # 4. Scale the edges down slightly so they don't overpower the pixel values
        x_imag = tf.cast(edge_mag / 4.0, tf.float32)
        
        # 5. Combine into a rich, phase-aware complex tensor!
        return tf.complex(x_real, x_imag)
    
    return layers.Lambda(_make_complex)(inputs)

def complex_conv2d(inputs, filters, kernel_size, padding='valid'):
    # Extract real and imag parts safely using Lambda
    x_real = layers.Lambda(tf.math.real)(inputs)
    x_imag = layers.Lambda(tf.math.imag)(inputs)
    
    # Define the Keras convolutions
    conv_real = layers.Conv2D(filters, kernel_size, padding=padding, use_bias=False)
    conv_imag = layers.Conv2D(filters, kernel_size, padding=padding, use_bias=False)
    
    # Apply convolutions
    rr = conv_real(x_real)
    ii = conv_imag(x_imag)
    ri = conv_imag(x_real)
    ir = conv_real(x_imag)
    
    # Recombine using native Keras Math layers
    out_real = layers.Subtract()([rr, ii])
    out_imag = layers.Add()([ri, ir])
    
    return layers.Lambda(lambda t: tf.complex(t[0], t[1]))([out_real, out_imag])

def complex_relu(inputs):
    x_real = layers.Lambda(tf.math.real)(inputs)
    x_imag = layers.Lambda(tf.math.imag)(inputs)
    
    r_relu = layers.ReLU()(x_real)
    i_relu = layers.ReLU()(x_imag)
    
    return layers.Lambda(lambda t: tf.complex(t[0], t[1]))([r_relu, i_relu])

def complex_avg_pool(inputs, pool_size=(2, 2)):
    x_real = layers.Lambda(tf.math.real)(inputs)
    x_imag = layers.Lambda(tf.math.imag)(inputs)
    
    pool = layers.AveragePooling2D(pool_size)
    r_pool = pool(x_real)
    i_pool = pool(x_imag)
    
    return layers.Lambda(lambda t: tf.complex(t[0], t[1]))([r_pool, i_pool])

def complex_magnitude(inputs):
    return layers.Lambda(tf.math.abs)(inputs)

def complex_dropout(inputs, rate):
    x_real = layers.Lambda(tf.math.real)(inputs)
    x_imag = layers.Lambda(tf.math.imag)(inputs)
    
    # Generate mask using a Keras Dropout layer applied to a matrix of 1s
    ones = layers.Lambda(tf.ones_like)(x_real)
    mask = layers.Dropout(rate)(ones)
    
    # Apply the exact same mask to both parts
    r_drop = layers.Multiply()([x_real, mask])
    i_drop = layers.Multiply()([x_imag, mask])
    
    return layers.Lambda(lambda t: tf.complex(t[0], t[1]))([r_drop, i_drop])


def build_complex_lenet(input_shape=(64, 64, 1), num_classes=40):
    inputs = layers.Input(shape=input_shape)
    
    # 1. 2D FFT Data Pipeline
    x = apply_spatial_complex(inputs)
    
    # 2. Functional Complex Feature Extraction
    x = complex_conv2d(x, filters=6, kernel_size=(5, 5))
    x = complex_relu(x)
    x = complex_avg_pool(x, pool_size=(2, 2))
    
    x = complex_conv2d(x, filters=16, kernel_size=(5, 5))
    x = complex_relu(x)
    x = complex_avg_pool(x, pool_size=(2, 2))
    
    x = complex_dropout(x, rate=0.25)
    
    # 3. Bridge to Real Domain & Classification
    x = complex_magnitude(x)
    x = layers.Flatten()(x)
    x = layers.Dense(120, activation='relu')(x)
    
    x = layers.Dropout(0.5)(x) 
    x = layers.Dense(84, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="Functional_CVNN")

def build_real_lenet(input_shape=(64, 64, 1), num_classes=40):
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(filters=6, kernel_size=(5, 5), padding='valid', activation='relu')(inputs)
    x = layers.AveragePooling2D(pool_size=(2, 2))(x)
    
    x = layers.Conv2D(filters=16, kernel_size=(5, 5), padding='valid', activation='relu')(x)
    x = layers.AveragePooling2D(pool_size=(2, 2))(x)
    
    x = layers.Dropout(0.25)(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(120, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(84, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="Functional_Real_LeNet")


print("Downloading AT&T Faces dataset...")
faces = fetch_olivetti_faces()

X = faces.images.reshape((400, 64, 64, 1))
y = faces.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Setting up Data Augmentation...")
datagen = ImageDataGenerator(
    width_shift_range=0.05,  # Shift left/right slightly
    height_shift_range=0.05, # Shift up/down slightly
    zoom_range=0.05,         # Zoom in/out slightly
    horizontal_flip=True     # Allow mirroring of the faces
)

# Fit the generator to your training data ONLY
datagen.fit(X_train)


epochs = 60 
batch_size = 16

print("\n--- Training Complex LeNet ---")
cvnn_model = build_complex_lenet()
cvnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_cvnn = cvnn_model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size), 
    epochs=epochs, 
    validation_data=(X_test, y_test), 
    verbose=1
)

print("\n--- Training Standard Spatial Real LeNet ---")
real_model = build_real_lenet()
real_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_real = real_model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size), 
    epochs=epochs, 
    validation_data=(X_test, y_test), 
    verbose=1
)


print("\nGenerating Capstone Results Graph...")

plt.figure(figsize=(10, 6))
plt.plot(history_cvnn.history['val_accuracy'], label='CVNN', color='blue', linewidth=2)
plt.plot(history_real.history['val_accuracy'], label='Real CNN (Baseline)', color='red', linestyle='dashed', linewidth=2)

plt.title('Face Recognition: CVNN vs. Spatial Real CNN')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()


import gradio as gr
import numpy as np

def predict_face(image):
    """Preprocesses the uploaded image and feeds it to the CVNN"""
    # 1. Resize the image to match our network's expected input (64x64)
    img_resized = tf.image.resize(image, [64, 64])
    
    # 2. Convert to grayscale (Gradio usually passes RGB images)
    img_gray = tf.image.rgb_to_grayscale(img_resized)
    
    # 3. Normalize pixel values to 0.0 - 1.0 (Crucial: AT&T data was normalized this way)
    img_normalized = img_gray / 255.0
    
    # 4. Add the batch dimension so the shape becomes (1, 64, 64, 1)
    img_batch = tf.expand_dims(img_normalized, axis=0)
    
    # 5. Run the prediction through your trained Capstone model
    prediction = cvnn_model.predict(img_batch, verbose=0)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)
    
    return f"Predicted Subject ID: {predicted_class} \nConfidence Score: {confidence*100:.2f}%"


demo = gr.Interface(
    fn=predict_face,
    inputs=gr.Image(label="Upload or Capture a Face"),
    outputs=gr.Text(label="Network Prediction"),
    title="CVNN Face Recognition",
    description="Upload a face from the AT&T dataset. The image will be converted into a spatial-edge complex tensor and classified by the lightweight network."
)

demo.launch(share=False)