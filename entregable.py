import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Carga del conjunto de datos MNIST
(ds_train, ds_test), ds_info = tfds.load(
    'mnist', 
    split=['train[:80%]', 'train[80%:]'], 
    as_supervised=True, 
    with_info=True
)

# Preprocesamiento de las imágenes redimensionado, normalización y escala de grises
def preprocessing(img, label):
    img = tf.image.resize(img, (28, 28))  # Redimensionar a 28x28 píxeles
    img = tf.cast(img, tf.float32) / 255.0  # Normalización de 0-255 a 0-1
    img = tf.expand_dims(img, -1)  # Convertir imagen a escala de grises
    return img, label

# Aplicar el preprocesamiento a los conjuntos de datos de entrenamiento y prueba
train_ds = ds_train.map(preprocessing).shuffle(10000).batch(32).prefetch(1)
test_ds = ds_test.map(preprocessing).batch(32).prefetch(1)

# Visualización de algunas imágenes del conjunto de entrenamiento
for imgs, labels in train_ds.take(1):
    for i in range(6):
        plt.subplot(2, 3, i+1)
        plt.imshow(imgs[i].numpy().reshape(28, 28), cmap='gray')
        plt.title(f'Dígito: {labels[i].numpy()}')
        plt.axis('off')
plt.show()

# Construcción del modelo de red neuronal convolucional
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax') 
])

# Resumen de la arquitectura del modelo
model.summary()

# Compilación del modelo
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Entrenamiento del modelo
history = model.fit(train_ds, epochs=15, verbose=1, validation_data=test_ds)

# Graficar la precisión del modelo durante el entrenamiento
plt.plot(history.history['accuracy'], label='Precisión en entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión en validación')
plt.title('Precisión del Modelo')
plt.xlabel('Épocas')
plt.ylabel('Precisión')
plt.legend()
plt.grid()
plt.show()

# Evaluar el modelo en el conjunto de test
test_loss, test_acc = model.evaluate(test_ds, verbose=2)
print(f'Precisión en el conjunto de test: {test_acc:.4f}')

# Predicciones en el conjunto de test
for img, label in test_ds.take(1):
    pred = model.predict(img)
    plt.imshow(img[0].numpy().reshape(28, 28), cmap='gray')
    plt.title(f'Predicción: {np.argmax(pred[0])} (Etiqueta real: {label[0].numpy()})')
    plt.axis('off')
    plt.show()

# Obtener predicciones y etiquetas reales del conjunto de test
predictions = model.predict(test_ds)

# Convertir las predicciones y etiquetas a formato numpy
y_pred = np.argmax(predictions, axis=1)
y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)

# Calcular y mostrar el reporte de clasificación
report = classification_report(y_true, y_pred)
print(report)
