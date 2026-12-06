import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DIRECTORIO_DATASET = "./dataset_imagenes"
RUTA_PESOS_LOCAL = "./efficientnetb0_notop.h5"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Generadores de entrenamiento y validación
datagen = ImageDataGenerator(validation_split=0.2)

train_gen = datagen.flow_from_directory(
    DIRECTORIO_DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    DIRECTORIO_DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

num_clases = train_gen.num_classes
nombres_clases = list(train_gen.class_indices.keys())
print("Orden de clases aprendido:", nombres_clases)

# Aumento de datos integrado en el modelo
data_augmentation = tf.keras.Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.15),
    RandomZoom(0.15),
])

# Modelo EfficientNetB0 cargando tus pesos locales
base_model = EfficientNetB0(
    weights=RUTA_PESOS_LOCAL,
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
salidas = Dense(num_clases, activation='softmax')(x)

modelo_visual = Model(inputs, salidas)

modelo_visual.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Entrenamiento
modelo_visual.fit(train_gen, validation_data=val_gen, epochs=12)
modelo_visual.save("modelo_componentes.keras")

# Evaluación completa (Accuracy, Precision, Recall, F1 y Matriz de Confusión)
val_gen.reset()
predicciones = modelo_visual.predict(val_gen)
y_pred = np.argmax(predicciones, axis=1)
y_true = val_gen.classes

# Generar la lista exacta de índices [0, 1, 2, ..., 9] para evitar el ValueError
indices_clases = list(range(num_clases))

print("\n--- EVALUACIÓN DEL MODELO VISUAL ---")
print(f"Accuracy Global: {accuracy_score(y_true, y_pred) * 100:.2f}%\n")

print("--- Reporte (Precision, Recall, F1-Score) ---")
print(classification_report(
    y_true, 
    y_pred, 
    labels=indices_clases, 
    target_names=nombres_clases, 
    zero_division=0
))

print("--- Matriz de Confusión (10x10) ---")
print(confusion_matrix(y_true, y_pred, labels=indices_clases))
