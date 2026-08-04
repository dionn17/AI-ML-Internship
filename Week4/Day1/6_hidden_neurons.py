import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import time

iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

neurons = [32, 64, 128]

print("Comparison of Hidden Neurons")
print("-" * 50)

for n in neurons:


    model = Sequential([
        Dense(n, activation='relu', input_shape=(4,)),
        Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    start = time.time()

    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=8,
        verbose=0
    )

    end = time.time()

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    print(f"Hidden Neurons : {n}")
    print(f"Training Time : {end - start:.4f} seconds")
    print(f"Accuracy      : {accuracy:.4f}")
    print("-" * 50)