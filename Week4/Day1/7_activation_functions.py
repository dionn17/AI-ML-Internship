import time
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

activation_functions = ['relu', 'sigmoid', 'tanh']

print("=" * 60)
print("Comparison of Activation Functions")
print("=" * 60)

for activation in activation_functions:

    model = Sequential([
        Dense(64, activation=activation, input_shape=(4,)),
        Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    start_time = time.time()

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=8,
        verbose=0
    )

    end_time = time.time()

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    print(f"\nActivation Function : {activation.upper()}")
    print(f"Training Time       : {end_time - start_time:.4f} seconds")
    print(f"Test Accuracy       : {accuracy * 100:.2f}%")

print("\nExperiment Completed Successfully!")