import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
import time

(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# build CNN
def build_model(filters):

    model = Sequential([
        Conv2D(filters, (3,3), activation='relu', input_shape=(28,28,1)),
        MaxPooling2D((2,2)),

        Conv2D(filters*2, (3,3), activation='relu'),
        MaxPooling2D((2,2)),

        Flatten(),

        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


filter_list = [16, 32, 64]

print("\nComparison of CNN Models")
print("-"*55)
print("{:<10} {:<18} {:<15}".format("Filters","Test Accuracy","Training Time(s)"))
print("-"*55)

for filters in filter_list:

    model = build_model(filters)

    start = time.time()

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.2,
        verbose=1
    )

    end = time.time()

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    print("{:<10} {:<18.2f} {:<15.2f}".format(
        filters,
        accuracy*100,
        end-start
    ))