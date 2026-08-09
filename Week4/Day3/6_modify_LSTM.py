import time
import pandas as pd
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from sklearn.model_selection import train_test_split

vocab_size = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)

x_train = pad_sequences(x_train, maxlen=max_length)
x_test = pad_sequences(x_test, maxlen=max_length)


x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train,
    test_size=0.2,
    random_state=42
)


units_list = [32, 64, 128]
epochs_list = [5, 10]

results = []

for units in units_list:
    for epochs in epochs_list:

        print(f"\nRunning: LSTM Units={units}, Epochs={epochs}")

       
        model = Sequential([
            Embedding(vocab_size, 128, input_length=max_length),
            LSTM(units),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

    
        start = time.time()

        model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=64,
            validation_data=(x_val, y_val),
            verbose=1
        )

        end = time.time()
        training_time = end - start

    
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

        results.append([units, epochs, training_time, accuracy])

results_df = pd.DataFrame(
    results,
    columns=["LSTM Units", "Epochs", "Training Time (sec)", "Test Accuracy"]
)

results_df["Training Time (sec)"] = results_df["Training Time (sec)"].round(2)
results_df["Test Accuracy"] = (results_df["Test Accuracy"] * 100).round(2)

print("\n===== Experiment Results =====")
print(results_df)