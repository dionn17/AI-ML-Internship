import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

vocab_size = 10000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


max_length = 200
X_train = pad_sequences(X_train, maxlen=max_length)
X_test = pad_sequences(X_test, maxlen=max_length)


model = Sequential([
    Embedding(vocab_size, 128, input_length=max_length),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()


model.fit(X_train, y_train,
          epochs=5,
          batch_size=64,
          validation_split=0.2)


loss, accuracy = model.evaluate(X_test, y_test)
print("\nTest Accuracy:", accuracy)

prediction = model.predict(X_test[:5])

for i in range(5):
    sentiment = "Positive" if prediction[i] > 0.5 else "Negative"
    actual = "Positive" if y_test[i] == 1 else "Negative"

    print(f"\nReview {i+1}")
    print("Predicted:", sentiment)
    print("Actual:", actual)