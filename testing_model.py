import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = tf.keras.models.load_model("mnist_model.keras")

prediction = model.predict(x_test[:1]) # Предзказываем последний элимент из тестовой выборки

print("Вероятности:", prediction[0])
print("Модель думает, что это:", prediction[0].argmax())
print("Правильный ответ:", y_test[0])

for digit, probability in enumerate(prediction[0]):
    print(f"Цифра {digit}: {probability:.4f}")