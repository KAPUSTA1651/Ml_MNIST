import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = tf.keras.Sequential([ # Создаём модель 
    tf.keras.layers.Flatten(input_shape=(28, 28)), # Flatten превращает картинку 28×28 в один длинный массив из 784 чисел.
    tf.keras.layers.Dense(128, activation='relu'), # Dense(128) — слой из 128 нейронов, который учится находить закономерности.
    tf.keras.layers.Dense(10, activation='softmax') # Dense(10) — 10 выходов, по одному для каждой цифры от 0 до 9. softmax выдаёт вероятности для этих десяти цифр.
])

model.compile( # Настройка модели
    optimizer='adam', # adam — алгоритм, который изменяет веса нейросети во время обучения;
    loss='sparse_categorical_crossentropy', # sparse_categorical_crossentropy — функция ошибки для 10 классов, когда правильный ответ записан числом 0–9;
    metrics=['accuracy'] # accuracy — будем видеть точность модели.
)

history = model.fit( #Обучение модели
    x_train, # Признаки 
    y_train, # Цели
    epochs=5, # Кол-во эпох, проходов
    validation_split=0.1 # Разделение данных на обучающие и проверочные(здесь будет 10% проверочных данных)
)

loss, accuracy = model.evaluate(x_test, y_test) # Проверка модели на тестовых данных 10000

model.save("mnist_model.keras") # Сохроняем модель в файл mnist_model.keras

# print("Точность:", accuracy)
# print(x_train.shape)
# print(x_test.shape)