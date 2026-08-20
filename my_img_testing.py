import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

model = tf.keras.models.load_model("mnist_model.keras") 

image = Image.open("converted_image.png") # Открываем картинку

image = image.convert("L") # Конвертируем в чёрно-белую модель (L - grayscale)

image_array = np.array(image) # Преобразуем картинку в массив numpy

image_array = 255 - image_array # Инвертируем цвета, чтобы цифра была белой на чёрном фоне

image_array = image_array / 255.0 # Нормадизуем значения пикселей в диапазон от 0 до 1

# print(image_array.shape) # Количество пикслей в картинке
# print(image_array.min(), image_array.max()) # Минимальное и максимальное значение пикселей

# print(image.mode) # Узнаём цветную модель картинки

# print(image.size) # Смотрим размер картинки (28, 28)


image_array = image_array.reshape(1, 28, 28) # Создаём массив 1 картинка, 28 на 28 пикселей

prediction = model.predict(image_array) # Предсказываем цифру на картинке

# plt.imshow(image_array[0], cmap="gray") # Показываем картинку в чёрно-белом формате
# plt.axis("off") # Прячем оси
# plt.show() # Показываем картинку в отдельном окне

print("Модель думает, что это:", prediction[0].argmax())
print("Вероятность:", prediction[0].max())

# for digit, probability in enumerate(prediction[0]): # Выводим вероятность для каждой цифры от 0 до 9
#     print(f"Цифра {digit}: {probability:.4f}")