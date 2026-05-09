# Masalah OR menggunakan Perceptron
# Input dan target bersifat bipolar, learning rate 0.1, epoch 10

# 1. Import Library
import numpy as np
import Perceptron as p

# 2. Inisialisasi input dan target (bipolar)
# Tabel kebenaran OR bipolar:
# x1= 1, x2= 1 -> t= 1
# x1= 1, x2=-1 -> t= 1
# x1=-1, x2= 1 -> t= 1
# x1=-1, x2=-1 -> t=-1
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[1], [1], [1], [-1]])

# 3. Pemanggilan model Perceptron dengan learning rate 0.1 dan max epoch 10
model = p.Perceptron(alpha=0.1, epoch=10)
model.fit(X, t)

print("Pelatihan selesai. Hasil perhitungan tersimpan di HasilPerceptron.txt")
