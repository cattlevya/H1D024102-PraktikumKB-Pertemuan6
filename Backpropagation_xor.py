# Masalah XOR menggunakan Backpropagation
# Input dan target bersifat bipolar, learning rate 0.3, max epoch 1000, target error 0.001

# 1. Import Library
import numpy as np
import Backpropagation as b

# 2. Inisialisasi input dan target (bipolar)
# Tabel kebenaran XOR bipolar:
# x1= 1, x2= 1 -> t=-1
# x1= 1, x2=-1 -> t= 1
# x1=-1, x2= 1 -> t= 1
# x1=-1, x2=-1 -> t=-1
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[-1], [1], [1], [-1]])

# 3. Pemanggilan model Backpropagation
# learning rate 0.3, max epoch 1000, target error 0.001
model = b.Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)

print("Pelatihan selesai. Hasil perhitungan tersimpan di hasilBackpropagation.txt")
