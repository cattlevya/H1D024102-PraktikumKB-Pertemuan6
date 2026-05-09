# Implementasi Jaringan Syaraf Tiruan — Backpropagation

# 1. Import Library
import numpy as np
import matplotlib.pyplot as plt

# 2. Kelas Backpropagation
class Backpropagation:

    # Simpan learning rate, epoch, dan target error dalam konstruktor
    # serta inisialisasi bobot dan bias awal secara random
    def __init__(self, alpha, epoch, target_error):
        self.alpha        = alpha
        self.epoch        = epoch
        self.target_error = target_error

        # Jumlah neuron tiap layer
        self.n_input  = 2
        self.n_hidden = 2
        self.n_output = 1

        # Inisialisasi bobot dan bias secara random dari 0 sampai 1
        self.w_hidden = np.random.rand(self.n_input,  self.n_hidden)
        self.b_hidden = np.random.rand(1, self.n_hidden)
        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        self.b_output = np.random.rand(1, self.n_output)

    # 3. Fungsi aktivasi sigmoid bipolar (tanh)
    # Digunakan karena data input dan target bersifat bipolar
    # Output berada di rentang -1 sampai 1
    def bi_sigmoid(self, x):
        return np.tanh(x)

    # 4. Fungsi turunan sigmoid bipolar (asumsi x = output tanh)
    # Digunakan pada proses backward propagation
    def deriv_bi_sigmoid(self, x):
        return 1 - x ** 2

    # 5. Fungsi visualisasi penurunan Sum Square Error (SSE) setiap epoch
    def plot_error(self, x, epoch):
        plt.plot(range(1, epoch + 1), x, linestyle='-', color='b', label='Error')

        # Anotasi titik akhir error
        final_error = x[-1]
        plt.annotate(
            f'Epoch {epoch}, Error: {final_error:.4f}',
            xy=(epoch, final_error),
            xytext=(epoch - len(x) * 0.2, final_error + 0.05),
            arrowprops=dict(facecolor='black', arrowstyle="->"),
            fontsize=10, color='red'
        )

        plt.title('Perbaikan Error Setiap Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Sum Square Error(SSE)')
        plt.grid(True)
        plt.legend()
        plt.show()

    # 6. Fungsi utama Backpropagation — Proses Pelatihan
    def fit(self, X, t):
        errors_per_epoch = []

        # Menyimpan hasil perhitungan pada hasilBackpropagation.txt
        with open("hasilBackpropagation.txt", "w") as f:
            f.write("Masalah XOR dengan Backpropagation\n")
            f.write("-----------------------------------\n")
            f.write(f"Input  :\n{X}\n\n")
            f.write(f"Target :\n{t}\n\n")
            f.write(f"Bobot awal hidden layer :\n{self.w_hidden}\n\n")
            f.write(f"Bias awal hidden layer  :\n{self.b_hidden}\n\n")
            f.write(f"Bobot awal output layer :\n{self.w_output}\n\n")
            f.write(f"Bias awal output layer  :\n{self.b_output}\n\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch     : {self.epoch}\n\n")

            # Iterasi Backpropagation per Epoch
            for epoch in range(self.epoch):
                f.write("---------------------------------------------\n")
                f.write(f"Epoch {epoch + 1}/{self.epoch}\n")
                f.write("------------\n")

                total_error = 0
                count       = 1
                output      = np.array([])

                # Iterasi setiap pasang input dengan targetnya
                for xi, target in zip(X, t):
                    f.write(f"Data ke-{count}\n")
                    f.write("----------\n")
                    f.write("------------ Forward Propagation ------------\n")

                    # --- FORWARD PROPAGATION ---

                    # Operasikan input layer dengan hidden layer
                    # h_in = b_hidden + sum(x_i * w_hidden_i)
                    h_in = np.dot(xi, self.w_hidden) + self.b_hidden
                    f.write(f"Operasi input ke hidden layer:\n{h_in}\n\n")

                    # Aktivasi hidden layer dengan fungsi tanh (bipolar)
                    # h = tanh(h_in)
                    h = self.bi_sigmoid(h_in)
                    f.write(f"Aktivasi hidden layer:\n{h}\n\n")

                    # Operasikan hidden layer dengan output layer
                    # y_in = b_output + sum(h_i * w_output_i)
                    y_in = np.dot(h, self.w_output) + self.b_output
                    f.write(f"Operasi hidden ke output layer:\n{y_in}\n\n")

                    # Aktivasi output layer dengan fungsi tanh (bipolar)
                    # y = tanh(y_in)
                    y = self.bi_sigmoid(y_in)
                    output = np.append(output, y)
                    f.write(f"Aktivasi output layer:\n{y}\n")
                    f.write("------------ Backward Propagation ------------\n")

                    # --- BACKWARD PROPAGATION ---

                    # Hitung error output layer terhadap target
                    # error = target - y
                    error = target - y
                    total_error += np.sum(error ** 2)
                    f.write(f"Error:\n{error}\n\n")

                    # Hitung delta output layer
                    # d_y = error * turunan_tanh(y) = error * (1 - y^2)
                    d_y = error * self.deriv_bi_sigmoid(y)
                    f.write(f"Delta output (d_y):\n{d_y}\n\n")

                    # Hitung error hidden layer
                    # error_h = sum(d_y_i * w_output_i^T)
                    error_h = np.dot(d_y, self.w_output.T)
                    f.write(f"Error hidden layer (error_h):\n{error_h}\n\n")

                    # Hitung delta hidden layer
                    # d_h = error_h * turunan_tanh(h) = error_h * (1 - h^2)
                    d_h = error_h * self.deriv_bi_sigmoid(h)
                    f.write(f"Delta hidden layer (d_h):\n{d_h}\n\n")

                    # Perbarui bobot dan bias output layer
                    # delta_w_output = sum(h_i^T * d_y_i) * alpha
                    # w_output_baru = w_output_lama + delta_w_output
                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    f.write(f"Bobot output layer baru (w_output):\n{self.w_output}\n\n")

                    # delta_b_output = sum(d_y_i) * alpha
                    # b_output_baru = b_output_lama + delta_b_output
                    self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias output layer baru (b_output):\n{self.b_output}\n\n")

                    # Perbarui bobot dan bias hidden layer
                    # delta_w_hidden = sum(x_i * d_h_i) * alpha
                    # w_hidden_baru = w_hidden_lama + delta_w_hidden
                    self.w_hidden += np.dot(xi.reshape(2, 1), d_h) * self.alpha
                    f.write(f"Bobot hidden layer baru (w_hidden):\n{self.w_hidden}\n\n")

                    # delta_b_hidden = sum(d_h_i) * alpha
                    # b_hidden_baru = b_hidden_lama + delta_b_hidden
                    self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias hidden layer baru (b_hidden):\n{self.b_hidden}\n")
                    f.write("---------------------------------------------\n")

                    count += 1

                # Hitung Sum Square Error (SSE) rata-rata pada setiap epoch
                average_error = total_error / len(X)
                errors_per_epoch.append(average_error)

                f.write(f"Output : {output.reshape(1, 4)}\n")
                f.write(f"Sum Square Error(SSE) epoch ke-{epoch + 1}: {average_error}\n")

                # Cek kondisi berhenti:
                # Berhenti jika SSE < target error (konvergen) atau max epoch tercapai
                if average_error < self.target_error or epoch + 1 == self.epoch:
                    f.write("----------------------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    f.write("Sum Square Error(SSE) mencapai target.\n"
                            if epoch + 1 != self.epoch else "max epoch tercapai.\n")
                    f.write(f"Bobot akhir hidden layer :\n{self.w_hidden}\n\n")
                    f.write(f"Bias akhir hidden layer  :\n{self.b_hidden}\n\n")
                    f.write(f"Bobot akhir output layer :\n{self.w_output}\n\n")
                    f.write(f"Bias akhir output layer  :\n{self.b_output}")

                    # Tampilkan grafik penurunan SSE
                    self.plot_error(errors_per_epoch, epoch + 1)
                    break
