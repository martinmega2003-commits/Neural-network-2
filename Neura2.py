import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import tkinter as tk
from PIL import Image, ImageTk
import random
import matplotlib.pyplot as plt


# ========================
# 1️⃣ Načtení MNIST datasetu
mnist = fetch_openml('mnist_784', version=1, parser="auto")

# ========================

# 2️⃣ Příprava dat
X = mnist.data.astype(np.float32) / 255.0  # Normalizace (0-255 → 0-1)
y = mnist.target.astype(int).to_numpy()

# ========================
# 3️⃣ One-Hot Encoding
encoder = OneHotEncoder(sparse_output=False)

y_onehot = encoder.fit_transform(y.reshape(-1, 1))

# ========================
# 4️⃣ Rozdělení na trénovací a testovací sadu
X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
batch_size = 128

# ========================
# Hyperparametry
learning_rate = 0.001
epochs = 50
pocet1_hidden_layru = 128   
pocet2_hidden_layru = 64
output_layer = 10

# ========================
# Inicializace vah a biasů (s využitím He-inicializace)
np.random.seed(42)
Weights1 = np.random.randn(784, pocet1_hidden_layru) * np.sqrt(2.0 / 784)
Weights2 = np.random.randn(pocet1_hidden_layru, pocet2_hidden_layru) * np.sqrt(2.0 / pocet1_hidden_layru)
Weights3 = np.random.randn(pocet2_hidden_layru, output_layer) * np.sqrt(2.0 / pocet2_hidden_layru)

Bias1 = np.zeros(pocet1_hidden_layru)
Bias2 = np.zeros(pocet2_hidden_layru)
Bias3 = np.zeros(output_layer)


# ========================
# Definice aktivačních funkcí a loss funkce
def relu(x):
    return np.maximum(0, x)

def derivace_relu(x):
    return np.where(x > 0, 1, 0)

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e_z = np.exp(z)
    return e_z / np.sum(e_z, axis=1, keepdims=True)

def cross_entropy_loss(y_pred, y_true):
    y_pred = np.clip(y_pred, 1e-9, 1 - 1e-9)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def accuracy(predictions, labels):
    correct_predictions = np.sum(np.argmax(predictions, axis=1) == np.argmax(labels, axis=1))
    return correct_predictions / labels.shape[0]


history_loss = []
history_accuracy = []

# ========================
# Trénovací smyčka
print("Spouštím trénování sítě...")
for epoch in range(epochs):
    epoch_loss = 0
    correct_predictions = 0
    
    for i in range(0, len(X_train), batch_size):
        Input_cisla = X_train[i:i + batch_size]
        Ocekavany_output = y_train[i:i + batch_size]

        # Forward pass
        Layer1 = relu(np.dot(Input_cisla, Weights1) + Bias1)
        Layer2 = relu(np.dot(Layer1, Weights2) + Bias2)
        Layer_output = softmax(np.dot(Layer2, Weights3) + Bias3)

        # Výpočet loss
        loss = cross_entropy_loss(Layer_output, Ocekavany_output)
        epoch_loss += loss * len(Input_cisla)  # Přičteme loss pro mini-batch

        # Výpočet přesnosti
        correct_predictions += np.sum(np.argmax(Layer_output, axis=1) == np.argmax(Ocekavany_output, axis=1))

        # Backpropagation
        dz2 = Layer_output - Ocekavany_output
        dW3 = np.dot(Layer2.T, dz2)
        dB3 = np.sum(dz2, axis=0)

        dz1 = np.dot(dz2, Weights3.T) * derivace_relu(Layer2)
        dW2 = np.dot(Layer1.T, dz1)
        dB2 = np.sum(dz1, axis=0)

        dz0 = np.dot(dz1, Weights2.T) * derivace_relu(Layer1)
        dW1 = np.dot(Input_cisla.T, dz0)
        dB1 = np.sum(dz0, axis=0)

        # Aktualizace vah a biasů
        Weights3 -= learning_rate * dW3
        Bias3 -= learning_rate * dB3

        Weights2 -= learning_rate * dW2
        Bias2 -= learning_rate * dB2

        Weights1 -= learning_rate * dW1
        Bias1 -= learning_rate * dB1

    # Průměrná loss pro epochu
    epoch_loss /= len(X_train)
    # Přesnost pro epochu
    epoch_accuracy = correct_predictions / len(X_train)

    # Uložení metrik
    history_loss.append(epoch_loss)
    history_accuracy.append(epoch_accuracy)

    # Logování každých 10 epoch
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}")

print("Trénování dokončeno!")
# ========================
# Následuje část s GUI

# Globální proměnná, do které uložíme index aktuálně zobrazeného obrázku
current_index = None
# Proměnná pro Tkinter PhotoImage (musí být globální, aby se obrázek neztratil)
photo = None

def load_random_image():
    """Vybere náhodný obrázek z testovací sady a zobrazí jej v GUI."""
    global current_index, photo
    current_index = random.randint(0, len(X_test) - 1)
    # Použijeme .iloc pro získání řádku z DataFrame a převedeme na NumPy pole.
    img_array = (X_test.iloc[current_index].to_numpy().reshape(28, 28) * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_array, mode='L')
    photo = ImageTk.PhotoImage(pil_img)
    image_label.config(image=photo)
    result_label.config(text=f"Náhodný obrázek (index: {current_index})")


def analyze_image():
    """Provede forward pass sítí na aktuálně zobrazeném obrázku a vypíše predikci."""   
    if current_index is None:
        result_label.config(text="Nejprve vyberte obrázek!")
        return

    # Použijeme .iloc pro výběr řádku, převod na NumPy pole a následný reshape
    input_image = X_test.iloc[current_index].to_numpy().reshape(1, -1)
    
    # Forward pass sítí
    l1 = relu(np.dot(input_image, Weights1) + Bias1)
    l2 = relu(np.dot(l1, Weights2) + Bias2)
    output = softmax(np.dot(l2, Weights3) + Bias3)
    prediction = np.argmax(output)
    result_label.config(text=f"Predikované číslo: {prediction}")

# Vytvoření hlavního okna GUI
root = tk.Tk()
root.title("MNIST Analýza")
root.geometry("300x350")

# Label pro zobrazení obrázku
image_label = tk.Label(root)
image_label.pack(pady=10)

# Tlačítko pro načtení náhodného obrázku
btn_random = tk.Button(root, text="Načíst náhodný obrázek", command=load_random_image)
btn_random.pack(pady=5)

# Tlačítko pro analýzu aktuálně zobrazeného obrázku
btn_analyze = tk.Button(root, text="Analyzovat obrázek", command=analyze_image)
btn_analyze.pack(pady=5)

# Label pro zobrazení výsledku predikce
result_label = tk.Label(root, text="Zde se zobrazí výsledek...", font=("Helvetica", 12))
result_label.pack(pady=10)

# Načteme ihned při spuštění okna náhodný obrázek
load_random_image()

# Spuštění hlavní smyčky GUI
plt.figure(figsize=(12, 5))

# Graf loss
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), history_loss, marker='o', linestyle='-', color='b', label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Průběh Loss během trénování')
plt.legend()

# Graf přesnosti
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), history_accuracy, marker='o', linestyle='-', color='g', label='Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Přesnost')
plt.title('Průběh přesnosti během trénování')
plt.legend()

plt.show()
root.mainloop()
