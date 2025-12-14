# Neural-network-2

Jednoduche demo trenuje plne propojenou neuronovou sit na datech MNIST jen s NumPy. Po treninku se otevre GUI v Tkinteru, kde muzes nacitat nahodne testovaci obrazky a videt predikci modelu, zatimco Matplotlib vykresli prubeh loss a accuracy.

## Pozadavky
- Python 3.9+
- Balicky: `numpy`, `scikit-learn`, `pillow`, `matplotlib` (instalace: `pip install numpy scikit-learn pillow matplotlib`)
- Tkinter je vetsinou soucasti Pythonu na Windows; kdyby chybel, nainstaluj plny Python z python.org.

## Jak spustit
1) V adresari projektu spust:  
   `python Neura2.py`
2) Skript poprve stahne MNIST z OpenML, natrainuje sit pro nastavene epochy a pote otevre GUI a grafy.
3) V GUI klikni na "Nacist nahodny obrazek" pro vyber testovaci cifry a na "Analyzovat obrazek" pro zobrazeni predikce.

## Poznamky
- Vychozi hyperparametry jsou na zacatku `Neura2.py`; men je pro experimenty s hloubkou, learning rate, velikosti batch nebo poctem epoch.
- Trenovani bezi na CPU a muze trvat par minut podle vykonu stroje.
