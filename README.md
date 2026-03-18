---
# 1. DATA *(kaggle)*
---

### **DATASET** > *https://www.kaggle.com/datasets/ahmedxc4/skin-ds*
- A dataset for **14 types of skin lesions** classification consisted of merging HAM10000(2019) and MSLDv2.0
- *Actinic keratoses, Basal cell carcinoma, Benign keratosis-like-lesions, Chickenpox, Cowpox, Dermatofibroma, Healthy, HFMD, Measles, Melanocytic nevi, Melanoma, Monkeypox, Squamous cell carcinoma, Vascular lesions*
- **DOWNLOAD** > `kaggle datasets download -d ahmedxc4/skin-ds`


---
# 2. MODEL *(.ipynb)*
---

### **1. first_module** >
- Inicializácia a preskúmanie datasetu
- Zistenie počtu obrázkov v jednotlivých triedach
- Overenie štruktúry a veľkosti obrázkov
- Vizualizácia rozdelenia tried (histogram, grafy)
- Identifikácia prípadných anomálií alebo chýb v dátach

### **2. second_module** >
- Predspracovanie obrázkov (resize, normalizácia)
- Výber **7 najpočetnejších tried** pre hlavný model
- Vytvorenie zloženej triedy **"other"** z 7 menej početných tried
- Rozdelenie datasetu na **train / validation / test** sety
- Export pripravených dát a labelov pre tréning

### **3. third_module** >
- Vytvorenie CNN modelu na báze **EfficientNet B0**
- Použitie **transfer learningu** s ImageNet váhami
- Prispôsobenie klasifikačnej vrstvy pre 8 tried
- Nastavenie hyperparametrov (learning rate, batch size, optimizer)
- Tréning modelu na prepared train set a validácia na val set
- Ukladanie najlepšieho modelu (checkpointing)

---
# 3. STREAMLIT *(app.py)*
---

- Webová aplikácia pre klasifikáciu obrázkov pokožky
- Použitie Streamlit pre jednoduché nahratie obrázka
- Predspracovanie obrázka rovnakým spôsobom ako pri tréningu
- Predikcia s natrenovaným EfficientNet modelom
- Zobrazenie výslednej triedy a pravdepodobnosti
- Intuitívne UI pre testovanie modelu s vlastnými obrázkami

