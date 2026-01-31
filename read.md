# 🐱🐶 Cats vs Dogs Image Classification using SVM

A machine learning project that classifies images of **cats and dogs** using **Histogram of Oriented Gradients (HOG)** features and a **Support Vector Machine (SVM)** classifier.  
This project uses the **Kaggle Dogs vs Cats (PetImages)** dataset and focuses on a classical ML approach rather than deep learning.

---

## 📂 Project Structure

PRODIGY_ML_Task-03/
├── PetImages/
│ ├── Cat/
│ └── Dog/
├── prodigy3.py
└── README.md


- **PetImages/Cat** → Cat images  
- **PetImages/Dog** → Dog images  
- **prodigy3.py** → Main training, testing, and visualization script  

---

## 🚀 Features

- Binary image classification (Cat vs Dog)
- HOG feature extraction
- Linear Support Vector Machine
- Feature scaling with StandardScaler
- Stratified train-test split
- Visualization of predictions
- Handles corrupted images gracefully
- Optimized for local execution (limited dataset size)

---

## 🧠 Methodology

1. Load images from class-wise folders  
2. Convert images to grayscale and resize  
3. Extract HOG features from each image  
4. Normalize features using standard scaling  
5. Train a linear SVM classifier  
6. Evaluate accuracy on test data  
7. Visualize predictions for both classes  

---

## 📊 Results

- Typical accuracy: **60% – 75%**
- Performance depends on:
  - Number of images per class
  - Image quality
  - HOG parameter settings

This accuracy is expected for **classical ML models** on raw image data.

---

## 🖼️ Sample Output

- Console displays classification accuracy
- Matplotlib windows show predicted vs actual labels
- Both **Cat** and **Dog** predictions are visualized

---

## ⚠️ Notes

- The PetImages dataset contains **corrupted JPEG files**
- Such images are automatically skipped during loading
- Training on the full dataset is slow on standard laptops
- Dataset size is capped for faster execution

---

## 🔧 Customization

You can easily modify:
- Number of images per class
- Image size
- HOG parameters
- SVM kernel and regularization value

---

## 📈 Future Improvements

- Add confusion matrix and classification report
- Save and reload trained model
- Hyperparameter tuning
- Switch to CNN-based models for higher accuracy
- Run on full dataset using Google Colab or GPU

---

## 👤 Author

**Om Khatavkar**