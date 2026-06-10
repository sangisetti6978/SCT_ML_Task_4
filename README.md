# Hand Gesture Recognition Project ✋✌️

This project is a complete end-to-end Deep Learning pipeline and Web Application for real-time hand gesture recognition. It uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify 10 different hand gestures.

## 🚀 Features

- **Custom CNN Model**: Trained on the extensive [leapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) dataset (approx. 20,000 images).
- **10 Gesture Classes**: Capable of detecting Palm, L-shape, Fist, OK sign, Thumb, and more.
- **Webcam Integration**: Real-time predictions via your computer's webcam directly from the browser.
- **Image Upload**: Alternatively, upload any static image to get a gesture prediction.
- **Computer Vision Preprocessing (Skin Detection)**: The model was trained on infrared sensor images (which feature bright white hands on pitch-black backgrounds). To make standard RGB webcams work flawlessly, the Flask backend uses OpenCV HSV skin-color detection to extract the user's hand and mask out the background.
- **Live Debug View**: See exactly what the neural network sees (the binary skin mask) to help debug lighting issues in real-time.
- **Training Analytics**: Displays accuracy and loss graphs dynamically on the web UI.

## 📂 Project Structure

- `app.py`: The Flask server that serves the UI and handles the backend model inference and OpenCV skin-masking preprocessing.
- `train.py`: The model architecture and training script. Dynamically loads the dataset, applies data augmentation, trains the model, and saves the `.h5` file and matplotlib graphs.
- `templates/index.html`: The front-end UI featuring modern glassmorphism design, webcam streaming, and dynamic updating.
- `static/`: Contains the generated training graphs (`training_accuracy.png`, `training_loss.png`) and the exported Keras model (`gesture_model.h5`).
- `leapGestRecog/`: The root folder containing the dataset organized by subject and gesture.

## ✋ Supported Gestures

1. `01_palm` 🖐️
2. `02_l` 👆
3. `03_fist` ✊
4. `04_fist_moved` 🤛
5. `05_thumb` 👍
6. `06_index` ☝️
7. `07_ok` 👌
8. `08_palm_moved` 👋
9. `09_c` 🫴
10. `10_down` 👇

## ⚙️ Installation & Setup

1. **Install dependencies**: Ensure you have Python installed, then install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Requirements include TensorFlow, OpenCV, Flask, Pillow, Numpy, and Matplotlib).*

2. **Dataset Setup**: Ensure the `leapGestRecog` folder is placed in the root directory. The script expects the nested structure: `leapGestRecog/00/01_palm/frame_xxxx.png`.

## 🧠 Training the Model

If you wish to retrain the model from scratch, simply run:
```bash
python train.py
```
This script will parse the `leapGestRecog` directory, compile the CNN, and run for 10 epochs. When finished, it automatically saves `gesture_model.h5` and the training graphs to the `static/` directory.

## 💻 Running the Web App

Start the Flask server to launch the web interface:
```bash
python app.py
```
Open your browser and navigate to: **http://127.0.0.1:5000**

### Troubleshooting Webcam Predictions
If the model struggles to predict your hand gestures via webcam, look at the **"What the model sees"** debug image in the UI. 
- Ensure your room is well lit.
- The skin detection algorithm looks for typical skin tones. Extreme yellow or blue lighting may cause the mask to fail.
- The debug image should show a clear white silhouette of your hand on a solid black background. If the screen is entirely white or black, adjust your lighting or angle.
