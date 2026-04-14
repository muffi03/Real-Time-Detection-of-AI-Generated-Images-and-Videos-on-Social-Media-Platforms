# Real-Time Detection of AI-Generated Images and Videos on Social Media

A real-time AI content detection system that identifies **AI-generated images and videos directly from the screen**. The system uses a deep learning model trained on large datasets of synthetic and real images and displays results through a **live overlay HUD**, allowing users to monitor content while browsing social media platforms.

---

## Overview

With the rise of generative models such as Stable Diffusion, Midjourney, and DALL·E, distinguishing AI-generated content from real media has become increasingly difficult. This project demonstrates a practical solution that:

- Detects AI-generated images in real time
- Monitors screen content automatically
- Provides visual feedback through a floating overlay
- Supports frame-based detection for videos

The system is designed as a **lightweight desktop monitoring tool** that can analyze media from platforms like:

- Instagram  
- TikTok  
- YouTube  
- WhatsApp  
- Twitter/X  

---

## Key Features

- Real-time screen monitoring
- AI vs real image classification
- Transparent floating overlay HUD
- Video frame analysis
- Fast inference using a trained CNN / transfer learning model
- Modular Python architecture

---

## System Architecture

```
Screen Capture
      │
      ▼
Frame Extraction
      │
      ▼
Image Preprocessing
      │
      ▼
Deep Learning Model
      │
      ▼
Prediction (AI / Real)
      │
      ▼
Overlay Display
```

---

## Project Structure

```
Real-Time-AI-Detection/

src/
   model.py
   predict.py
   screen_monitor.py
   video_detector.py
   utils.py

models/
   cnn_detector.h5

dataset/
   train/
       ai/
       real/
   validation/
       ai/
       real/

test_images/
   test_ai.jpg
   test_real.jpg

README.md
requirements.txt
```

---

## Dataset

The model is trained on the **CIFAKE dataset**, which contains large numbers of synthetic and real images.

Dataset composition:

- AI-generated images
- Real images from CIFAR-10

Training structure:

```
dataset/
   train/
      ai/
      real/

   validation/
      ai/
      real/
```

This dataset helps the model learn visual artifacts and patterns commonly found in AI-generated images.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/real-time-ai-detection.git
cd real-time-ai-detection
```

Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training the Model

To train the AI detection model:

```bash
python src/train_model.py
```

After training, the model is saved as:

```
models/cnn_detector.h5
```

---

## Running Real-Time Detection

Start the screen monitoring system:

```bash
python src/screen_monitor.py
```

The system will:

1. Capture the screen  
2. Analyze visible media  
3. Display a floating overlay showing detection results  

Example overlay output:

```
AI CONTENT DETECTOR
Status: AI GENERATED
Confidence: 0.91
```

---

## Video Detection

To detect AI-generated content in videos:

```bash
python src/video_detector.py
```

The script extracts frames and runs the AI detection model on each frame.

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- PyAutoGUI
- NumPy
- Tkinter (overlay interface)

---

## Applications

- Social media moderation
- Misinformation detection
- Deepfake monitoring
- Digital content verification
- Research in AI-generated media detection

---

## Future Improvements

- Grad-CAM visualization for explainable AI
- Browser extension integration
- GPU-accelerated inference
- Support for additional generative models
- Cloud-based moderation APIs

---

## Author

**Muffadal Bootwala**  
B.Tech Computer Science (AI & Data Science)

---
