\# 🚗 Automatic Number Plate Recognition (ANPR)



\## Detection and Recognition of Car License Plates Using Video in Real Time



An Automatic Number Plate Recognition (ANPR) system developed to detect vehicle license plates from video, process the detected plate regions, and recognize license plate characters using computer vision, object detection, image preprocessing, and OCR techniques.



The project is designed with a focus on Indian vehicle license plates and includes a real-time video processing pipeline for vehicle/license-plate detection and character recognition.



\---



\## 📌 Project Overview



Automatic Number Plate Recognition is a computer vision technology used to automatically detect and read vehicle registration plates from images or video.



This project aims to develop an ANPR pipeline capable of:



\- Detecting number plates from video frames

\- Extracting the detected license plate region

\- Preprocessing the plate image for OCR

\- Recognizing license plate characters

\- Improving recognition consistency using multiple observations

\- Processing video continuously

\- Displaying recognized plate results during processing



The system combines object detection, tracking, image preprocessing, OCR, and result-consensus techniques to improve recognition reliability.



\---



\## 🎯 Objectives



The main objectives of this project are:



1\. Detect vehicle license plates from video frames.

2\. Extract and process the detected plate regions.

3\. Recognize alphanumeric characters from license plates using OCR.

4\. Improve OCR reliability through image preprocessing.

5\. Use multiple observations of the same plate to improve recognition consistency.

6\. Process video frames in a real-time-oriented pipeline.

7\. Provide readable recognition results to the user.

8\. Develop a modular and extensible ANPR system.



\---



\## ✨ Key Features



\- 🎥 Video-based ANPR processing

\- 🔍 License plate detection

\- 🧠 OCR-based character recognition

\- 🖼️ License plate image preprocessing

\- 📊 Multi-frame recognition/consensus

\- 🚘 Support for Indian-style vehicle number plates

\- ⚡ Real-time-oriented processing pipeline

\- 🧩 Modular Python architecture

\- 🧪 Dedicated testing and debugging scripts

\- 📁 Separate processing modules for detection, OCR, and consensus



\---



\## 🏗️ System Workflow



```text

&#x20;                   Input Video

&#x20;                        │

&#x20;                        ▼

&#x20;                Video Frame Capture

&#x20;                        │

&#x20;                        ▼

&#x20;               License Plate Detection

&#x20;                        │

&#x20;                        ▼

&#x20;                Plate Region Cropping

&#x20;                        │

&#x20;                        ▼

&#x20;             Image Preprocessing

&#x20;                        │

&#x20;                        ▼

&#x20;                   OCR Engine

&#x20;                        │

&#x20;                        ▼

&#x20;            Character Recognition

&#x20;                        │

&#x20;                        ▼

&#x20;             Multi-Frame Consensus

&#x20;                        │

&#x20;                        ▼

&#x20;            Final Plate Recognition

&#x20;                        │

&#x20;                        ▼

&#x20;                 Display / Output


---

## 🛠️ Technologies Used

- Python 3.10
- OpenCV
- Roboflow Inference API
- RF-DETR-based license plate detection
- PaddleOCR
- Supervision
- ByteTrack
- NumPy
- Python Dotenv

---

## 💻 Requirements

Before running the project, make sure you have:

- Python 3.10
- Internet connection
- A valid Roboflow API key
- A system capable of running the required computer-vision and OCR dependencies

GPU support is recommended for faster processing.

---

## ⚙️ Installation

### 1. Clone the repository

```powershell
git clone https://github.com/yvishnoi30/ANPR-India.git
cd ANPR-India 

---

## 🔐 Roboflow API Configuration

This project uses the public Roboflow model:

indian-anpr-sh7yg/4

The model weights are hosted by Roboflow and are not included in this repository.

Create a .env file in the project root.

Add your own Roboflow API key:

ROBOFLOW_API_KEY=YOUR_ROBOFLOW_API_KEY

Never commit or share your .env file or API key.

The .gitignore file already protects .env and .env.*.

---

## ▶️ Running the Project

After configuring your API key, run:

python .\scripts\main.py

---

Project: Detection and Recognition of Car License Plate Using Video in Real Time



Yash Vishnoi

---

## 📌 Academic Project

This project is developed as an academic project focused on computer vision, object detection, OCR, tracking, and real-time video processing.

---

## 📄 License

This project is intended for academic and educational purposes.

---

## 🎥 Project Demo

Watch the ANPR system in action:

https://youtube.com/shorts/zoyYVv1ETdc
