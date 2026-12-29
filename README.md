# Car Color Detection & People Counter 🚗

An AI-powered computer vision application that detects vehicles and pedestrians in traffic scenes, identifies car colors, counts detected objects, and simulates traffic signal behavior.

The project combines YOLOv8 object detection, MobileNetV2-based car color classification, OpenCV image processing, and a Streamlit web interface to demonstrate an intelligent traffic monitoring system.

## ✨ Features

- Vehicle detection using YOLOv8.
- Pedestrian detection in traffic scenes.
- Car color classification using MobileNetV2.
- OpenCV HSV-based color classification fallback.
- Automatic vehicle and pedestrian counting.
- Detection of blue-colored vehicles.
- Custom bounding box visualization.
- Simulated intelligent traffic signal control.
- Synthetic traffic scene generation.
- Interactive Streamlit web interface.
- Downloadable annotated images and JSON reports.
- Deployment support through Streamlit Community Cloud.

## ⚙️ System Overview

The application follows this processing pipeline:

```text
Uploaded Traffic Image
          |
          v
    Image Processing
          |
          v
   YOLOv8 Detection
          |
          v
  Vehicle / Person Detection
          |
          v
    Object Extraction
          |
          v
    Car Color Detection
      /           \
     v             v
 MobileNetV2     OpenCV HSV
  Classifier     Classifier
      \           /
       v         v
       Color Classification
               |
               v
       Object Counting
               |
               v
     Traffic Signal Logic
               |
               v
     Annotated Image
               |
               v
       Streamlit Results
```

## 🚘 Object Detection

The project uses **YOLOv8n** for detecting vehicles and pedestrians in traffic images.

The detection pipeline supports:

- Cars
- Buses
- Trucks
- Pedestrians

The application supports different detector modes:

| Mode | Description |
|---|---|
| Auto | Loads the custom model when available, otherwise uses pretrained YOLOv8n |
| Pretrained | Uses pretrained YOLOv8n weights |
| Custom | Uses the custom-trained detection model |

### Model Weights

The pretrained model:

```text
yolov8n.pt
```

The custom-trained model:

```text
runs_detect/
└── car_person_detector/
    └── weights/
        └── best.pt
```

## 🎨 Car Color Classification

The project uses two approaches for identifying vehicle colors.

### 1. MobileNetV2 CNN

MobileNetV2 is used as the deep learning-based car color classifier.

- Uses ImageNet-pretrained MobileNetV2 weights.
- Freezes the convolutional backbone.
- Fine-tunes a classification head.
- Uses CrossEntropyLoss.
- Uses the Adam optimizer.
- Learning rate: 0.001.
- Applies image augmentation using RandomHorizontalFlip and ColorJitter.

### 2. OpenCV HSV Color Classification

An HSV-based color classification method is available as a fallback.

The system:

1. Extracts the detected car region.
2. Crops the central portion of the bounding box to reduce background noise.
3. Converts the image from BGR to HSV color space.
4. Separates achromatic and chromatic pixels.
5. Uses hue and saturation information to estimate the vehicle color.

Supported color categories include:

- Red
- Yellow
- Green
- Blue
- Gray
- Black
- White
- Silver

**Note:** Actual classification results depend on the trained model and the image conditions.

## 🚦 Intelligent Traffic Signal Simulation

The application simulates traffic signal behavior using the number of detected vehicles and pedestrians.

### Signal Logic

| Condition | Signal Behavior |
|---|---|
| Two or more pedestrians and two or fewer cars | Pedestrian crossing mode |
| Vehicles detected without pedestrian priority | Vehicle green signal |
| No cars or pedestrians | Idle standby / flashing yellow |

### Vehicle Green Duration

The vehicle green duration is calculated using:

```python
green_duration = min(60, 15 + car_count * 5)
```

### Blue Car Alert

The application also identifies blue-colored vehicles.

When blue cars are detected:

- The blue vehicle count is updated.
- A blue car alert is activated.
- Blue vehicles receive a red bounding box.

## 📦 Bounding Box Visualization

Different bounding box colors are used to distinguish detected objects:

| Bounding Box | Meaning |
|---|---|
| Red | Blue-colored vehicles |
| Blue | Other colored vehicles |
| Green | Pedestrians |

This makes it easier to understand the detection results visually.

## 🧪 Synthetic Traffic Scene

The application supports synthetic traffic scene generation for testing and demonstration purposes.

Example simulation output:

```json
{
  "car_count": 4,
  "person_count": 2,
  "blue_car_count": 2,
  "color_breakdown": {
    "blue": 2,
    "silver": 1,
    "red": 1
  },
  "signal_phase": "VEHICLE_GREEN (35s)",
  "blue_car_alert": true
}
```

## 🖥️ Streamlit Application

The project provides an interactive web interface built using Streamlit.

### Application Features

- Upload traffic images.
- Generate synthetic traffic scenes.
- Select object detector mode.
- Select car color classifier mode.
- Adjust detection confidence threshold.
- View original and annotated images.
- Display total car count.
- Display total pedestrian count.
- Display blue car count and alerts.
- View vehicle color distribution.
- Download annotated images.
- Download JSON detection reports.

### Configuration Options

| Parameter | Description |
|---|---|
| Confidence Threshold | Controls the minimum detection confidence |
| Detector Mode | Selects automatic, pretrained, or custom detection |
| Color Classifier Mode | Selects automatic, HSV, or CNN classification |

Default confidence threshold: `0.35`

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Vn18dev/car-color-detection-model.git
```

### 2. Navigate to the Project Directory

```bash
cd car-color-detection-model
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Usage

### Run the Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser.

### Run the Detection Pipeline

The main detection and processing logic is implemented in:

```text
car_color_detection.py
```

Use the Streamlit application for interactive image-based detection and visualization.

## ☁️ Streamlit Deployment

The project can be deployed using **Streamlit Community Cloud**.

1. Push the project repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the repository.
5. Set the main application file to:

```text
streamlit_app.py
```

6. Deploy the application.

### Deployment Requirements

Ensure the repository contains:

```text
requirements.txt
packages.txt
streamlit_app.py
car_color_detection.py
```

Also ensure that the required model weights are available to the application. Large model files may require an external hosting solution if they exceed GitHub or deployment storage limits.

## 📁 Project Structure

```text
car-color-detection-model/
│
├── car_color_detection.py
│   # YOLOv8 detection, MobileNetV2 color classification,
│   # HSV fallback, processing pipeline and CLI
│
├── streamlit_app.py
│   # Streamlit web interface
│
├── requirements.txt
│   # Python dependencies
│
├── packages.txt
│   # System dependencies
│
├── simulation_report.json
│   # Sample simulation output
│
└── README.md
```

## 📊 Technologies Used

- Python
- YOLOv8
- PyTorch
- MobileNetV2
- OpenCV
- NumPy
- Streamlit
- Pillow
- Ultralytics

## ⚠️ Limitations

- Lighting conditions, reflections, and shadows can affect color classification.
- Silver, gray, and white vehicles may be difficult to distinguish.
- Detection performance depends on image quality and model confidence.
- Real-time performance depends on available hardware.
- Traffic signal behavior is simulated and is not connected to actual traffic infrastructure.
- The system does not currently provide persistent multi-frame vehicle tracking.

## 🔮 Future Improvements

- Integrate real-time CCTV or RTSP video streams.
- Add multi-object tracking using ByteTrack.
- Improve vehicle color classification with larger datasets.
- Add multi-lane traffic monitoring.
- Implement adaptive traffic signal timing.
- Improve low-light vehicle detection.
- Add traffic density analysis and historical reports.
- Integrate real-world traffic monitoring dashboards.

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering

**GitHub Repository:** [car-color-detection-model](https://github.com/Vn18dev/car-color-detection-model)

## 📄 License

This project is intended for educational and research purposes. Add an appropriate open-source license before distributing the repository.
