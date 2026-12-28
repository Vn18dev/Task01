# Car Color Detection & People Counter

Streamlit app for detecting cars and pedestrians, classifying car colors, and
showing the traffic-signal simulation summary.

## Run locally

From this project directory:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app supports uploaded images and a built-in synthetic sample scene.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Create an app in [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository and branch, and set the main file path to
   `streamlit_app.py`.
4. Choose Python 3.11.

Python dependencies are installed from `requirements.txt`; Linux runtime
libraries required by OpenCV are installed from `packages.txt`. If custom
detector weights (`runs_detect/car_person_detector/weights/best.pt`) or a
trained color model (`car_color_classifier.pt`) are not included, the app uses
pretrained YOLOv8n and HSV color classification in `auto` mode.

After changing these deployment files, push the commit to GitHub and reboot or
redeploy the app so Community Cloud installs the system packages.
