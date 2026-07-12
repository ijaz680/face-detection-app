# Face Detection App

A real-time face detection application built with Streamlit and OpenCV DNN (ResNet-SSD).

## Features

- **Image Upload**: Detect faces from uploaded images (JPG, JPEG, PNG, WebP, BMP)
- **Webcam Capture**: Take photos directly from your webcam for face detection
- **Adjustable Confidence**: Slider to control detection sensitivity (0.1 - 0.9)
- **Advanced Detection**: Combines full-image and tiled sliding-window passes for optimal results

## How It Works

The app uses a deep learning model (ResNet-SSD) to detect faces with a two-pass strategy:

1. **Full-image pass**: Catches large faces filling most of the frame
2. **Tiled pass**: Catches small faces in crowded scenes by sliding 180x180 windows
3. **NMS merging**: Combines overlapping detections to avoid duplicates


# Create virtual environment
python -m venv myvenv
source myvenv/bin/activate  # On Windows: myvenv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`.

## Requirements

- Python 3.11+
- Streamlit
- OpenCV
- NumPy
- Pillow

## Project Structure

```
face-detection-app/
├── main.py                          # Main application
├── face-detecter/                   # DNN model files
│   ├── deploy.prototxt             # Model architecture
│   └── res10_300x300_ssd_iter_140000.caffemodel  # Trained weights
├── requirements.txt                # Dependencies
├── pyproject.toml                  # Project configuration
└── README.md                       # This file
```

## License

MIT License

## Acknowledgments

- Built with OpenCV DNN (ResNet-SSD)
- SAM AI Technologies Internship Project
