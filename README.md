# ParallelVision AI — Distributed Face & Feature Detection

## Project Overview
ParallelVision AI is a high-performance computer vision system designed to detect faces and facial features within video streams. 
It leverages **MS-MPI** (Message Passing Interface via `mpi4py`) to distribute frame-by-frame video processing across multiple CPU cores, achieving significant speedups over traditional sequential execution.

The system uses specialized OpenCV Haar Cascade models to automatically detect:
- Faces
- Eyes
- Noses
- Mouths/Lips
- Left & Right Ears

The system supports:
- **Parallel processing** of video chunks using Master-Worker topology (`scatter` and `gather`).
- **Comprehensive Feature Detection** using histogram equalization for improved contrast.
- **Web-based interface** (Flask) for easy video uploads and result downloads.
- **Performance benchmarking**, comparing Total MPI Time vs. Sequential Time.

This helps developers and researchers understand how Distributed Computing (PDC) can dramatically accelerate computationally intensive AI tasks.

## Purpose
The purpose of this repository is to demonstrate how distributed computing principles can automate and accelerate complex video processing pipelines. By splitting video frames and processing them concurrently, we prove that multi-core scaling significantly reduces execution time.

## Features
- **Parallel Distribution:** Master node splits video frames and distributes them to Worker nodes using `comm.scatter()`.
- **Worker Execution:** Workers process their chunks independently and return them using `comm.gather()`.
- **Computer Vision Pipeline:** Advanced detection mapping bounding boxes with specific colors for each facial feature.
- **Web Interface:** Clean, modern UI for uploading `.mp4` videos and retrieving the processed outputs.
- **Benchmarking:** Real-time logging of execution time and worker logs to demonstrate the speedup achieved.

## Architecture
<img src="pdc_architecture.svg" alt="Architecture Diagram" width="800"/>

**Pipeline:**
1. **User Interface** → User uploads an `.mp4` video via the Flask web app.
2. **Flask Backend** → Triggers the MS-MPI process (`mpiexec -n 4 python main_mpi.py`).
3. **Master Process (Rank 0)** → Extracts frames from the video and calculates chunks.
4. **MPI Scatter** → Distributes frame chunks to available worker processes.
5. **Worker Processes** → Apply OpenCV Haar Cascades to each frame to detect features.
6. **MPI Gather** → Workers return processed frames to the Master.
7. **Reconstruction** → Master compiles the frames back into an `.mp4` video and returns it to the user.

## Prerequisites
- Python 3.10+
- MS-MPI SDK & Runtime (Required for Windows MPI)
- OpenCV
- Flask
- mpi4py

## Setup Instructions
1. **Clone & setup:**
```bash
git clone https://github.com/<your-username>/ParallelVision-AI.git
cd PDC_FACE_DETECTION
```

2. **Install MS-MPI:**
Download and install both the `msmpisetup.exe` and `msmpisdk.msi` from the official Microsoft MPI website.

3. **Create a virtual environment (Optional but recommended):**
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/Mac
```

4. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Project Structure
```text
PDC_FACE_DETECTION/
├── models/                       # Haar Cascade XML models for feature detection
├── static/                       # CSS styles (style.css)
├── templates/                    # HTML views (index.html)
├── uploads/                      # Temporary storage for uploaded raw videos
├── outputs/                      # Storage for processed output videos
├── app.py                        # Main Flask application
├── face_detection.py             # OpenCV detection logic (faces, eyes, lips, etc.)
├── main_mpi.py                   # Distributed processing logic (Master/Worker)
├── video_utils.py                # Video frame extraction and reconstruction
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## Configuration
**1. Run Web App**
Start the Flask server:
```bash
python app.py
```
Then open:
http://127.0.0.1:5000

Upload a `.mp4` video file and click to process it. The backend will automatically trigger the MPI execution.

## Results
- **Significant Speedup:** Parallel execution via MS-MPI reduces video processing time almost linearly with the number of cores allocated.
- **Accurate Detection:** Histogram equalization ensures robust feature detection across varying lighting conditions.

## Contributing
Contributions are welcome! Please feel free to submit issues or pull requests.
