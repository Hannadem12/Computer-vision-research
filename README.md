# Computer-vision-research
This is a computer vision research project that focuses on image detection from a video. The goal is to understand cognitive development of infants using a video dataset.  
Requirements 
Python 3.9+
packages:
  ultralytics
  opencv-python
  numpy
  supervision
Install
  python -m venv .venv
  source .venv/bin/activate
  pip intall --upgrade pip
  pip install ultralytics opencv-python numpy supervision
Files & Path
Video - please insert path to the video in the video function 
output:
  video 
  CSV 
Usage 
1, put the model and video path 
2, run the script 
3, outputs: 
    video- with boxes/labels 
    CSV- table of overlap interval
Citation
Ultralytics YOLOv8: https://docs.ultralytics.com
Supervision (Roboflow): https://supervision.roboflow.com

