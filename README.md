git clone <https://github.com/owxr11/ia-mlp>
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import cv2, numpy, pandas; print(cv2.__version__)"