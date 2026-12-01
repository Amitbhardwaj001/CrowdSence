"""Start the CrowdSense dashboard: python run.py  ->  http://127.0.0.1:5000"""
import os

from crowdsense.app import create_app, ensure_models

if __name__ == "__main__":
    ensure_models()                       # first run only: trains the arrival model and runs the study
    port = int(os.environ.get("PORT", 5000))
    print(f"CrowdSense running at http://127.0.0.1:{port}")
    create_app().run(host="127.0.0.1", port=port, debug=False, threaded=True)
