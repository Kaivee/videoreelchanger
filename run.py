import os
import sys
import time
import webbrowser
import threading
import uvicorn

def open_browser():
    """Wait for server to start, then open standard browser."""
    time.sleep(1.5)
    url = "http://127.0.0.1:8000"
    print(f"\n[INFO] Opening application at: {url}")
    webbrowser.open(url)

if __name__ == "__main__":
    print("====================================================")
    print("    OTT-to-Vertical (9:16) Smart Cropper Server     ")
    print("====================================================")
    print("[INFO] Starting local Web Application...")
    
    # Start browser opener thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start Uvicorn Server (reload set to False for production/local stability)
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
