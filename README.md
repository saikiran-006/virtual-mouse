# AI Virtual Mouse using Hand Gesture Recognition

A real-time, touchless **AI Virtual Mouse** built with **Python**, **OpenCV**, **MediaPipe**, **PyAutoGUI**, and **NumPy** for Windows 11.

---

## 🌟 5 Essential Hand Gestures

| # | Action | Hand Gesture | Behavior & Visual Feedback |
| :-: | :--- | :--- | :--- |
| **1** | **Move Cursor** | **Index Finger Raised** | Smoothly moves the cursor by tracking your index fingertip with velocity-adaptive jitter filtering. |
| **2** | **Left Click** | **Thumb + Index Pinch** | Touch thumb and index fingertips together. Triggers **exactly one click per pinch**; locks cursor in place during pinch to prevent target slip. |
| **3** | **Right Click** | **Index + Middle Raised (Stationary)** | Raise both index and middle fingers. Triggers **one right-click** when recognized. |
| **4** | **Scroll** | **Index + Middle Raised (Moving)** | Keep index and middle fingers raised and move hand **UP** to scroll up, or **DOWN** to scroll down. |
| **5** | **Pause / Resume** | **Open Palm (Hold ~0.6s)** | Show an open palm to toggle mouse tracking pause/resume. Can also press `P` on keyboard. |

* **Safe Exit**: Press `ESC` in the webcam feed window to safely release all mouse states and close the camera.

---

## 🚀 How to Run the Application

Execute this command in your project terminal:

```powershell
.\.venv\Scripts\python.exe main.py
```

---

## 🛠️ Automated Test Suite

Run the unit and integration test suite to verify all gestures and detectors:

```powershell
.\.venv\Scripts\python.exe test_app.py
```
