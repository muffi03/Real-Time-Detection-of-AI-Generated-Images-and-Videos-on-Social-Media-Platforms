import tkinter as tk
import pyautogui
import numpy as np
import cv2
from predict import predict_image


#overlay purpose
root = tk.Tk()
root.overrideredirect(True)
root.attributes("-topmost", True)
root.attributes("-alpha", 0.92)
root.configure(bg="#302F2F")


screen_w = root.winfo_screenwidth()
root.geometry(f"260x110+{screen_w-300}+60")



def start_move(event):
    root.x = event.x
    root.y = event.y

def move_window(event):
    root.geometry(f"+{event.x_root-root.x}+{event.y_root-root.y}")

root.bind("<Button-1>", start_move)
root.bind("<B1-Motion>", move_window)



title = tk.Label(
    root,
    text="AI CONTENT DETECTOR",
    font=("Helvetica", 12, "bold"),
    fg="white",
    bg="#302F2F"
)

status = tk.Label(
    root,
    text="Scanning...",
    font=("Helvetica", 14),
    fg="white",
    bg="#302F2F"
)

confidence = tk.Label(
    root,
    text="Confidence: --",
    font=("Helvetica", 11),
    fg="white",
    bg="#302F2F"
)

indicator = tk.Canvas(
    root,
    width=20,
    height=20,
    bg="#302F2F",
    highlightthickness=0
)

circle = indicator.create_oval(2,2,18,18, fill="gray")

title.pack(pady=(6,2))
indicator.pack()
status.pack()
confidence.pack()

print("AI overlay running...")



def detect():

    screenshot = pyautogui.screenshot()
    frame = np.array(screenshot)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    label, conf = predict_image(frame)

    status.config(text=label)
    confidence.config(text=f"Confidence: {conf:.2f}")

    if label == "REAL IMAGE":
        indicator.itemconfig(circle, fill="#00ff88")
    else:
        indicator.itemconfig(circle, fill="#ff3b3b")

    root.after(1000, detect)

detect()

root.mainloop()