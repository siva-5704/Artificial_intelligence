import cv2
import numpy as np
import pyautogui

# Constants
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
MOUSE_SPEED = 20  # Adjust mouse speed as needed
MIN_EYE_DISTANCE = 20  # Minimum distance between eyes for stable tracking

# Initialize webcam
cap = cv2.VideoCapture(0)

# Load Haar cascade for eye detection
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Initialize variables for previous eye positions
prev_eye_x, prev_eye_y = 0, 0

# Main loop
while True:
    # Capture frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect eyes
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Draw rectangles around detected eyes
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
        eye_center_x = ex + ew // 2
        eye_center_y = ey + eh // 2

        # Check if eye position is stable
        if abs(eye_center_x - prev_eye_x) > MIN_EYE_DISTANCE or abs(eye_center_y - prev_eye_y) > MIN_EYE_DISTANCE:
            # Map eye position to screen coordinates
            cursor_x = int((eye_center_x / frame.shape[1]) * SCREEN_WIDTH)
            cursor_y = int((eye_center_y / frame.shape[0]) * SCREEN_HEIGHT)

            # Smooth cursor movement
            cursor_x = int(prev_eye_x + (cursor_x - prev_eye_x) / MOUSE_SPEED)
            cursor_y = int(prev_eye_y + (cursor_y - prev_eye_y) / MOUSE_SPEED)

            # Move mouse cursor
            pyautogui.moveTo(cursor_x, cursor_y, duration=0.1)

            # Update previous eye positions
            prev_eye_x, prev_eye_y = cursor_x, cursor_y

    # Display frame
    cv2.imshow('Eye Controlled Mouse', frame)

    # Exit loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
