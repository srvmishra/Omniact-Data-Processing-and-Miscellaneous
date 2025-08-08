import os
from io import BytesIO
from PIL import ImageGrab  # works on Linux with X11
import keyboard

output_dir = "./screenshots"
os.makedirs(output_dir, exist_ok=True)

def capture_screenshot(counter):
    img = ImageGrab.grab()  # Full screen screenshot
    filename = os.path.join(output_dir, f"{counter}_original.png")
    img.save(filename)
    print(f"Saved screenshot as {filename}")

def main():
    print("Press ENTER to capture a screenshot. Press ESC to exit.")
    counter = 1
    while True:
        event = keyboard.read_event()
        if event.event_type == keyboard.KEY_DOWN:
            if event.name == 'enter':
                capture_screenshot(counter)
                counter += 1
            elif event.name == 'esc':
                print("Exiting.")
                break

if __name__ == "__main__":
    main()

'''
pip install pillow keyboard
sudo apt install scrot  # optional if you prefer using scrot for screenshots

'''