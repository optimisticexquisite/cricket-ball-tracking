import os
import cv2

# ==========================
# Config
# ==========================

VIDEO_PATH = "15.mov"
VIDEO_ID = "match15"
FRAMES_DIR = "frames"
LABELS_DIR = "labels"
BOX_SIZE = 24   # live preview of this size will follow the cursor


# ==========================
# Mouse callback class
# ==========================

class ClickAnnotator:
    def __init__(self):
        self.clicked = False
        self.x = -1
        self.y = -1
        self.mouse_x = -1
        self.mouse_y = -1

    def reset_click(self):
        self.clicked = False
        self.x = -1
        self.y = -1

    def callback(self, event, x, y, flags, param):
        # Always update mouse position for live preview
        self.mouse_x = x
        self.mouse_y = y

        # Left-click → save this as annotation trigger
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked = True
            self.x = x
            self.y = y


# ==========================
# Main annotation loop
# ==========================

def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: could not open video {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Opened {VIDEO_PATH}: {total_frames} frames, {width}x{height}")

    window_name = "Annotator (click=label, SPACE=skip, q/ESC=quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    annotator = ClickAnnotator()
    cv2.setMouseCallback(window_name, annotator.callback)

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        annotator.reset_click()

        while True:
            # Copy frame for drawing preview box
            display = frame.copy()

            # Draw info text
            info_text = f"{VIDEO_ID} | frame {frame_idx}/{total_frames} | SPACE=skip, click=label, q/ESC=quit"
            cv2.putText(display, info_text, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # ===== Live Bounding Box Preview =====
            mx, my = annotator.mouse_x, annotator.mouse_y
            if 0 <= mx < width and 0 <= my < height:
                half = BOX_SIZE // 2
                x1 = max(mx - half, 0)
                y1 = max(my - half, 0)
                x2 = min(mx + half, width - 1)
                y2 = min(my + half, height - 1)
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Show frame with preview box
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            # Quit
            if key in (ord('q'), 27):
                cap.release()
                cv2.destroyAllWindows()
                print("Exiting annotation.")
                return

            # Skip frame
            if key == ord(' '):  # SPACE
                frame_idx += 1
                break

            # If clicked → save annotation
            if annotator.clicked:
                x = annotator.x
                y = annotator.y

                # Compute YOLO box from click
                half = BOX_SIZE // 2
                x1 = max(int(x - half), 0)
                y1 = max(int(y - half), 0)
                x2 = min(int(x + half), width - 1)
                y2 = min(int(y + half), height - 1)

                box_w = x2 - x1
                box_h = y2 - y1
                cx = x1 + box_w / 2.0
                cy = y1 + box_h / 2.0

                cx_norm = cx / width
                cy_norm = cy / height
                w_norm = box_w / width
                h_norm = box_h / height

                # Save frame
                img_name = f"{VIDEO_ID}_{frame_idx:06d}.jpg"
                img_path = os.path.join(FRAMES_DIR, img_name)
                cv2.imwrite(img_path, frame)

                # Save YOLO label
                label_name = f"{VIDEO_ID}_{frame_idx:06d}.txt"
                label_path = os.path.join(LABELS_DIR, label_name)
                with open(label_path, "w") as f:
                    f.write(f"0 {cx_norm:.6f} {cy_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n")

                print(f"Saved: {img_path}, {label_path}  (click at x={x}, y={y})")

                frame_idx += 1
                break

        # next frame

    cap.release()
    cv2.destroyAllWindows()
    print("Finished annotation.")


if __name__ == "__main__":
    main()
