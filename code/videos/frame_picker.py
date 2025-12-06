import os
import cv2

def pick_frames_from_video(
    video_path: str,
    output_dir: str,
    step: int = 10,
    start_frame: int = 0,
):
    """
    Interactively browse through a video, showing every `step`-th frame.
    Keys:
        s - save current frame as image
        n or space - next frame
        q - quit
    """

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: could not open video {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Opened {video_path} with {total_frames} frames")

    # Start from a given frame index if you want
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_idx = start_frame
    saved_count = 0

    window_name = "Frame Picker (s=save, n/space=next, q=quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or read error.")
            break

        # Overlay frame index on the image
        text = f"Frame: {current_idx}"
        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(0) & 0xFF  # wait until key press

        if key == ord("q"):
            print("Quitting.")
            break
        elif key == ord("s"):
            # Save frame
            out_name = f"frame_{current_idx:06d}.jpg"
            out_path = os.path.join(output_dir, out_name)
            cv2.imwrite(out_path, frame)
            saved_count += 1
            print(f"Saved {out_path} (total saved: {saved_count})")

            # Move ahead by `step` frames
            current_idx += step
            if current_idx >= total_frames:
                print("Reached end of video.")
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_idx)

        elif key == ord("n") or key == 32:  # 'n' or space
            # Just go to next step without saving
            current_idx += step
            if current_idx >= total_frames:
                print("Reached end of video.")
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_idx)

        else:
            # Any other key = same as next
            current_idx += step
            if current_idx >= total_frames:
                print("Reached end of video.")
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_idx)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Total saved frames: {saved_count}")


if __name__ == "__main__":
    # Example usage
    video_path = "2.mov"
    output_dir = "picked_frames/2"
    step = 5  # show every 10th frame; decrease if you want denser sampling

    pick_frames_from_video(video_path, output_dir, step=step)
