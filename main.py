from ultralytics import YOLO
import cv2
import numpy as np

# Load model globally
model = YOLO("models/yolo11n-seg.pt")



def remove_object(image_path, output_path="outputs/image_object_removed.jpg"):
    image = cv2.imread(image_path)
    # get objects and masks
    results = model(image_path)

    result = results[0]
    names = result.names

    # Print all unique detected classes
    detected = {}
    for i, box in enumerate(result.boxes):
        class_name = names[int(box.cls)]
        detected[class_name] = i
    # get user input
    print("Detected objects:", detected)
    target_class = input("Enter the class name to remove: ")
    while target_class not in detected:
        print(f"'{target_class}' not found in detected objects.")
        target_class = input("Enter the class name to remove: ")

    h, w = image.shape[:2]
    idx = detected[target_class]
    # Get selected mask
    mask_tensor = result.masks.data[idx].cpu().numpy()
    # Resize to original image size
    mask_resized = cv2.resize(mask_tensor, (w, h))
    # Convert to a binary mask
    binary_mask  = (mask_resized > 0.5).astype(np.uint8) * 255

    # Inpaint in the object place
    output = cv2.inpaint(image, binary_mask, inpaintRadius=10, flags=cv2.INPAINT_TELEA)
    # Save image
    cv2.imwrite(output_path, output)
    return output


def object_replacement(image_path, replacement_path, target_class, output_path="outputs/image_replaced.jpg"):

    image  = cv2.imread(image_path)
    h, w   = image.shape[:2]

    results = model(image_path)
    result  = results[0]
    names   = result.names

    detected = {}
    for i, box in enumerate(result.boxes):
        detected[names[int(box.cls)]] = i

    if target_class not in detected:
        print(f"'{target_class}' not found in detected objects.")
        return None

    replacement = cv2.imread(replacement_path)
    if replacement is None:
        print(f"Could not load replacement image from '{replacement_path}'.")
        return None

    # Get bounding box
    idx = detected[target_class]
    x1, y1, x2, y2 = map(int, result.boxes[idx].xyxy[0])
    box_w, box_h = x2 - x1, y2 - y1

    replacement_resized = cv2.resize(replacement, (box_w, box_h))

    # Get selected mask
    mask_tensor  = result.masks.data[idx].cpu().numpy()
    # Resize to original image size
    mask_resized = cv2.resize(mask_tensor, (w, h))
    # Convert to a binary mask
    binary_mask  = (mask_resized > 0.5).astype(np.uint8) * 255

    # Put the replacement into the image
    canvas = image.copy()
    canvas[y1:y2, x1:x2] = replacement_resized

    # Apply seamless clone
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    output = cv2.seamlessClone(canvas, image, binary_mask, center, cv2.NORMAL_CLONE)

    # Save image
    cv2.imwrite(output_path, output)
    return output


def background_removal(image_path, output_path="outputs/image_bg_removed.png"):

    image  = cv2.imread(image_path)
    h, w   = image.shape[:2]

    result = model(image_path)[0]

    # get and combine foreground masks
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for mask in result.masks.data:
        mask_resized = cv2.resize(mask.cpu().numpy(), (w, h))
        binary = (mask_resized > 0.5).astype(np.uint8) * 255
        combined_mask = cv2.bitwise_or(combined_mask, binary)

    # Perform edge feathering
    combined_mask = cv2.GaussianBlur(combined_mask, (21, 21), 0)

    # Produce RGBA output
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = combined_mask   # foreground mask

    # Save image
    cv2.imwrite(output_path, rgba)
    return rgba


def background_replacement(image_path, background_path, output_path="outputs/image_bg_replaced.jpg"):
    image      = cv2.imread(image_path)
    background = cv2.imread(background_path)
    h, w       = image.shape[:2]

    # Remove background
    rgba = background_removal(image_path)

    # Extract the alpha channel as the blend mask
    alpha = rgba[:, :, 3] / 255.0
    alpha = alpha[:, :, np.newaxis]

    # Resize background to match original image
    background = cv2.resize(background, (w, h))

    # Combine foreground onto new background
    foreground = cv2.cvtColor(rgba, cv2.COLOR_BGRA2BGR)
    output     = (foreground * alpha + background * (1 - alpha)).astype(np.uint8)

    # Save image
    cv2.imwrite(output_path, output)
    return output


# Interactive menu to try the functions
def main():
    menu = """
┌─────────────────────────────────────────┐
│       YOLO Image Manipulation Tool      │
├─────────────────────────────────────────┤
│  1. Remove object                       │
│  2. Replace object                      │
│  3. Remove background                   │
│  4. Replace background                  │
│  0. Exit                                │
└─────────────────────────────────────────┘
"""
    while True:
        print(menu)
        choice = input("Select an option: ").strip()

        if choice == "0":
            print("Bye!")
            break

        elif choice == "1":
            image_path  = input("Image path: ").strip()
            output_path = input("Output path [image_object_removed.jpg]: ").strip() or "outputs/image_object_removed.jpg"
            result = remove_object(image_path, output_path)
            if result is not None:
                print(f"Saved → {output_path}")

        elif choice == "2":
            image_path       = input("Source image path: ").strip()
            replacement_path = input("Replacement image path: ").strip()
            target_class     = input("Class name to replace: ").strip()
            output_path      = input("Output path [image_replaced.jpg]: ").strip() or "outputs/image_object_replaced.jpg"
            result = object_replacement(image_path, replacement_path, target_class, output_path)
            if result is not None:
                print(f"Saved → {output_path}")

        elif choice == "3":
            image_path  = input("Image path: ").strip()
            output_path = input("Output path [image_bg_removed.png]: ").strip() or "outputs/image_bg_removed.png"
            result = background_removal(image_path, output_path)
            if result is not None:
                print(f"Saved → {output_path}")

        elif choice == "4":
            image_path      = input("Foreground image path: ").strip()
            background_path = input("New background image path: ").strip()
            output_path     = input("Output path [image_bg_replaced.jpg]: ").strip() or "outputs/image_bg_replaced.jpg"
            result = background_replacement(image_path, background_path, output_path)
            if result is not None:
                print(f"Saved → {output_path}")

        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()
