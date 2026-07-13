import cv2
import easyocr
import re

# Initialize EasyOCR once
reader = easyocr.Reader(['en'], gpu=False)

def preprocess(image):
    """
    Preprocess the license plate image for better OCR accuracy.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # Increase contrast
    gray = cv2.equalizeHist(gray)

    # Adaptive Threshold
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    return thresh


def clean_text(text):
    """
    Remove unwanted characters.
    """

    text = text.upper()

    text = re.sub(r'[^A-Z0-9]', '', text)

    return text


def read_plate(image):
    """
    Reads the text from a cropped license plate image.
    """

    processed = preprocess(image)

    results = reader.readtext(
        processed,
        detail=1,
        paragraph=False
    )

    if len(results) == 0:
        return ""

    best_text = ""
    best_conf = 0

    for detection in results:

        bbox, text, confidence = detection

        text = clean_text(text)

        if confidence > best_conf:

            best_conf = confidence
            best_text = text

    return best_text