import pandas as pd

CSV_FILE = "output/detected_plates.csv"

def search_plate(plate_number):

    try:

        df = pd.read_csv(CSV_FILE)

        plate_number = plate_number.upper()

        result = df[df["Plate Number"] == plate_number]

        return result

    except:

        return None