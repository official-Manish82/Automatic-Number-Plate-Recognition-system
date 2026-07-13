from search import search_plate

plate = input("Enter Plate Number : ").upper()

result = search_plate(plate)

if result is None or result.empty:

    print("\nPlate Not Found")

else:

    print("\nPlate Found\n")

    print(result)