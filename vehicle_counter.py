vehicle_count = 0
tracked_ids = set()

def update_count(track_id):
    global vehicle_count

    if track_id not in tracked_ids:
        tracked_ids.add(track_id)
        vehicle_count += 1

    return vehicle_count