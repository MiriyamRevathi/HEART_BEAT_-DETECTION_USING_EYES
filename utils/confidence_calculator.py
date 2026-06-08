def calculate_accuracy(bpm):

    if bpm == 0:
        return 0

    elif 60 <= bpm <= 100:
        return 95

    elif 50 <= bpm < 60:
        return 90

    elif 100 < bpm <= 120:
        return 88

    else:
        return 80