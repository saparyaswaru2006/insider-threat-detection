import pandas as pd
from config import (
    DEVICE_FILE,
    EMAIL_FILE,
    FILE_FILE,
    HTTP_FILE,
    LOGON_FILE,
    PSYCHOMETRIC_FILE
)


def load_dataset():

    print("Loading CERT 4.2 dataset...")
    
    logon = pd.read_csv(LOGON_FILE)
    file = pd.read_csv(FILE_FILE)
    email = pd.read_csv(EMAIL_FILE)
    http = pd.read_csv(HTTP_FILE)
    device = pd.read_csv(DEVICE_FILE)
    psychometric = pd.read_csv(PSYCHOMETRIC_FILE)

    print("\nDataset loaded successfully!\n")

    print("Logon:", logon.shape)
    print("File:", file.shape)
    print("Email:", email.shape)
    print("HTTP:", http.shape)
    print("Device:", device.shape)
    print("Psychometric:", psychometric.shape)

    return logon, file, email, http, device, psychometric


if __name__ == "__main__":
    load_dataset()