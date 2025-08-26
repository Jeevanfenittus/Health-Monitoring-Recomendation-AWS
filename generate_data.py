# generate_data.py
import pandas as pd
import random

# Generate 200 rows of random health data
data = []
for _ in range(200):
    hr = random.randint(55, 110)  # heart rate
    temp = round(random.uniform(35.5, 39.0), 1)  # body temp
    spo2 = round(random.uniform(85, 100), 1)  # oxygen
    sleep = round(random.uniform(3, 9), 1)  # sleep duration

    # Label health status
    if hr < 60 or hr > 100 or temp > 37.8 or spo2 < 92 or sleep < 5:
        status = "At Risk"
    elif spo2 < 88 or hr > 110 or temp > 38.5:
        status = "Critical"
    else:
        status = "Healthy"

    data.append([hr, temp, spo2, sleep, status])

# Save to CSV
df = pd.DataFrame(data, columns=["heart_rate", "temperature", "spo2", "sleep", "status"])
df.to_csv("health_data.csv", index=False)

print("✅ health_data.csv generated with 200 sample rows")
